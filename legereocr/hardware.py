"""Detección de hardware (núcleos físicos, hilos, RAM, VNNI/AVX-512) para resolver el perfil auto.

Métodos de detección, en orden de preferencia:

- **Hilos lógicos**: ``os.cpu_count()``.
- **Núcleos físicos** (clave para dimensionar workers):
  1. Windows: ``GetLogicalProcessorInformation`` (kernel32 vía ctypes) contando las
     entradas ``RelationProcessorCore`` — el dato real del sistema, sin dependencias.
  2. Fallback: heurística por flag CPUID ``ht`` de py-cpuinfo → ``hilos // 2`` si hay
     SMT, ``hilos`` si no. El campo ``metodo_nucleos`` del dict reporta cuál se usó.
- **RAM total/disponible**: ``GlobalMemoryStatusEx`` (ctypes, sin dependencias); en
  sistemas no Windows se lee ``/proc/meminfo`` (MemAvailable/MemTotal).
- **AVX2/AVX-512**: ``IsProcessorFeaturePresent`` de kernel32 (microsegundos). **VNNI** se
  resuelve bajo demanda con py-cpuinfo (~1.8 s: lanza un subproceso para ejecutar CPUID) y
  solo si alguien lo lee: ``Legere()`` no lo lee, porque VNNI solo sirve al INT8, que es
  opt-in. El nombre del CPU sale del registro de Windows (instantáneo). La RAM se consulta
  fresca en cada llamada.

``ram_disponible_mb()`` es la sonda barata (una llamada ctypes, microsegundos) que usa
el backpressure de ``paralelo.PoolPaginas``.

**Contenedores**: en Linux los hilos y la RAM son el mínimo entre el host y los límites
efectivos del proceso (afinidad, cuota de CPU y memoria de cgroup v2 o v1); sin eso un
``docker run --cpus=2 --memory=3g`` vería el host entero y el perfil auto elegiría
``maximo`` hasta el OOM kill. En Windows solo se respeta la afinidad del proceso.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import platform
import sys
from functools import lru_cache

_log = logging.getLogger("legereocr.hardware")

_MB = 1 << 20

# Flags CPUID tal y como los normaliza py-cpuinfo (minúsculas, separador "_").
_FLAGS_VNNI = ("avx512_vnni", "avx512vnni")
_FLAGS_AVX512 = ("avx512f", "avx512")

# Constantes de IsProcessorFeaturePresent (winnt.h).
_PF_AVX2 = 40
_PF_AVX512F = 41


# ---------------------------------------------------------------------------
# RAM — GlobalMemoryStatusEx en Windows, /proc/meminfo como fallback portátil
# ---------------------------------------------------------------------------

class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True) if sys.platform == "win32" else None


def _memoria_windows() -> tuple[int, int] | None:
    """(total_mb, disponible_mb) vía GlobalMemoryStatusEx, o None si la llamada falla."""
    if _kernel32 is None:
        return None
    estado = _MemoryStatusEx()
    estado.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not _kernel32.GlobalMemoryStatusEx(ctypes.byref(estado)):
        _log.warning("GlobalMemoryStatusEx falló (error %d)", ctypes.get_last_error())
        return None
    return int(estado.ullTotalPhys // _MB), int(estado.ullAvailPhys // _MB)


def _memoria_proc() -> tuple[int, int] | None:
    """(total_mb, disponible_mb) desde /proc/meminfo (Linux); None si no existe o no parsea."""
    try:
        valores: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for linea in f:
                clave, _, resto = linea.partition(":")
                if clave in ("MemTotal", "MemAvailable"):
                    valores[clave] = int(resto.split()[0])  # kB
        return valores["MemTotal"] // 1024, valores["MemAvailable"] // 1024
    except (OSError, KeyError, ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Límites de contenedor (cgroup v2 / v1) y afinidad
# ---------------------------------------------------------------------------

_RAIZ_CGROUP = "/sys/fs/cgroup"
# Rutas como constantes de módulo para poder sustituirlas en las pruebas.
_CG_V2_CPU_MAX = _RAIZ_CGROUP + "/cpu.max"
_CG_V2_MEM_MAX = _RAIZ_CGROUP + "/memory.max"
_CG_V2_MEM_ACTUAL = _RAIZ_CGROUP + "/memory.current"
_CG_V2_MEM_STAT = _RAIZ_CGROUP + "/memory.stat"
_CG_V1_CPU_CUOTA = _RAIZ_CGROUP + "/cpu/cpu.cfs_quota_us"
_CG_V1_CPU_PERIODO = _RAIZ_CGROUP + "/cpu/cpu.cfs_period_us"
_CG_V1_MEM_MAX = _RAIZ_CGROUP + "/memory/memory.limit_in_bytes"
_CG_V1_MEM_ACTUAL = _RAIZ_CGROUP + "/memory/memory.usage_in_bytes"
_CG_V1_MEM_STAT = _RAIZ_CGROUP + "/memory/memory.stat"

_LEE_CGROUP = sys.platform != "win32"  # en Windows no hay cgroups
_LIMITE_ABSURDO = 1 << 60  # v1 reporta ~2**63 cuando no hay límite


def _leer_texto(ruta: str) -> str | None:
    try:
        with open(ruta, encoding="ascii") as f:
            return f.read().strip()
    except (OSError, ValueError):
        return None


def _leer_entero(ruta: str) -> int | None:
    """Entero positivo del archivo; None si falta, es «max», basura o absurdo."""
    texto = _leer_texto(ruta)
    if not texto:
        return None
    try:
        valor = int(texto.split()[0])
    except ValueError:
        return None
    return valor if 0 < valor < _LIMITE_ABSURDO else None


def _clave_de_stat(ruta: str, *claves: str) -> int:
    """Valor (bytes) de la primera clave encontrada en un memory.stat; 0 si no hay."""
    texto = _leer_texto(ruta)
    if not texto:
        return 0
    for linea in texto.splitlines():
        partes = linea.split()
        if len(partes) == 2 and partes[0] in claves:
            try:
                return max(0, int(partes[1]))
            except ValueError:
                return 0
    return 0


def _cpus_cgroup() -> float | None:
    """CPUs efectivas por cuota de cgroup (v2 y luego v1); None = sin cuota."""
    texto = _leer_texto(_CG_V2_CPU_MAX)
    if texto:
        partes = texto.split()
        if len(partes) == 2 and partes[0] != "max":
            try:
                cuota, periodo = int(partes[0]), int(partes[1])
            except ValueError:
                return None
            return cuota / periodo if cuota > 0 and periodo > 0 else None
        return None
    cuota = _leer_texto(_CG_V1_CPU_CUOTA)
    periodo = _leer_entero(_CG_V1_CPU_PERIODO)
    if cuota and periodo:
        try:
            q = int(cuota)
        except ValueError:
            return None
        return q / periodo if q > 0 else None  # -1 = sin cuota
    return None


def _memoria_cgroup() -> tuple[int, int] | None:
    """(limite_bytes, uso_bytes) de cgroup v2 o v1; None si no hay límite de memoria.

    El uso descuenta la caché de archivos inactiva (recuperable): ``memory.current``
    la incluye y haría ver la memoria casi agotada tras leer los modelos.
    """
    limite = _leer_entero(_CG_V2_MEM_MAX)
    if limite:
        uso = _leer_entero(_CG_V2_MEM_ACTUAL) or 0
        return limite, max(0, uso - _clave_de_stat(_CG_V2_MEM_STAT, "inactive_file"))
    limite = _leer_entero(_CG_V1_MEM_MAX)
    if limite:
        uso = _leer_entero(_CG_V1_MEM_ACTUAL) or 0
        return limite, max(0, uso - _clave_de_stat(
            _CG_V1_MEM_STAT, "total_inactive_file", "inactive_file"))
    return None


def _afinidad_hilos() -> int | None:
    """Hilos permitidos por la afinidad del proceso; None si no se puede saber."""
    try:
        if hasattr(os, "process_cpu_count"):
            n = os.process_cpu_count()
            if n:
                return n
        if hasattr(os, "sched_getaffinity"):
            return len(os.sched_getaffinity(0)) or None
    except OSError:
        return None
    if _kernel32 is not None:
        try:
            proceso = ctypes.c_void_p(_kernel32.GetCurrentProcess())
            mascara, sistema = ctypes.c_size_t(), ctypes.c_size_t()
            if _kernel32.GetProcessAffinityMask(
                    proceso, ctypes.byref(mascara), ctypes.byref(sistema)):
                # Solo si la afinidad se restringió de verdad (con >64 CPU hay grupos)
                if mascara.value and mascara.value != sistema.value:
                    return bin(mascara.value).count("1")
        except (OSError, AttributeError):
            return None
    return None


def _hilos_efectivos(hilos_host: int) -> tuple[int, dict]:
    """(hilos, motivos): mínimo entre host, afinidad y cuota de CPU de cgroup."""
    hilos = hilos_host
    motivos: dict = {}
    afinidad = _afinidad_hilos()
    if afinidad and afinidad < hilos:
        hilos = afinidad
        motivos["afinidad"] = afinidad
    if _LEE_CGROUP:
        cpus = _cpus_cgroup()
        if cpus is not None:
            tope = max(1, math.ceil(cpus))
            if tope < hilos:
                hilos = tope
                motivos["cpus_cgroup"] = round(cpus, 2)
    return hilos, motivos


def _con_limite_de_memoria(total: int, disponible: int) -> tuple[int, int]:
    """Aplica el límite de memoria de cgroup (Linux) al total y disponible del host."""
    if not _LEE_CGROUP:
        return total, disponible
    cg = _memoria_cgroup()
    if cg is None:
        return total, disponible
    limite_mb, uso_mb = cg[0] // _MB, cg[1] // _MB
    if limite_mb >= total:
        return total, disponible
    return limite_mb, min(disponible, max(0, limite_mb - uso_mb))


_aviso_ram_emitido = False


def _ram_total_y_disponible() -> tuple[int, int]:
    """(total_mb, disponible_mb); si nada funciona, valores enormes = sin restricción.

    El valor "infinito" como degradación es deliberado: ante una detección rota es
    preferible no activar backpressure a bloquear el pipeline por un dato falso.
    El aviso se emite una sola vez (esta función se sondea en bucle).
    """
    global _aviso_ram_emitido
    memoria = _memoria_windows() or _memoria_proc()
    if memoria is None:
        if not _aviso_ram_emitido:
            _log.warning("RAM no detectable en esta plataforma; se asume sin restricción")
            _aviso_ram_emitido = True
        return 1 << 20, 1 << 20  # 1 TB simbólico
    return _con_limite_de_memoria(*memoria)


def ram_disponible_mb() -> int:
    """RAM física disponible ahora mismo, en MB. Barata: apta para sondear en bucle."""
    return _ram_total_y_disponible()[1]


# ---------------------------------------------------------------------------
# CPU — núcleos físicos (API de Windows) y flags (py-cpuinfo, cacheado)
# ---------------------------------------------------------------------------

class _SlpiUnion(ctypes.Union):
    _fields_ = [
        ("Flags", ctypes.c_byte),
        ("NodeNumber", ctypes.c_uint32),
        ("Reserved", ctypes.c_uint64 * 2),
    ]


class _SlpiEntrada(ctypes.Structure):
    # SYSTEM_LOGICAL_PROCESSOR_INFORMATION: 32 bytes en x64 (mask 8 + relación 4+pad + unión 16)
    _fields_ = [
        ("ProcessorMask", ctypes.c_size_t),
        ("Relationship", ctypes.c_uint32),
        ("Union", _SlpiUnion),
    ]


_RELACION_NUCLEO = 0  # RelationProcessorCore


def _nucleos_fisicos_windows() -> int | None:
    """Cuenta entradas RelationProcessorCore de GetLogicalProcessorInformation."""
    if _kernel32 is None:
        return None
    try:
        longitud = ctypes.c_uint32(0)
        _kernel32.GetLogicalProcessorInformation(None, ctypes.byref(longitud))
        cuantas = longitud.value // ctypes.sizeof(_SlpiEntrada)
        if cuantas == 0:
            return None
        entradas = (_SlpiEntrada * cuantas)()
        if not _kernel32.GetLogicalProcessorInformation(entradas, ctypes.byref(longitud)):
            _log.warning("GetLogicalProcessorInformation falló (error %d)",
                         ctypes.get_last_error())
            return None
        nucleos = sum(1 for e in entradas if e.Relationship == _RELACION_NUCLEO)
        return nucleos or None
    except OSError as exc:
        _log.warning("GetLogicalProcessorInformation no disponible: %s", exc)
        return None


@lru_cache(maxsize=1)
def _info_cpuid() -> tuple[str, frozenset[str]]:
    """(nombre_cpu, flags) de py-cpuinfo; cacheado porque la consulta cuesta ~1.5 s.

    Degradación: si py-cpuinfo falta o falla, nombre de ``platform.processor()`` y flags
    vacíos (todas las capacidades a False) — detectar nunca debe impedir arrancar el OCR.
    """
    try:
        import cpuinfo

        info = cpuinfo.get_cpu_info()
        nombre = info.get("brand_raw") or platform.processor() or "desconocida"
        return nombre, frozenset(info.get("flags") or ())
    except Exception as exc:  # ImportError o cualquier fallo interno de CPUID
        _log.warning("py-cpuinfo no disponible (%s); flags de CPU asumidos a False", exc)
        return platform.processor() or "desconocida", frozenset()


def _nucleos_fisicos(hilos: int, flags: frozenset[str]) -> tuple[int, str]:
    """(nucleos, metodo). API de Windows; si no, heurística por flag SMT ``ht``."""
    nucleos = _nucleos_fisicos_windows()
    if nucleos:
        return nucleos, "api_windows"
    if "ht" in flags:
        return max(1, hilos // 2), "heuristica_ht"
    return max(1, hilos), "hilos_logicos"


def _caracteristica_windows(codigo: int) -> bool | None:
    """``IsProcessorFeaturePresent(codigo)``; None si no hay API (no Windows) o falla."""
    if _kernel32 is None:
        return None
    try:
        return bool(_kernel32.IsProcessorFeaturePresent(codigo))
    except OSError:
        return None


def _nombre_cpu_windows() -> str | None:
    """Nombre comercial del CPU desde el registro de Windows (instantáneo)."""
    if sys.platform != "win32":
        return None
    try:
        import winreg

        ruta = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, ruta) as clave:
            valor, _ = winreg.QueryValueEx(clave, "ProcessorNameString")
        return str(valor).strip() or None
    except OSError:
        return None


class _Hardware(dict):
    """Dict de hardware con ``vnni`` resuelto bajo demanda.

    Todas las claves existen siempre; el valor costoso (CPUID de py-cpuinfo, ~1.8 s)
    se calcula la PRIMERA vez que alguien lo lee por ``[]``, ``get``, ``items``,
    ``values``, ``copy`` o ``repr``. Un dict construido a mano (tests) no pasa por aquí.
    """

    _PEREZOSAS = ("vnni",)

    def __init__(self, datos: dict, pendiente: bool):
        super().__init__(datos)
        self._pendiente = pendiente

    def _resolver(self) -> None:
        if not self._pendiente:
            return
        self._pendiente = False
        _, flags = _info_cpuid()
        dict.__setitem__(self, "vnni", any(f in flags for f in _FLAGS_VNNI))

    def __getitem__(self, clave):
        if clave in self._PEREZOSAS:
            self._resolver()
        return dict.__getitem__(self, clave)

    def get(self, clave, defecto=None):
        if clave in self._PEREZOSAS:
            self._resolver()
        return dict.get(self, clave, defecto)

    def items(self):
        self._resolver()
        return dict.items(self)

    def values(self):
        self._resolver()
        return dict.values(self)

    def copy(self):
        self._resolver()
        return dict(self)

    def __repr__(self):
        self._resolver()
        return dict.__repr__(self)


def detectar_hardware() -> dict:
    """Detecta CPU y RAM de la máquina; insumo de ``perfiles.resolver_perfil``.

    Claves del dict: ``hilos_logicos``, ``nucleos_fisicos``, ``ram_total_mb``,
    ``ram_disponible_mb``, ``avx2``, ``avx512``, ``vnni``, ``nombre_cpu`` y
    ``metodo_nucleos`` (trazabilidad de cómo se contaron los núcleos físicos) y
    ``limite_contenedor`` (``None`` o dict con ``hilos``, ``ram_total_mb`` y los motivos
    ``afinidad`` / ``cpus_cgroup`` / ``memoria_mb`` que aplicaron; hilos y RAM del dict ya
    incluyen esos límites).
    ``vnni`` se resuelve al leerlo (ver ``_Hardware``); si la API de Windows no
    responde, se cae al CPUID de py-cpuinfo para todo (lento pero completo).
    La RAM se mide en cada llamada.
    """
    hilos, motivos = _hilos_efectivos(os.cpu_count() or 1)
    avx2 = _caracteristica_windows(_PF_AVX2)
    avx512 = _caracteristica_windows(_PF_AVX512F)
    nucleos = _nucleos_fisicos_windows()
    nombre = _nombre_cpu_windows()
    completo = avx2 is not None and avx512 is not None and bool(nucleos) and bool(nombre)
    vnni = None
    if completo:
        metodo = "api_windows"
    else:
        nombre_c, flags = _info_cpuid()
        nombre = nombre or nombre_c
        vnni = any(f in flags for f in _FLAGS_VNNI)
        if avx2 is None:
            avx2 = "avx2" in flags
        if avx512 is None:
            avx512 = any(f in flags for f in _FLAGS_AVX512)
        if nucleos:
            metodo = "api_windows"
        else:
            nucleos, metodo = _nucleos_fisicos(hilos, flags)
    ram_total, ram_disponible = _ram_total_y_disponible()
    cg = _memoria_cgroup() if _LEE_CGROUP else None
    if cg is not None and cg[0] // _MB == ram_total:
        motivos["memoria_mb"] = ram_total
    limite = {"hilos": hilos, "ram_total_mb": ram_total, **motivos} if motivos else None
    return _Hardware({
        "hilos_logicos": hilos,
        "nucleos_fisicos": min(nucleos, hilos),
        "ram_total_mb": ram_total,
        "ram_disponible_mb": ram_disponible,
        "avx2": bool(avx2),
        "avx512": bool(avx512),
        "vnni": vnni,
        "nombre_cpu": nombre,
        "metodo_nucleos": metodo,
        "limite_contenedor": limite,
    }, pendiente=bool(completo))
