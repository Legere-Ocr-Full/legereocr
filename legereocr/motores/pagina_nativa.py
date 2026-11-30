"""``LEGERE_MOTOR=pagina``: el camino de texto de una página en UNA llamada nativa (extensión ``tesela``).

Detección, cajas, recortes, reconocimiento, orientación de línea, orden de lectura, des-guionado y filtro de dudosas
corren dentro del motor, en proceso y con el GIL suelto. Python conserva lo que le toca: el preprocesado, la
orientación de página, el escalafón y los aditivos (tablas, layout, fórmulas siguen el camino de siempre).

Lo que NO porta el motor: el re-OCR de dudosas, el orden por la
red de layout y los modos opt-in de recorte (partir en huecos, polaridad, vistas, formas). La compuerta
(``Legere._pagina_nativa_aplica``) manda esas combinaciones al camino de siempre.
"""
from __future__ import annotations

import functools
import sys
import threading
from pathlib import Path

import numpy as np

from legereocr.motores.reconocimiento import construir_palabras, posiciones_en_imagen
from legereocr.tipos import Linea

# Archivos que el motor lee por nombre, dentro de la carpeta de modelos (deben ser los que Legere resolvió).
NOMBRES = {
    "det_v6_tiny": "PP-OCRv6_tiny_det.onnx",
    "rec_latin": "latin_PP-OCRv5_rec_mobile.onnx",
    "ori_linea": "ch_PP-LCNet_x0_25_textline_ori.onnx",
}
# El motor también abre ``uvdoc.onnx`` (desabombado de fotos, perezoso) y el charset del rec, por ruta fija.
UVDOC = "uvdoc.onnx"

# Topes fijos de ``tesela.Pagina.ocr`` (Tesela 0.0.1, sin argumento para cambiarlos): más píxeles es ``ValueError`` y
# el pre nativo reduce a este lado largo lo que lo pase (el de Python, a ``LEGERE_MAX_LADO_IMG``).
MAX_PIXELES_LLAMADA = 150_000_000
MAX_LADO_PRE = 3200

# memoria que una llamada puede comprometer a la vez (la copia de la imagen, los recortes y el det de una forma
# nueva). La llamada que no cabe por las que están en vuelo espera (``_admitir``); la que no cabe ni sola va por Python,
# que ante el mismo tope lanza ``MemoryError`` y pierde a lo sumo esa página. Medida en Tesela (9 hojas de 9 a
# 144 Mpx) y en otras (hojas llenas de renglones con el lado de det 2560): la 2.ª llamada no pasa de 5.5 B/px y los
# recortes, de 1.08 veces la página (el peor caso de Tesela, 15 B/px, pide 4 veces); la 1.ª en frío de una hoja densa de
# 36 Mpx llega justo a la estimación. Con Tesela, subestimar ya no aborta (salvo la copia de entrada del enlace,
# 3 B/px, que la estimación cubre): la reserva que falla es un error «sin memoria» y la página va por Python.
# En Linux el cgroup lleno mata en vez de fallar la reserva: ahí la admisión es la única defensa.
# Sobrestimar hace esperar o manda por Python hojas que cabían.
MEMORIA_FIJA_LLAMADA = 360 * 2 ** 20
MEMORIA_POR_PIXEL = 8
FRACCION_TOPE = 0.9


# el camino de Python tampoco es gratis. Lo que el proceso sube desde que el motor rechaza una página de trabajo de
# 10 Mpx hasta su pico, con las sesiones de ORT por cargar y el nivel 2 incluido: 640-720 MiB (medido; el motor, unos
# 350). Solo se mira bajo un tope que mata: con los demás, la reserva que no cabe falla y la página sale con su error.
TOPES_QUE_MATAN = ("cgroup", "cgroup_v1")
MEMORIA_FIJA_RESPALDO = 640 * 2 ** 20


class SinMemoria(Exception):
    """La llamada no cabe en lo que queda bajo el tope de memoria del proceso: la página va por Python."""


class PaginaSinMemoria(MemoryError):
    """La página no cabe ni en el motor ni en el camino de Python bajo un tope que mata (cgroup): es un error de
    esa página, con el proceso vivo. Intentarla por Python en ese estado es invitar al OOM killer."""


@functools.lru_cache(maxsize=1)
def _medidor_memoria():
    """``GetProcessMemoryInfo`` ya preparado (una vez por proceso: la medida corre una vez por llamada al motor)."""
    import ctypes
    from ctypes import wintypes

    class Contadores(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                "PrivateUsage")]
    psapi, k32 = ctypes.WinDLL("psapi"), ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    proceso, c = k32.GetCurrentProcess(), Contadores()
    c.cb = ctypes.sizeof(c)

    def medir() -> int:
        return int(c.PrivateUsage) if psapi.GetProcessMemoryInfo(proceso, ctypes.byref(c), c.cb) else 0
    return medir


def memoria_privada() -> int:
    """Memoria comprometida del proceso en bytes (la que cuenta el tope del job object); 0 si no se puede medir."""
    if sys.platform != "win32":
        return 0
    try:
        return _medidor_memoria()()
    except (OSError, AttributeError, ValueError):
        return 0


def _tope_job() -> int:
    """Tope de memoria del job object del proceso en bytes (el más estricto de proceso y de job), 0 si no hay."""
    try:
        import ctypes
        from ctypes import wintypes

        class Basico(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class Extendido(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basico), ("IoInfo", ctypes.c_ulonglong * 6),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        info = Extendido()
        k32 = ctypes.WinDLL("kernel32")
        k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                  ctypes.c_void_p]
        # NULL: el job del proceso (si hay varios anidados, el inmediato, que es el del trabajador del servicio)
        if not k32.QueryInformationJobObject(None, 9, ctypes.byref(info), ctypes.sizeof(info), None):
            return 0
        banderas = info.BasicLimitInformation.LimitFlags
        topes = [t for bit, t in ((0x100, info.ProcessMemoryLimit), (0x200, info.JobMemoryLimit)) if banderas & bit and t]
        return int(min(topes)) if topes else 0
    except (OSError, AttributeError, ValueError):
        return 0


def _uso_job() -> int:
    return memoria_privada()     # por nombre: las pruebas la sustituyen


# en Linux el tope es el cgroup del contenedor (``memory.max`` en v2, ``memory.limit_in_bytes`` en v1), donde
# una reserva NO falla: el núcleo mata el proceso (OOM), con el motor y con ORT. Con ``RLIMIT_AS`` (``ulimit -v``) la
# reserva sí falla. El cgroup se compara con el uso que él cuenta (todos sus procesos, sin la caché de archivos inactiva,
# que el núcleo recupera antes de matar); ``RLIMIT_AS``, con el residente (ver ``_memoria_residente``).
RAIZ_CGROUP = Path("/sys/fs/cgroup")
PROC_CGROUP = Path("/proc/self/cgroup")
PROC_STATUS = Path("/proc/self/status")
SIN_TOPE_V1 = 1 << 62        # v1 dice «sin tope» con 2^63 redondeado a la página


def _leer_entero(ruta: Path) -> int:
    """Entero de un archivo de control; ``max``, vacío o ilegible = 0 (sin tope)."""
    try:
        texto = ruta.read_text(encoding="ascii", errors="replace").strip()
    except OSError:
        return 0
    return int(texto) if texto.isdigit() else 0


def _campo(ruta: Path, clave: str, escala: int = 1) -> int:
    """El entero que sigue a ``clave`` en un archivo de líneas «clave valor» (``memory.stat``, ``status``)."""
    try:
        with open(ruta, encoding="ascii", errors="replace") as f:
            for linea in f:
                campos = linea.split()
                if len(campos) >= 2 and campos[0] == clave:
                    return int(campos[1]) * escala if campos[1].isdigit() else 0
    except OSError:
        pass
    return 0


def _uso_cgroup(carpeta: Path, actual: str, inactiva: str) -> int:
    """Lo que el cgroup tiene cargado menos su caché de archivos inactiva."""
    return max(0, _leer_entero(carpeta / actual) - _campo(carpeta / "memory.stat", inactiva))


def _memoria_residente(proc_status: Path = PROC_STATUS) -> int:
    """``VmRSS`` del proceso en bytes. Bajo ``RLIMIT_AS`` no sirve ``VmSize``, aunque sea lo que el tope cuenta: no
    baja nunca (arenas de glibc, reservas de ORT), y tras dos hojas grandes la admisión mandaba a Python hasta las
    chicas. Ahí pasarse no mata: la reserva falla, y la ruta de «sin memoria» ya la atrapa."""
    return _campo(proc_status, "VmRSS:", 1024)


def _rutas_cgroup(proc_cgroup: Path) -> tuple[str | None, str | None]:
    """``(ruta en v2, ruta del controlador memory en v1)`` del proceso, de ``/proc/self/cgroup``."""
    try:
        lineas = proc_cgroup.read_text(encoding="ascii", errors="replace").splitlines()
    except OSError:
        return None, None
    v2 = v1 = None
    for linea in lineas:
        jerarquia, _, resto = linea.partition(":")
        controladores, _, ruta = resto.partition(":")
        if jerarquia == "0" and controladores == "":
            v2 = ruta
        elif "memory" in controladores.split(","):
            v1 = ruta
    return v2, v1


def _ancestros(raiz: Path, ruta: str | None) -> list[Path]:
    """La carpeta del cgroup y las de sus ancestros bajo ``raiz``: el tope efectivo es el menor de todos."""
    if not ruta or not ruta.startswith("/"):
        return []
    partes = [p for p in ruta.split("/") if p]
    if any(p in (".", "..") for p in partes):
        return []        # nunca fuera del árbol montado
    return [raiz.joinpath(*partes[:k]) for k in range(len(partes), -1, -1)]


def _topes_linux(raiz: Path | None = None, proc_cgroup: Path | None = None, proc_status: Path | None = None) -> list:
    raiz, proc_status = raiz or RAIZ_CGROUP, proc_status or PROC_STATUS
    topes = []
    v2, v1 = _rutas_cgroup(proc_cgroup or PROC_CGROUP)
    for carpeta in _ancestros(raiz, v2):
        tope = _leer_entero(carpeta / "memory.max")
        if tope:
            topes.append(("cgroup", tope, functools.partial(_uso_cgroup, carpeta, "memory.current", "inactive_file")))
    if not topes:       # híbrido o v1: el controlador memory vive en su propia jerarquía
        for carpeta in _ancestros(raiz / "memory", v1):
            tope = _leer_entero(carpeta / "memory.limit_in_bytes")
            if 0 < tope < SIN_TOPE_V1:
                topes.append(("cgroup_v1", tope, functools.partial(_uso_cgroup, carpeta, "memory.usage_in_bytes",
                                                                   "total_inactive_file")))
    try:
        import resource
        blando, infinito = resource.getrlimit(resource.RLIMIT_AS)[0], resource.RLIM_INFINITY
    except (ImportError, OSError, ValueError):
        blando = infinito = -1
    if blando > 0 and blando != infinito:
        topes.append(("rlimit_as", int(blando), functools.partial(_memoria_residente, proc_status)))
    return topes


def topes_memoria_proceso() -> list:
    """Topes de memoria del proceso: ``[(origen, bytes, medir)]``, con ``medir()`` = el uso que cuenta ese tope.

    Windows: el job object (``job``, memoria comprometida). Linux: cada cgroup con tope (``cgroup``, ``cgroup_v1``) y
    ``RLIMIT_AS`` (``rlimit_as``, contra el residente). Vacío sin ninguno (biblioteca suelta): no se mide nada por llamada."""
    if sys.platform == "win32":
        tope = _tope_job()
        return [("job", tope, _uso_job)] if tope else []
    if sys.platform.startswith("linux"):
        try:
            return _topes_linux()
        except (OSError, ValueError):
            return []
    return []


def tope_memoria_proceso() -> int:
    """El menor de los topes de ``topes_memoria_proceso()`` en bytes; 0 si no hay."""
    topes = [t for _, t, _ in topes_memoria_proceso()]
    return min(topes) if topes else 0


def memoria_llamada(alto: int, ancho: int) -> int:
    return MEMORIA_FIJA_LLAMADA + MEMORIA_POR_PIXEL * int(alto) * int(ancho)


def memoria_respaldo(alto: int, ancho: int) -> int:
    """Lo que puede subir el proceso si la página sigue por Python (sesiones de ORT, det, rec y sus reintentos)."""
    return MEMORIA_FIJA_RESPALDO + MEMORIA_POR_PIXEL * int(alto) * int(ancho)


def _devolver_monton() -> None:
    """``malloc_trim(0)``: glibc se queda lo que el enlace y numpy soltaron, y el cgroup lo sigue contando como uso."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError, TypeError, ValueError):     # musl y compañía: no hay ``malloc_trim``
        pass


def es_panico(exc: BaseException) -> bool:
    """¿Es el ``pyo3_runtime.PanicException`` de la extensión? Deriva de ``BaseException``: ``except Exception`` no lo
    atrapa. Cada extensión de pyo3 tiene su propia clase, así que se reconoce por nombre y módulo, no por identidad."""
    return any(c.__name__ == "PanicException" and c.__module__ == "pyo3_runtime" for c in type(exc).__mro__)


# (Tesela): mensajes con que termina una llamada cortada (``Pagina.ocr(plazo_ms=, cancelar=)``).
CORTES = ("plazo de la llamada vencido", "llamada cancelada")
# Tesela: una reserva que no cabe es un error de la página con esta marca, no un aborto del proceso.
MARCA_SIN_MEMORIA = "sin memoria"


def es_corte(exc: BaseException) -> bool:
    """¿La llamada terminó porque venció su plazo o se canceló (y no por la página)?"""
    return isinstance(exc, RuntimeError) and str(exc).removeprefix("página:").strip() in CORTES


def es_sin_memoria(exc: BaseException) -> bool:
    """¿El motor no consiguió memoria (Tesela: «sin memoria …» en el mensaje) o Python no la dio al copiar la
    entrada (``MemoryError``)? Un pánico no cuenta: tras él el estado del motor no está garantizado."""
    return isinstance(exc, MemoryError) or (isinstance(exc, RuntimeError) and MARCA_SIN_MEMORIA in str(exc))


def verificar_archivos(modelos_dir: Path, clave_rec: str) -> None:
    """SHA-256 de cada archivo que el motor abre, contra los fijados en ``motores.descarga``: det, rec, ori, el charset
    y ``uvdoc.onnx`` si está. ``verificar_modelo`` guarda el hash por identidad en disco (ruta, inodo, tamaño, fechas):
    cada archivo se lee y se calcula una vez por proceso. ``ModeloAlteradoError`` si alguno no coincide;
    ``FileNotFoundError`` si falta uno de los tres modelos."""
    from legereocr.motores.descarga import REGISTRO, nombre_charset, ruta_modelo, verificar_charset
    from legereocr.motores.sesiones import verificar_modelo

    for clave, nombre in NOMBRES.items():
        ruta = ruta_modelo(clave, modelos_dir)
        if ruta.name != nombre or not ruta.is_file():
            raise FileNotFoundError(f"{clave}: se esperaba {nombre}")
        verificar_modelo(ruta)
    uvdoc = Path(modelos_dir) / UVDOC
    if uvdoc.is_file():
        verificar_modelo(uvdoc)
    charset = Path(modelos_dir) / nombre_charset(clave_rec)
    if clave_rec in REGISTRO and REGISTRO[clave_rec].charset_sha256 and charset.is_file():
        verificar_charset(clave_rec, charset)


def disponible() -> bool:
    from legereocr.motores import extension_nativa
    return extension_nativa.disponible()


class PaginaNativa:
    """Manejador del ``tesela.Pagina`` de una instancia de Legere (se crea una vez, es seguro entre hilos)."""

    def __init__(self, modelos_dir: Path, umbral: float, hilos: int, hilos_pool: int) -> None:
        from legereocr.motores import extension_nativa
        modulo = extension_nativa.importar()
        self._nativo = modulo.Pagina(str(modelos_dir), hilos=hilos, umbral=float(umbral), foto=True, detalle=True)
        # con una extensión que corta (Tesela), cada llamada lleva su ``Cancelacion`` y su plazo
        self._cancelacion = getattr(modulo, "Cancelacion", None)
        self._liberar_memoria = getattr(modulo, "liberar_memoria", None)
        self._hilos = hilos                  # hilos de una página que corre sola
        self._hilos_pool = hilos_pool        # hilos de cada página cuando hay varias en vuelo
        self._candado = threading.Lock()
        self._libre = threading.Condition(self._candado)   # avisa cuando termina una llamada en vuelo
        self._en_vuelo = 0
        self._cerrado = False
        self._vivas: set = set()             # ``Cancelacion`` de las llamadas en vuelo (``cerrar`` las corta)
        self._topes = topes_memoria_proceso()   # vacío = sin tope (no se mide nada por llamada)
        self._reservado = 0                  # memoria estimada de las llamadas en vuelo

    @property
    def cortable(self) -> bool:
        """¿La extensión acepta plazo y cancelación por llamada?"""
        return self._cancelacion is not None

    def _hilos_ahora(self) -> int:
        return self._hilos if self._en_vuelo <= 1 else self._hilos_pool

    def leer(self, img: np.ndarray, limite_det: int, dpi: int = 0, pre: bool = False,
             devolver_imagen: bool = False, estricto: bool = False, plazo_ms: int = 0, corte=None) -> dict:
        """Una página BGR u8 → dict del motor (líneas en px de ``img``, o de la imagen corregida si ``pre``).

        ``plazo_ms``: pasado ese tiempo la llamada termina con ``RuntimeError`` (``es_corte``) en la siguiente
        página o línea, sin resultado parcial y sin matar el proceso; 0 = sin plazo. Una extensión vieja lo ignora.
        ``corte`` (un ``limites.CorteTrabajo``): cancelarlo corta esta llamada igual (solo la de ese trabajo)."""
        if self._cerrado:
            raise RuntimeError("PaginaNativa cerrada")
        trabajo = corte
        necesita = memoria_llamada(*img.shape[:2]) if self._topes else 0
        corte = self._cancelacion() if self._cancelacion is not None else None
        with self._candado:
            if self._cerrado:            # ``cerrar`` entre la primera mirada y aquí: ya no cancelaría esta llamada
                raise RuntimeError("PaginaNativa cerrada")
            if self._topes:
                self._admitir(necesita)
            self._en_vuelo += 1
            self._reservado += necesita
            if corte is not None:
                self._vivas.add(corte)
            hilos = self._hilos_ahora()
        try:
            if corte is not None and trabajo is not None:
                trabajo.registrar(corte)     # ya cancelado: la llamada sale en su primera mirada
            extra = {} if corte is None else {"plazo_ms": max(0, int(plazo_ms)), "cancelar": corte}
            return self._nativo.ocr(np.ascontiguousarray(img), lado=int(limite_det), dpi=int(dpi or 0), pre=pre,
                                    imagen=devolver_imagen, hilos=hilos, estricto=estricto, **extra)
        finally:
            if corte is not None and trabajo is not None:
                trabajo.soltar(corte)
            with self._candado:
                self._en_vuelo -= 1
                self._reservado -= necesita
                self._vivas.discard(corte)
                self._libre.notify_all()

    def _admitir(self, necesita: int, topes: list | None = None) -> None:
        """Con el candado tomado: ¿cabe la llamada bajo cada tope del proceso? Lo comprometido ya cuenta parte de
        lo reservado por las llamadas en vuelo (se pasa de prudente), así que una que no cabe por ellas ESPERA a que
        terminen en vez de ir por Python: hojas que caben solas no deben perder el motor por correr en paralelo. Sin
        llamadas en vuelo y sin caber, ``SinMemoria``. Una en vuelo siempre termina o el plazo del servicio mata el
        proceso; la espera vuelve a medir cada segundo por si Python soltó memoria.

        bajo un tope que mata, antes de rendirse se sueltan los búferes libres del motor y el montón de glibc y se
        mide otra vez: rendirse aquí carga ORT, que pesa más que lo que se está soltando."""
        soltado = False
        while True:
            if self._cerrado:            # ``cerrar`` durante la espera: la llamada ya no se cancelaría
                raise RuntimeError("PaginaNativa cerrada")
            pasado = None
            for origen, tope, medir in self._topes if topes is None else topes:
                previsto = medir() + self._reservado + necesita
                if previsto > FRACCION_TOPE * tope:
                    pasado = (origen, tope, previsto)
                    break
            if pasado is None:
                return
            if not self._en_vuelo:
                origen, tope, previsto = pasado
                if origen in TOPES_QUE_MATAN and not soltado:
                    soltado = True
                    self.soltar_reservas()
                    _devolver_monton()
                    continue
                raise SinMemoria(f"la llamada pediría unos {necesita >> 20} MiB y el proceso quedaría en "
                                 f"{previsto >> 20} de {tope >> 20} MiB de su tope ({origen})")
            self._libre.wait(1.0)

    def admitir_respaldo(self, alto: int, ancho: int) -> int:
        """Reserva lo que la página pedirá por Python, bajo los topes que matan, o ``PaginaSinMemoria``.

        Devuelve lo reservado (0 sin esos topes: Windows y ``RLIMIT_AS`` no cambian, allí la reserva que no cabe falla
        y ya se atrapa). Quien recibe más de 0 llama a ``soltar_respaldo``. La reserva cuenta como llamada en vuelo:
        dos páginas rechazadas a la vez no pueden ver ambas el mismo hueco y cargar ORT juntas; la segunda espera a la
        primera y vuelve a medir."""
        topes = [t for t in self._topes if t[0] in TOPES_QUE_MATAN]
        if not topes:
            return 0
        necesita = memoria_respaldo(alto, ancho)
        with self._candado:
            try:
                self._admitir(necesita, topes)
            except SinMemoria as exc:
                raise PaginaSinMemoria(f"sin memoria para la página de {ancho}x{alto} px: {exc}") from None
            self._en_vuelo += 1
            self._reservado += necesita
        return necesita

    def soltar_respaldo(self, reservado: int) -> None:
        with self._candado:
            self._en_vuelo -= 1
            self._reservado -= reservado
            self._libre.notify_all()

    def soltar_reservas(self) -> None:
        """Devuelve al sistema los búferes libres del motor (tras una página sin memoria, antes de que Python la lea)."""
        liberar = getattr(self, "_liberar_memoria", None)
        if liberar is not None:
            try:
                liberar()
            except Exception:    # noqa: BLE001 - soltar memoria nunca tumba la lectura
                pass

    def cerrar(self) -> None:
        self._cerrado = True
        with self._candado:
            for corte in self._vivas:
                corte.cancelar()         # las llamadas en vuelo terminan en su siguiente línea
            self._libre.notify_all()     # una llamada que esperaba memoria sale con «cerrada»
        try:
            self._nativo.liberar()
        except Exception:        # nunca enmascarar el cierre
            pass


def lineas_de(res: dict) -> tuple[list[Linea], int, int]:
    """Dict del motor → ``(todas, n_dudosas, n_volteadas)`` con la misma convención de ``Legere._ocr_nucleo``.

    Las buenas salen en orden de lectura con su ``orden`` previo al des-guionado (la línea unida conserva el de la
    primera y las absorbidas dejan hueco); las dudosas, al final con numeración continua.
    """
    cajas = res["cajas"]
    n = len(res["textos"])
    n_dud = int(res["n_dudosas"])
    corte = n - n_dud
    ordenes: list[int] = []
    siguiente = 0
    for i in range(corte):
        ordenes.append(siguiente)
        siguiente += max(len(res["detalles"][i]), 1)
    base = ordenes[-1] + 1 if corte else 0       # las dudosas siguen al MAYOR de las buenas (el de la última)
    ordenes.extend(base + k for k in range(n_dud))
    todas: list[Linea] = []
    for i in range(n):
        caja = (float(cajas[i, 0]), float(cajas[i, 1]), float(cajas[i, 2]), float(cajas[i, 3]))
        palabras = []
        for caracteres, confs, pasos, t, ancho_lote, ancho_contenido, env in res["detalles"][i]:
            posiciones = posiciones_en_imagen(pasos, t, ancho_lote, ancho_contenido, env[0], env[2])
            palabras.extend(construir_palabras(caracteres, confs, posiciones, env))
        todas.append(Linea(texto=res["textos"][i], caja=caja, confianza=float(res["confianzas"][i]),
                           palabras=palabras, orden=ordenes[i]))
    return todas, n_dud, int(res["n_volteadas"])
