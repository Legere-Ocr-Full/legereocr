"""Servidor MCP por stdio (JSON-RPC 2.0, una línea por mensaje), sin dependencias externas.

Herramientas: ``ocr`` (texto), ``markdown`` y ``ubicar`` (dónde está un valor). Corre los
documentos con la misma cola y los mismos procesos trabajadores que el servicio HTTP (plazo,
límites de ``limites.py``, tope de memoria, reciclado).

Rutas: el cliente MCP manda rutas LOCALES, así que solo se aceptan dentro de las raíces que
configuró el operador (``--raiz`` o ``LEGERE_MCP_RAICES``). Se resuelven enlaces simbólicos,
uniones (junctions) y ``..`` antes de comparar, y se vuelve a comprobar la ruta REAL del
descriptor ya abierto: cambiar un componente por un enlace entre la validación y la apertura
(TOCTOU) no saca el archivo de la raíz. El trabajador procesa una copia privada, nunca el original.
"""

from __future__ import annotations

import argparse
import json
import math
import logging
import os
import re
import stat
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from legereocr._ingles import (MCP_ARGUMENTOS, MCP_DESCRIPCIONES, MCP_DESCRIPCIONES_ARGUMENTOS, MCP_HERRAMIENTAS,
                               MCP_TITULOS, VALORES_TIPO_VALOR, invertir, traducir_claves, unir_nombres)
from legereocr.servicio.cola import ColaLlena, Gestor, ServicioApagandose, AlmacenamientoLleno, Trabajo
from legereocr.servicio.config import ConfigError, Configuracion, raices_mcp
from legereocr.servicio.trabajador import detectar_extension

_log = logging.getLogger("legereocr.servicio.mcp")

VERSIONES = ("2025-06-18", "2025-03-26", "2024-11-05")
MAX_LINEA = 1024 * 1024
MAX_SALIDA = 1_000_000   # caracteres devueltos por herramienta
MAX_PENDIENTES = 64      # tools/call aceptadas sin responder (en curso + en espera): más allá, ERROR_OCUPADO
ERROR_OCUPADO = -32000   # JSON-RPC, rango del servidor: demasiadas llamadas pendientes, reintentar luego

_RUTA = {"type": "string", "description": "ruta del PDF o imagen (absoluta, o relativa a la primera raíz)"}
_PAGINAS = {"type": "string", "description": "N o N-M (desde 1); por defecto todas"}
HERRAMIENTAS = [
    {"name": "ocr", "title": "OCR de un documento",
     "description": "Texto de un PDF o imagen escaneada (orden de lectura, sin líneas dudosas).",
     "inputSchema": {"type": "object", "properties": {"ruta": _RUTA, "paginas": _PAGINAS},
                     "required": ["ruta"], "additionalProperties": False},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "markdown", "title": "Markdown de un documento",
     "description": "Markdown semántico (títulos, párrafos, listas, campos y, con tablas=true, tablas).",
     "inputSchema": {"type": "object", "properties": {"ruta": _RUTA, "paginas": _PAGINAS,
                                                      "tablas": {"type": "boolean"},
                                                      "sin_marginales": {"type": "boolean"},
                                                      "sin_figuras": {"type": "boolean"}},
                     "required": ["ruta"], "additionalProperties": False},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "ubicar", "title": "Ubicar un valor",
     "description": "Dónde está un valor en el documento (o que no está): páginas, cajas y confianza.",
     "inputSchema": {"type": "object", "properties": {
         "ruta": _RUTA, "valor": {"type": "string"}, "tipo": {"type": "string"},
         "umbral": {"type": "number", "exclusiveMinimum": 0, "maximum": 1}},
         "required": ["ruta", "valor"], "additionalProperties": False},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
]


def _herramientas_en() -> list[dict]:
    """``tools/list`` en inglés (``LEGERE_MCP_IDIOMA=en``): nombres, títulos, descripciones y argumentos."""
    salida = []
    for h in HERRAMIENTAS:
        es = h["name"]
        esquema = h["inputSchema"]
        props = {}
        for nombre, prop in esquema["properties"].items():
            prop = dict(prop)
            if nombre in MCP_DESCRIPCIONES_ARGUMENTOS:
                prop["description"] = MCP_DESCRIPCIONES_ARGUMENTOS[nombre]
            props[MCP_ARGUMENTOS[nombre]] = prop
        salida.append({**h, "name": MCP_HERRAMIENTAS[es], "title": MCP_TITULOS[es],
                       "description": MCP_DESCRIPCIONES[es],
                       "inputSchema": {**esquema, "properties": props,
                                       "required": [MCP_ARGUMENTOS[r] for r in esquema["required"]]}})
    return salida


def _idioma_en() -> bool:
    return os.environ.get("LEGERE_MCP_IDIOMA", "").strip().lower() == "en"


def _normalizar_llamada(nombre, args):
    """Nombre de herramienta y argumentos en español, vengan en el idioma que vengan (los dos valen SIEMPRE).

    Un mismo argumento con los dos nombres es un error (``ArgumentosInvalidos``).
    """
    nombre = invertir(MCP_HERRAMIENTAS).get(nombre, nombre) if isinstance(nombre, str) else nombre
    if isinstance(args, dict):
        try:
            args = unir_nombres(args, MCP_ARGUMENTOS, "argumento")
        except ValueError as exc:
            raise ArgumentosInvalidos(str(exc)) from None
        if isinstance(args.get("tipo"), str) and args["tipo"] in VALORES_TIPO_VALOR:   # lista o dict: no hashea
            args["tipo"] = VALORES_TIPO_VALOR[args["tipo"]]
    return nombre, args


TIPOS_VALOR = tuple(VALORES_TIPO_VALOR.values())   # = anclaje.TIPOS (la prueba lo vigila)


class RutaNoPermitida(Exception):
    pass


class ArgumentosInvalidos(Exception):
    pass


def _dentro(ruta: str, raices: list[Path]) -> bool:
    r = os.path.normcase(os.path.abspath(ruta))
    for raiz in raices:
        b = os.path.normcase(str(raiz))
        try:
            if os.path.commonpath([r, b]) == b:
                return True
        except ValueError:   # otra unidad
            continue
    return False


def _es_unc_o_dispositivo(ruta: str) -> bool:
    return sys.platform == "win32" and len(ruta) >= 2 and ruta[0] in "\\/" and ruta[1] in "\\/"


_MAX_SALTOS = 40
_LARGA = "\\\\?\\"          # prefijo de ruta larga de Win32


def _destino_es_red(destino: str) -> bool:
    """Destino de un enlace que es UNC o de dispositivo (el prefijo de ruta larga seguido de unidad es local)."""
    d = destino.replace("/", "\\")
    if d.startswith(_LARGA) and len(d) > 5 and d[5] == ":":
        return False
    return d.startswith("\\\\")


def _es_union(ruta) -> bool:
    """``os.path.isjunction`` (Python 3.12+); antes, lo mismo que hace por dentro: una unión de Windows es un punto de
    reanálisis ``IO_REPARSE_TAG_MOUNT_POINT``. Fuera de Windows no hay uniones."""
    if hasattr(os.path, "isjunction"):
        return os.path.isjunction(ruta)
    try:
        st = os.lstat(ruta)
    except (OSError, ValueError):
        return False
    return getattr(st, "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT


def _enlace_hacia_red(ruta: str, saltos: int = 0) -> bool:
    """¿Resolver ``ruta`` atravesaría un enlace simbólico hacia una ruta UNC o de dispositivo?

    Recorre los prefijos de arriba abajo con ``lstat`` (no sigue el último componente) y lee cada enlace con
    ``readlink`` (no lo abre): ningún paso toca la red. Windows resuelve ``..`` léxicamente, como ``abspath``.
    Las uniones (junctions) solo apuntan a volúmenes locales y se atraviesan como carpetas.
    """
    if saltos > _MAX_SALTOS:
        return True
    p = Path(os.path.abspath(ruta))
    partes = p.parts
    actual = Path(partes[0])
    for i, parte in enumerate(partes[1:], start=1):
        actual = actual / parte
        try:
            # las uniones también: hoy Windows no atraviesa una con destino \??\UNC\ (error 4392), pero se crean sin
            # privilegio y no se depende de esa regla del sistema
            if not (os.path.islink(actual) or _es_union(actual)):
                continue
            destino = os.readlink(actual)
        except (OSError, ValueError):
            return False          # no existe o no se lee: realpath no llegará a la red por aquí
        if _destino_es_red(destino):
            return True
        if destino.startswith(_LARGA):
            destino = destino[4:]
        siguiente = Path(destino) if Path(destino).is_absolute() else actual.parent / destino
        return _enlace_hacia_red(str(siguiente.joinpath(*partes[i + 1:])), saltos + 1)
    return False


def resolver_ruta(ruta, raices: list[Path]) -> Path:
    """Ruta real (enlaces y ``..`` resueltos) de un archivo dentro de las raíces; si no, RutaNoPermitida."""
    if not isinstance(ruta, str) or not ruta.strip() or "\x00" in ruta or len(ruta) > 4096:
        raise RutaNoPermitida("ruta inválida")
    candidata = Path(ruta.strip())
    if not candidata.is_absolute():
        candidata = raices[0] / candidata
    # flujos alternos (archivo:flujo, ::$DATA): contenido oculto al listar la raíz; ningún nombre NTFS lleva «:»
    if sys.platform == "win32" and ":" in str(candidata)[2:]:
        raise RutaNoPermitida("la ruta no puede nombrar un flujo alterno (:)")
    # realpath abre la ruta: con \\host\recurso Windows conectaría por SMB y entregaría el hash NTLM de la
    # cuenta del servicio. Una ruta UNC o de dispositivo solo pasa si ya está dentro de una raíz sin tocar disco.
    if _es_unc_o_dispositivo(str(candidata)) and not _dentro(str(candidata), raices):
        raise RutaNoPermitida("la ruta está fuera de las raíces permitidas")
    # y lo mismo si la ruta léxica es local pero un enlace simbólico del camino lleva a una ruta UNC
    if sys.platform == "win32" and _enlace_hacia_red(str(candidata)):
        raise RutaNoPermitida("la ruta está fuera de las raíces permitidas")
    real = os.path.realpath(candidata)
    if not _dentro(real, raices):
        raise RutaNoPermitida("la ruta está fuera de las raíces permitidas")
    if not os.path.isfile(real):
        raise RutaNoPermitida("no existe un archivo en esa ruta dentro de las raíces permitidas")
    return Path(real)


def _ruta_del_descriptor(fd: int) -> str | None:
    """Ruta final del archivo ABIERTO (lo que de verdad se va a leer)."""
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD,
                                                  wintypes.DWORD]
        buf = ctypes.create_unicode_buffer(32768)
        n = k32.GetFinalPathNameByHandleW(wintypes.HANDLE(msvcrt.get_osfhandle(fd)), buf, 32768, 0)
        if not n:
            return None
        ruta = buf.value
        if ruta.startswith("\\\\?\\UNC\\"):
            return "\\\\" + ruta[8:]
        return ruta[4:] if ruta.startswith("\\\\?\\") else ruta
    for enlace in (f"/proc/self/fd/{fd}", f"/dev/fd/{fd}"):
        try:
            return os.readlink(enlace)
        except OSError:
            continue
    return None


_CAMBIO = "la ruta cambió durante la apertura y quedó fuera de las raíces"


def _abrir_sin_enlaces_win(real: Path) -> int:
    """Abre ``real`` (ya resuelta) componente a componente SIN atravesar enlaces ni uniones.

    ``os.open`` seguía un enlace puesto entre la validación y la apertura: con destino UNC, Windows conectaba por
    SMB (hash NTLM) antes de que la verificación del descriptor lo rechazara. Aquí cada carpeta se abre con
    ``FILE_FLAG_OPEN_REPARSE_POINT`` y sin ``FILE_SHARE_DELETE``: un enlace aparecido se ve (no se sigue) y las
    carpetas ya abiertas no se pueden renombrar ni reemplazar hasta abrir el archivo.
    """
    import ctypes
    import msvcrt
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    invalido = wintypes.HANDLE(-1).value

    class _Etiqueta(ctypes.Structure):
        _fields_ = [("atributos", wintypes.DWORD), ("etiqueta", wintypes.DWORD)]

    texto = str(real)
    larga = ("\\\\?\\UNC\\" + texto[2:]) if texto.startswith("\\\\") else ("\\\\?\\" + texto)
    partes = Path(larga).parts            # ('\\\\?\\C:\\', 'a', 'b', 'doc.pdf')
    abiertos: list = []

    def abrir(ruta: str, acceso: int, reparse: bool) -> int:
        banderas = 0x02000000 | (0x00200000 if reparse else 0)   # BACKUP_SEMANTICS | OPEN_REPARSE_POINT
        h = k32.CreateFileW(ruta, acceso, 0x1 | 0x2, None, 3, banderas, None)   # compartir lectura/escritura
        if not h or h == invalido:
            raise RutaNoPermitida("no existe un archivo en esa ruta dentro de las raíces permitidas")
        abiertos.append(h)
        return h

    def etiqueta(h) -> _Etiqueta:
        info = _Etiqueta()
        if not k32.GetFileInformationByHandleEx(h, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise RutaNoPermitida(_CAMBIO)
        return info

    def suplanta(info: _Etiqueta) -> bool:   # enlace simbólico, unión u otro reparse que redirige el nombre
        return bool(info.atributos & 0x400) and bool(info.etiqueta & 0x20000000)

    try:
        actual = partes[0]
        for parte in partes[1:-1]:
            actual = os.path.join(actual, parte)
            if suplanta(etiqueta(abrir(actual, 0x80, True))):          # FILE_READ_ATTRIBUTES
                raise RutaNoPermitida(_CAMBIO)
        actual = os.path.join(actual, partes[-1])
        h = abrir(actual, 0x80000000, True)                              # GENERIC_READ, sin seguir nada
        info = etiqueta(h)
        if suplanta(info) or info.atributos & 0x10:                      # enlace o carpeta
            raise RutaNoPermitida(_CAMBIO)
        if info.atributos & 0x400:
            # reparse que no redirige (deduplicación, archivos en la nube): se lee por su filtro, reabriendo con el
            # primero aún abierto sin FILE_SHARE_DELETE (nadie lo pudo cambiar entre medias)
            h = abrir(actual, 0x80000000, False)
        abiertos.remove(h)
        return msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY)
    finally:
        for h in abiertos:
            k32.CloseHandle(h)


def _abrir_sin_enlaces_posix(real: Path) -> int:
    """Lo mismo con ``openat``: cada componente con ``O_NOFOLLOW`` y el final con ``O_NONBLOCK`` (una FIFO puesta
    en su lugar no cuelga el hilo) y solo si es un archivo regular."""
    import stat
    partes = Path(real).parts
    fd = os.open(partes[0], os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        for parte in partes[1:-1]:
            try:
                nuevo = os.open(parte, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError:
                raise RutaNoPermitida(_CAMBIO) from None
            os.close(fd)
            fd = nuevo
        try:
            final = os.open(partes[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        except OSError:
            raise RutaNoPermitida(_CAMBIO) from None
    finally:
        os.close(fd)
    if not stat.S_ISREG(os.fstat(final).st_mode):
        os.close(final)
        raise RutaNoPermitida(_CAMBIO)
    return final


def abrir_sin_enlaces(real: Path) -> int:
    """Descriptor de solo lectura de ``real`` sin seguir ningún enlace aparecido después de validarla."""
    return _abrir_sin_enlaces_win(real) if sys.platform == "win32" else _abrir_sin_enlaces_posix(real)


def copiar_validado(real: Path, raices: list[Path], carpeta: Path, maximo: int) -> Path:
    """Copia el archivo a la carpeta privada del trabajo verificando el descriptor abierto."""
    fd = abrir_sin_enlaces(real)
    try:
        final = _ruta_del_descriptor(fd)
        if final is None:   # sin forma de leer la ruta del descriptor: mismo archivo que el validado
            st, st_fd = os.stat(real), os.fstat(fd)
            ok = (st.st_ino, st.st_dev) == (st_fd.st_ino, st_fd.st_dev)
        else:
            ok = _dentro(final, raices)
        if not ok:
            raise RutaNoPermitida("la ruta cambió durante la apertura y quedó fuera de las raíces")
        tam = os.fstat(fd).st_size
        if tam > maximo:
            raise ArgumentosInvalidos(f"el archivo supera {maximo // 2 ** 20} MiB")
        with os.fdopen(fd, "rb", closefd=False) as origen:
            datos = origen.read(maximo + 1)
    finally:
        os.close(fd)
    if len(datos) > maximo:
        raise ArgumentosInvalidos(f"el archivo supera {maximo // 2 ** 20} MiB")
    ext = detectar_extension(datos[:1024])
    if ext is None:
        raise ArgumentosInvalidos("el archivo no es PDF, PNG, JPEG, TIFF, BMP ni WEBP")
    destino = carpeta / ("entrada" + ext)
    destino.write_bytes(datos)
    return destino


def _parametros(nombre: str, args: dict) -> tuple[str, dict]:
    if not isinstance(args, dict):
        raise ArgumentosInvalidos("arguments debe ser un objeto")
    permitidos = {h["name"]: set(h["inputSchema"]["properties"]) for h in HERRAMIENTAS}[nombre]
    sobran = set(args) - permitidos
    if sobran:
        raise ArgumentosInvalidos(f"argumentos no admitidos: {', '.join(sorted(sobran))[:200]} "
                                  f"(admitidos: {', '.join(sorted(permitidos))})")
    params: dict = {}
    if args.get("paginas"):
        m = re.fullmatch(r"(\d{1,5})(?:-(\d{1,5}))?", str(args["paginas"]).strip())
        if not m or int(m.group(1)) < 1 or int(m.group(2) or m.group(1)) < int(m.group(1)):
            raise ArgumentosInvalidos("paginas debe ser N o N-M (desde 1)")
        params["paginas"] = (int(m.group(1)), int(m.group(2) or m.group(1)))
    if nombre == "markdown" and args.get("tablas") is not None:
        params["tablas"] = bool(args["tablas"])
    if nombre == "markdown":
        for clave in ("sin_marginales", "sin_figuras"):
            if args.get(clave) is not None:
                if not isinstance(args[clave], bool):
                    raise ArgumentosInvalidos(f"{clave} debe ser booleano")
                params[clave] = args[clave]
    if nombre == "ubicar":
        valor = args.get("valor")
        if not isinstance(valor, str) or not valor.strip() or len(valor) > 1000:
            raise ArgumentosInvalidos("valor debe ser texto de 1 a 1000 caracteres")
        params["valor"] = valor
        if args.get("tipo"):
            if str(args["tipo"]) not in TIPOS_VALOR:
                raise ArgumentosInvalidos(f"tipo debe ser uno de {', '.join(TIPOS_VALOR)}")
            params["tipo_valor"] = str(args["tipo"])
        if args.get("umbral") is not None:
            try:
                umbral = float(args["umbral"])
            except (TypeError, ValueError):
                umbral = -1.0
            if not 0.0 < umbral <= 1.0:
                raise ArgumentosInvalidos("umbral debe estar en (0, 1]")
            params["umbral"] = umbral
    return {"ocr": "texto"}.get(nombre, nombre), params


class ServidorMcp:
    def __init__(self, gestor: Gestor, raices: list[Path]):
        self.gestor, self.raices = gestor, raices
        self._escritura = threading.Lock()
        self._en_vuelo: dict = {}          # id JSON-RPC -> id de trabajo (para notifications/cancelled)
        # Llamadas aceptadas que aún esperan hilo y las canceladas en esa espera: antes la cancelación de una llamada
        # que no había empezado (sin entrada en ``_en_vuelo``) se ignoraba y su OCR corría entero igual.
        self._aceptadas: set = set()
        self._canceladas: set = set()
        self._estado = threading.Lock()
        self._hilos = ThreadPoolExecutor(max_workers=4, thread_name_prefix="legere-mcp")
        self._pendientes = threading.BoundedSemaphore(MAX_PENDIENTES)
        self.salida = None

    # ------------------------------------------------------------ herramientas
    def ejecutar(self, nombre: str, args: dict, id_rpc=None) -> dict:
        """Resultado MCP de una herramienta (``isError`` para fallos del documento o de la ruta)."""
        nombre, args = _normalizar_llamada(nombre, args or {})
        tipo, params = _parametros(nombre, args or {})
        try:
            real = resolver_ruta((args or {}).get("ruta"), self.raices)
        except RutaNoPermitida as exc:
            return _texto(f"ruta no permitida: {exc}", error=True)
        g = self.gestor
        with self._estado:
            if id_rpc is not None and id_rpc in self._canceladas:
                return _texto("cancelado: trabajo cancelado", error=True)
        try:
            with g.reservar(1, g.cfg.max_cuerpo) as reserva:
                ident, carpeta = g.nueva_carpeta()
                try:
                    entrada = copiar_validado(real, self.raices, carpeta, g.cfg.max_cuerpo)
                    t = Trabajo(id=ident, tipo=tipo, params=params, dir=carpeta, entrada=entrada,
                                bytes=entrada.stat().st_size, sincrono=True)
                    reserva.confirmar([t])
                except BaseException:
                    g.descartar_carpeta(carpeta)
                    raise
        except RutaNoPermitida as exc:
            return _texto(f"ruta no permitida: {exc}", error=True)
        except ArgumentosInvalidos as exc:
            return _texto(str(exc), error=True)
        except ColaLlena:
            return _texto("el servidor está ocupado (cola llena); reintente más tarde", error=True)
        except (ServicioApagandose, AlmacenamientoLleno):
            return _texto("el servidor no admite trabajos ahora", error=True)
        if id_rpc is not None:
            with self._estado:   # con el candado: una cancelación entre la admisión y este registro no se pierde
                cancelada = id_rpc in self._canceladas
                if not cancelada:
                    self._en_vuelo[id_rpc] = t.id
            if cancelada:
                g.cancelar(t.id, solo_activo=True)
        listo = threading.Event()
        g.al_terminar(t, listo.set)
        listo.wait()
        self._en_vuelo.pop(id_rpc, None)
        try:
            if t.estado != "terminado":
                e = t.error or {}
                return _texto(f"{e.get('codigo', 'error')}: {e.get('mensaje', '')}", error=True)
            texto = (t.dir / t.resultado["archivo"]).read_text(encoding="utf-8")
            if nombre == "ubicar" and _idioma_en():   # LEGERE_MCP_IDIOMA=en: también las claves del JSON
                texto = json.dumps(traducir_claves(json.loads(texto), "en"), ensure_ascii=False)
            if len(texto) > MAX_SALIDA:
                texto = texto[:MAX_SALIDA] + f"\n\n[truncado: {len(texto)} caracteres en total]"
            return _texto(texto)
        finally:
            g.olvidar(t)

    # ------------------------------------------------------------ JSON-RPC
    def manejar(self, mensaje) -> dict | None:
        """Respuesta a un mensaje ya decodificado (None para notificaciones)."""
        if not isinstance(mensaje, dict) or mensaje.get("jsonrpc") != "2.0" or not isinstance(
                mensaje.get("method"), str):
            if isinstance(mensaje, dict) and "method" not in mensaje and ("result" in mensaje or "error" in mensaje):
                return None   # respuesta del cliente a algo que no pedimos
            return _fallo(mensaje.get("id") if isinstance(mensaje, dict) else None, -32600, "petición inválida")
        metodo, id_rpc = mensaje["method"], mensaje.get("id")
        if not _id_valido(id_rpc):   # JSON-RPC: texto, número o null (una lista no se puede usar de clave)
            return _fallo(None, -32600, "petición inválida: id debe ser texto o número")
        params = mensaje.get("params") or {}
        es_notificacion = "id" not in mensaje
        if metodo == "notifications/cancelled":
            pedido = params.get("requestId") if isinstance(params, dict) else None
            trabajo = None
            if _id_valido(pedido):
                with self._estado:
                    trabajo = self._en_vuelo.get(pedido)
                    if trabajo is None and pedido in self._aceptadas:
                        self._canceladas.add(pedido)   # aún sin empezar: no se ejecuta
            if trabajo:
                # solo si sigue activo: terminado, ``cancelar`` lo olvidaba y borraba el resultado que su hilo iba a leer
                self.gestor.cancelar(trabajo, solo_activo=True)
            return None
        if es_notificacion:
            return None
        if metodo == "initialize":
            pedida = params.get("protocolVersion") if isinstance(params, dict) else None
            from legereocr import __version__
            return _ok(id_rpc, {"protocolVersion": pedida if pedida in VERSIONES else VERSIONES[0],
                                "capabilities": {"tools": {"listChanged": False}},
                                "serverInfo": {"name": "legereocr", "version": __version__},
                                "instructions": "OCR local de PDFs e imágenes dentro de las carpetas "
                                                "permitidas por el operador."})
        if metodo == "ping":
            return _ok(id_rpc, {})
        if metodo == "tools/list":
            return _ok(id_rpc, {"tools": _herramientas_en() if _idioma_en() else HERRAMIENTAS})
        if metodo == "tools/call":
            nombre = params.get("name") if isinstance(params, dict) else None
            nombre = invertir(MCP_HERRAMIENTAS).get(nombre, nombre) if isinstance(nombre, str) else nombre
            if nombre not in {h["name"] for h in HERRAMIENTAS}:
                return _fallo(id_rpc, -32602, f"herramienta desconocida: {str(nombre)[:80]}")
            try:
                return _ok(id_rpc, self.ejecutar(nombre, params.get("arguments") or {}, id_rpc))
            except ArgumentosInvalidos as exc:
                return _fallo(id_rpc, -32602, str(exc))
            except Exception as exc:  # noqa: BLE001 - nada interno al cliente
                _log.error("herramienta %s falló: %s", nombre, type(exc).__name__)
                return _fallo(id_rpc, -32603, "error interno")
        return _fallo(id_rpc, -32601, f"método no encontrado: {metodo[:80]}")

    def _escribir(self, respuesta: dict | None) -> None:
        if respuesta is None:
            return
        datos = _serializar(respuesta) + b"\n"
        with self._escritura:
            self.salida.write(datos)
            self.salida.flush()

    def atender(self, entrada, salida) -> None:
        """Bucle principal: lee líneas JSON de ``entrada`` (binario) hasta EOF."""
        self.salida = salida
        while True:
            linea = entrada.readline(MAX_LINEA + 1)
            if not linea:
                break
            if len(linea) > MAX_LINEA and not linea.endswith(b"\n"):
                while (resto := entrada.readline(MAX_LINEA)) and not resto.endswith(b"\n"):
                    pass
                self._escribir(_fallo(None, -32600, "mensaje demasiado grande"))
                continue
            if not linea.strip():
                continue
            try:
                mensaje = json.loads(linea)
            except (ValueError, UnicodeDecodeError, RecursionError):   # «[[[…» anidado dentro del tope de línea
                self._escribir(_fallo(None, -32700, "JSON inválido"))
                continue
            if isinstance(mensaje, list):
                self._escribir(_fallo(None, -32600, "los lotes JSON-RPC no se admiten"))
                continue
            if isinstance(mensaje, dict) and mensaje.get("method") == "tools/call" and "id" in mensaje:
                # la cola del executor no tiene tope: sin este, miles de llamadas (hasta 1 MiB cada una) agotan la RAM
                if not self._pendientes.acquire(blocking=False):
                    self._escribir(_fallo(mensaje["id"] if _id_valido(mensaje["id"]) else None, ERROR_OCUPADO,
                                          "el servidor está ocupado (demasiadas llamadas pendientes); reintente más tarde"))
                    continue
                if _id_valido(mensaje["id"]):
                    with self._estado:
                        self._aceptadas.add(mensaje["id"])
                self._hilos.submit(self._atender_llamada, mensaje)
            else:
                self._escribir(self._manejar_seguro(mensaje))
        self._hilos.shutdown(wait=True)

    def _atender_llamada(self, mensaje) -> None:
        try:
            self._escribir(self._manejar_seguro(mensaje))
        finally:
            if _id_valido(mensaje.get("id")):
                with self._estado:
                    self._aceptadas.discard(mensaje["id"])
                    self._canceladas.discard(mensaje["id"])
            self._pendientes.release()

    def _manejar_seguro(self, mensaje) -> dict | None:
        """Un mensaje malformado responde un error; nunca tumba el bucle (antes, una notificación con
        ``params`` que no era objeto terminaba el servidor)."""
        try:
            return self.manejar(mensaje)
        except Exception as exc:  # noqa: BLE001 - nada interno al cliente
            _log.error("mensaje JSON-RPC no atendido: %s", type(exc).__name__)
            if isinstance(mensaje, dict) and "id" in mensaje and _id_valido(mensaje.get("id")):
                return _fallo(mensaje.get("id"), -32603, "error interno")
            return None


def _serializar(respuesta: dict) -> bytes:
    """JSON estricto en UTF-8. El ``id`` o el método del cliente pueden traer un sustituto suelto (U+D800),
    que ``json.loads`` acepta pero UTF-8 no codifica) o un número no finito (``NaN``, ``1e999``): ninguno debe
    tumbar el bucle ni salir como JSON inválido."""
    try:
        return json.dumps(respuesta, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(respuesta, ensure_ascii=True, allow_nan=False).encode("ascii")
    except ValueError:
        id_rpc = respuesta.get("id")
        if not _id_valido(id_rpc) or (isinstance(id_rpc, float) and not math.isfinite(id_rpc)):
            return _serializar({**respuesta, "id": None})
        # el no finito está en el cuerpo: error tipado con el id del cliente, para que pueda correlacionarlo
        return _serializar(_fallo(id_rpc, -32603, "respuesta no serializable como JSON estricto"))


def _id_valido(id_rpc) -> bool:
    return id_rpc is None or (isinstance(id_rpc, (str, int, float)) and not isinstance(id_rpc, bool))


def _ok(id_rpc, resultado: dict) -> dict:
    return {"jsonrpc": "2.0", "id": id_rpc, "result": resultado}


def _fallo(id_rpc, codigo: int, mensaje: str) -> dict:
    return {"jsonrpc": "2.0", "id": id_rpc, "error": {"code": codigo, "message": mensaje}}


def _texto(texto: str, error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": texto}], "isError": error}


def _canal_privado():
    """El canal JSON-RPC pasa a descriptores propios; 0 y 1 quedan en NUL y stderr.

    Así ningún ``print`` accidental (de este proceso o de una biblioteca) corrompe el protocolo, y
    los trabajadores no heredan la tubería de stdin: en Windows, una lectura síncrona pendiente
    sobre esa tubería bloquea al hijo que la consulta al arrancar (medido: el trabajador no arrancaba).
    """
    sys.stdout.flush()
    entrada = os.fdopen(os.dup(0), "rb")
    salida = os.fdopen(os.dup(1), "wb")
    nulo = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nulo, 0)
    os.close(nulo)
    os.dup2(2, 1)
    sys.stdin = open(os.devnull, encoding="utf-8")
    sys.stdout = sys.stderr
    return entrada, salida


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="legere-mcp", description="LegereOCR MCP server (stdio). Tools: ocr, markdown, locate (Spanish: ubicar).")
    from legereocr._ingles import nombre_perfil_es, opcion_cli
    opcion_cli(p, "--raiz", action="append", metavar="DIR",
               help="allowed folder (repeatable; or LEGERE_MCP_RAICES)")
    opcion_cli(p, "--perfil", type=nombre_perfil_es, metavar="{auto,light,balanced,accurate}",
               help="execution profile")
    opcion_cli(p, "--modelos", metavar="DIR", help="folder with the ONNX models")
    opcion_cli(p, "--plazo", type=int, metavar="SECONDS", help="per-job execution timeout")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(asctime)s legere-mcp %(levelname)s %(message)s")
    try:
        raices = raices_mcp(args.raiz)
        if not raices:
            raise ConfigError(
                "sin raíces permitidas: el servidor solo lee dentro de las carpetas que usted autorice. "
                "Pase --raiz CARPETA (repetible), p. ej. `legere-mcp --raiz C:\\docs` o `legere-mcp --raiz /home/yo/docs`, "
                "o defina LEGERE_MCP_RAICES con las carpetas separadas por "
                f"'{os.pathsep}'. En un cliente MCP: \"args\": [\"--raiz\", \"/ruta/a/sus/documentos\"]")
        cfg = Configuracion.desde_entorno(host="127.0.0.1", perfil=args.perfil, modelos=args.modelos, plazo=args.plazo,
                                          trabajadores=1, cola=4)
    except ConfigError as exc:
        print(f"legere-mcp: {exc}", file=sys.stderr)
        return 2
    entrada, salida = _canal_privado()
    gestor = Gestor(cfg)
    gestor.iniciar()
    try:
        ServidorMcp(gestor, raices).atender(entrada, salida)
    finally:
        gestor.cerrar(gracia=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
