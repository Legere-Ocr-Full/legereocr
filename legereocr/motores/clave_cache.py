"""Clave secreta por instalación para firmar (HMAC-SHA256) las entradas de caché que son código nativo.

Amenaza: quien pueda escribir en la carpeta de caché (otra cuenta, un volumen compartido, una umask
permisiva, un ``LOCALAPPDATA`` apuntado a una carpeta común) NO debe poder hacer que Legere cargue un
modelo compilado suyo. Un sha256 en un manifiesto vecino no basta: se reescriben los dos. La clave vive
FUERA de la carpeta de caché y solo la cuenta actual puede usarla:

* Windows: 32 bytes aleatorios cifrados con DPAPI (ámbito de usuario, entropía propia). Otra cuenta puede
  borrar o pisar el archivo, pero no leer la clave ni fabricar un cifrado que esta cuenta acepte; si no
  descifra, se genera otra (y las entradas firmadas con la vieja dejan de valer).
* POSIX: archivo 0600 dentro de una carpeta 0700, ambos de este usuario, comprobados con ``lstat``/
  ``O_NOFOLLOW``. Si la carpeta o el archivo tienen otro dueño o permisos para grupo/otros, NO se
  corrigen: no hay clave y la caché se apaga.

Sin clave utilizable, ``obtener()`` devuelve ``None`` y el llamador compila sin caché.

Formato común de entrada firmada (``escribir_firmado``/``leer_firmado``), el mismo para los compilados de
OpenVINO y los grafos optimizados de ONNX Runtime: UN archivo = magia + largo + cabecera JSON (componentes de
la clave, largo y sha256 del blob) + HMAC-SHA256 de lo anterior + blob. Se lee con un solo descriptor y se
devuelve el MISMO buffer cuyo sha256 se comprobó (sin TOCTOU entre verificar y cargar).
Solo biblioteca estándar (numpy, opcional, solo para la huella de CPU; se prueba también fuera del paquete).
"""
from __future__ import annotations

import functools
import hashlib
import hmac
import json
import logging
import os
import secrets
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path

_log = logging.getLogger("legereocr.motores.clave_cache")

LONGITUD = 32
_ENTROPIA = b"legereocr/cache-firmada/v1"
_NOMBRE_WIN = "clave_cache.dpapi"
_NOMBRE_POSIX = "clave_cache"
_MAX_ARCHIVO = 4096

_candado = threading.Lock()
_clave: bytes | None = None
_cargada = False


def _dir_base() -> Path:
    """``<LOCALAPPDATA o ~/.cache>/legereocr``: hermana de la carpeta de caché, nunca dentro de ella."""
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".cache") / "legereocr"


def ruta_clave() -> Path:
    if sys.platform == "win32":
        return _dir_base() / _NOMBRE_WIN
    return _dir_base() / "privado" / _NOMBRE_POSIX


def obtener() -> bytes | None:
    """La clave de esta cuenta (cargada o creada una vez por proceso) o ``None`` si no hay una segura."""
    global _clave, _cargada
    if _cargada:
        return _clave
    with _candado:
        if not _cargada:
            try:
                _clave = _cargar_o_crear(ruta_clave())
            except Exception as exc:          # noqa: BLE001  sin clave segura la caché se apaga, nunca falla
                _clave = None
                _log.warning("caché firmada desactivada: sin clave privada (%s: %s)", type(exc).__name__, exc)
            _cargada = True
    return _clave


def _olvidar() -> None:
    """Para pruebas: la próxima ``obtener()`` vuelve a leer el disco."""
    global _clave, _cargada
    with _candado:
        _clave, _cargada = None, False


def _cargar_o_crear(ruta: Path) -> bytes:
    if sys.platform == "win32":
        return _windows(ruta)
    return _posix(ruta)


# ----------------------------------------------------------------------------------------- Windows / DPAPI

def _dpapi(datos: bytes, cifrar: bool) -> bytes:
    import ctypes
    from ctypes import wintypes

    class _Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)      # instancia propia: no pisa argtypes ajenos
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    funcion = crypt32.CryptProtectData if cifrar else crypt32.CryptUnprotectData
    funcion.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.POINTER(_Blob), ctypes.c_void_p,
                        ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
    funcion.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    def _blob(b: bytes):
        buf = ctypes.create_string_buffer(b, len(b))
        return _Blob(len(b), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf

    entrada, _b1 = _blob(datos)
    entropia, _b2 = _blob(_ENTROPIA)
    salida = _Blob()
    if not funcion(ctypes.byref(entrada), None, ctypes.byref(entropia), None, None,
                   0x1, ctypes.byref(salida)):                   # CRYPTPROTECT_UI_FORBIDDEN
        raise OSError(ctypes.get_last_error(), "DPAPI " + ("cifrar" if cifrar else "descifrar"))
    try:
        return ctypes.string_at(salida.pbData, salida.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(salida.pbData, ctypes.c_void_p))


def _publicar(ruta: Path, contenido: bytes, *, pisar: bool) -> None:
    """Escribe en un temporal propio (``mkstemp``: nombre aleatorio, O_EXCL) y lo publica de una vez.

    ``pisar=False``: si otro proceso publicó antes, gana el suyo (``FileExistsError``)."""
    fd, tmp = tempfile.mkstemp(prefix=ruta.name + ".", suffix=".tmp", dir=ruta.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(contenido)
        if pisar:
            os.replace(tmp, ruta)
        elif sys.platform == "win32":
            os.rename(tmp, ruta)                  # en Windows no pisa: FileExistsError si ya está
        else:
            os.link(tmp, ruta)                    # en POSIX link no pisa; rename sí
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _reintentar(funcion):
    """Windows: abrir o reemplazar un archivo que otro proceso está renombrando da un ``PermissionError``
    pasajero (violación de uso compartido). Se reintenta unos 0.5 s antes de rendirse."""
    for intento in range(50):
        try:
            return funcion()
        except PermissionError:
            if intento == 49:
                raise
            time.sleep(0.01)


def _leer_cifrada(ruta: Path) -> bytes | None:
    try:
        with open(ruta, "rb") as f:
            return f.read(_MAX_ARCHIVO + 1)
    except FileNotFoundError:
        return None


def _windows(ruta: Path) -> bytes:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        cifrada = _reintentar(lambda: _leer_cifrada(ruta))
        if cifrada is not None:
            try:
                clave = _dpapi(cifrada, cifrar=False) if len(cifrada) <= _MAX_ARCHIVO else b""
            except OSError:
                clave = b""
            if len(clave) == LONGITUD:
                return clave
            # Ilegible para ESTA cuenta (de otra, corrupta o pisada): una nueva. Las entradas firmadas con
            # la anterior dejan de verificar y se recompilan; quien la pisó no conoce la nueva.
            _log.info("clave de caché ilegible para esta cuenta: se genera otra")
        nueva = secrets.token_bytes(LONGITUD)
        cifrado = _dpapi(nueva, cifrar=True)
        try:
            _reintentar(lambda: _publicar(ruta, cifrado, pisar=cifrada is not None))
        except FileExistsError:
            continue                              # otro proceso la creó a la vez: se usa la suya
        return nueva
    raise OSError("no se pudo fijar la clave de caché")


# ------------------------------------------------------------------------------------------------- POSIX

def _privado_mio(st: os.stat_result) -> bool:
    return st.st_uid == os.geteuid() and not (st.st_mode & 0o077)


def _posix(ruta: Path) -> bytes:
    carpeta = ruta.parent
    carpeta.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(carpeta, 0o700)                  # la umask solo puede quitar bits: nace 0700 o menos
    except FileExistsError:
        pass
    st = os.lstat(carpeta)
    if not stat.S_ISDIR(st.st_mode) or not _privado_mio(st):
        raise PermissionError(f"{carpeta} no es una carpeta privada de este usuario (0700)")
    for _ in range(2):
        try:
            fd = os.open(ruta, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            fd = None
        if fd is not None:
            with os.fdopen(fd, "rb") as f:
                st = os.fstat(f.fileno())
                if not stat.S_ISREG(st.st_mode) or not _privado_mio(st):
                    raise PermissionError(f"{ruta} no es un archivo privado de este usuario (0600)")
                clave = f.read(LONGITUD + 1)
            if len(clave) == LONGITUD:
                return clave
            _log.info("clave de caché con largo inválido: se genera otra")
        nueva = secrets.token_bytes(LONGITUD)
        try:
            _publicar(ruta, nueva, pisar=fd is not None)
        except FileExistsError:
            continue
        return nueva
    raise OSError("no se pudo fijar la clave de caché")


# ------------------------------------------------------------------------------- entradas firmadas (común)

MAX_CABECERA = 1 << 16
LARGO_FIRMA = 32


def firma(clave: bytes, datos: bytes) -> bytes:
    return hmac.new(clave, datos, hashlib.sha256).digest()


def normalizar(componentes: dict) -> dict:
    """Componentes en tipos JSON (se comparan tal cual con lo leído de la cabecera)."""
    return json.loads(json.dumps(componentes, sort_keys=True))


def nombre_entrada(prefijo: str, componentes: dict, extension: str) -> str:
    """``<prefijo><16 hex><extension>``: el hash es solo índice; lo que vale es lo firmado dentro."""
    huella = hashlib.sha256(json.dumps(componentes, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return f"{prefijo}{huella}{extension}"


def _isa_numpy() -> list:
    try:
        try:
            from numpy._core import _multiarray_umath as m
        except ImportError:                                # numpy 1.x
            from numpy.core import _multiarray_umath as m
    except ImportError:                                    # sin numpy: la huella se queda sin ISA
        return []
    return sorted(k for k, v in getattr(m, "__cpu_features__", {}).items() if v)


@functools.lru_cache(maxsize=1)
def _huella_cpu_basica() -> tuple:
    import platform
    return (("isa", tuple(_isa_numpy())), ("maquina", platform.machine()), ("nucleos", os.cpu_count()))


def huella_cpu_basica() -> dict:
    """Lo que hace distinto un grafo o compilado entre CPU sin preguntar a ningún motor: ISA real (CPUID de
    numpy, sin subprocesos), arquitectura y núcleos. Calculada una vez por proceso."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in _huella_cpu_basica()}


MAGIA = b"LEGERE-FIRMA\x01"


def escribir_firmado(ruta: Path, datos: bytes, componentes: dict, *, magia: bytes = MAGIA,
                     clave: bytes | None = None) -> bool:
    """Publica ``datos`` firmados (HMAC con la clave de la cuenta) junto con ``componentes``.

    ``componentes``: todo lo que, si cambia, invalida la entrada (como mínimo el sha256 de la FUENTE
    verificada de la que salieron los bytes, y versiones de lo que los produjo); se firman y al leer se
    exigen idénticos. Atómico (``mkstemp`` con nombre aleatorio + ``os.replace``): nunca hay un estado a
    medias. Sin clave utilizable (``obtener()`` es ``None``) no escribe nada y devuelve ``False``.
    """
    clave = obtener() if clave is None else clave
    if clave is None:
        return False
    cabecera = json.dumps({"componentes": normalizar(componentes), "blob_bytes": len(datos),
                           "blob_sha256": hashlib.sha256(datos).hexdigest()}, sort_keys=True).encode("utf-8")
    prefijo = magia + len(cabecera).to_bytes(4, "big")
    fd, tmp = tempfile.mkstemp(prefix=ruta.name + ".", suffix=".tmp", dir=ruta.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(prefijo + cabecera + firma(clave, prefijo + cabecera))
            f.write(datos)
        os.replace(tmp, ruta)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    return True


def _abrir_regular(ruta: Path):
    """Descriptor de lectura de un archivo REGULAR, sin seguir enlaces ni bloquearse en un FIFO (POSIX)."""
    fd = os.open(ruta, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{ruta} no es un archivo regular")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def leer_firmado(ruta: Path, componentes: dict, *, magia: bytes = MAGIA,
                 clave: bytes | None = None) -> bytes | None:
    """Bytes de la entrada si la firma es de esta cuenta, los componentes son EXACTAMENTE ``componentes`` y
    el sha256 casa, calculado sobre el mismo buffer que se devuelve (un solo descriptor: entregue ESOS bytes
    al parser, nunca reabra la ruta). Si no (o no hay clave utilizable), ``None``: regenere desde la fuente."""
    clave = obtener() if clave is None else clave
    if clave is None:
        return None
    componentes = normalizar(componentes)
    try:
        with _abrir_regular(ruta) as f:
            prefijo = f.read(len(magia) + 4)
            if len(prefijo) != len(magia) + 4 or not prefijo.startswith(magia):
                return None
            largo = int.from_bytes(prefijo[len(magia):], "big")
            if largo > MAX_CABECERA:
                return None
            cabecera = f.read(largo)
            sello = f.read(LARGO_FIRMA)
            if len(cabecera) != largo or not hmac.compare_digest(sello, firma(clave, prefijo + cabecera)):
                return None
            man = json.loads(cabecera.decode("utf-8"))
            tam = man.get("blob_bytes")
            if man.get("componentes") != componentes or not isinstance(tam, int) or tam <= 0:
                return None
            datos = f.read(tam + 1)
        if len(datos) != tam or hashlib.sha256(datos).hexdigest() != man.get("blob_sha256"):
            return None
        return datos
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def crear_carpeta_cache(carpeta: Path) -> None:
    """Crea la carpeta de caché: en POSIX nace 0700 (la umask solo quita bits); en Windows hereda la ACL."""
    carpeta.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(carpeta, 0o700)
    except FileExistsError:
        pass
