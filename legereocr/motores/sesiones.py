"""Creación de sesiones ONNX Runtime con la receta de rendimiento.

Opciones verificadas (10-decisiones-tecnicas.md §2):

* ``ORT_ENABLE_ALL`` + ``optimized_model_filepath``: el grafo optimizado se
  cachea por máquina en ``%LOCALAPPDATA%/legereocr/cache/<nombre>_<hash8>.onnx``
  y los arranques siguientes cargan ese archivo directamente.
* ``ORT_SEQUENTIAL`` con ``inter_op_num_threads = 1`` (DBNet/CRNN son grafos
  secuenciales; el paralelismo inter-op no aplica).
* ``intra_op_num_threads``, ``enable_cpu_mem_arena`` y ``spinning`` salen del
  perfil. Spinning y threadpool: con ``spinning=True`` (servidor
  saturado) las sesiones comparten el threadpool GLOBAL de ORT — un único pool
  de ``intra_op`` hilos para det/rec/cls en vez de 4 pools girando a la vez.
  Con ``spinning=False`` (laptop: batería y convivencia con OpenCV) cada
  sesión lleva su pool con ``session.intra_op.allow_spinning=0``: la API
  Python de ORT no expone el spin control del pool global, y apagar el
  spinning es la mitad crítica del requisito — los pools por sesión duermen
  cuando no hay trabajo, así que no compiten entre sí ni con OpenCV.
  El modo (global o por sesión) se fija UNA vez por proceso con la primera
  sesión: el env de ORT es un singleton y no admite mezclar ambas vías.

INT8: con ``perfil.int8`` activo (perfiles: opt-in explícito ``LEGERE_INT8=1``
o ``Legere(int8=True)``; la auto-activación por VNNI quedó retirada — ver
``perfiles._resolver_int8``)
``crear_sesion`` sustituye el ONNX FP32 por su variante cuantizada — la ruta
explícita de ``perfil.rec_int8``/``perfil.det_int8`` si corresponde a este
modelo, o la convención hermana ``<modelo>_int8.onnx`` junto al FP32. Si no
hay variante, la sesión queda en FP32 sin error: el INT8 es una optimización,
no un requisito.

Integridad: ``crear_sesion`` verifica el SHA-256 del ONNX efectivo (FP32 o
INT8) contra los hashes fijados en ``motores.descarga`` ANTES de cargarlo
(``verificar_modelo``); un modelo alterado en disco lanza
``ModeloAlteradoError``. El digest se cachea por identidad del archivo.
Sin ventana TOCTOU: ORT nunca reabre el modelo por ruta. Recibe los BYTES cuyo
SHA-256 se acaba de comprobar (``leer_modelo_verificado``) o, con caché, los
bytes del grafo optimizado cuya firma y SHA-256 se comprobaron sobre ese mismo
buffer (``_leer_cache_verificado``). Reemplazar el archivo entre la verificación
y la carga ya no cambia lo que se carga.

Caché de grafos (integridad y autenticidad): el grafo optimizado lo parsea ORT (C++ no
endurecido contra entrada hostil) y decide lo que lee el OCR, así que se trata como los
compilados de OpenVINO: cada entrada ``<nombre>_<hash16>.ortc`` es UN archivo firmado con
HMAC-SHA256 y la clave privada de la cuenta (``clave_cache``: DPAPI en Windows, 0600 en
POSIX, FUERA de la carpeta de caché). Lo firmado incluye el SHA-256 del ONNX verificado
del que salió, la versión y la build de ORT, los proveedores, el nivel de optimización y
la huella de la CPU, y el SHA-256 y el largo del grafo. Si la firma no es de esta cuenta,
falta (entradas viejas ``.onnx`` + ``.json`` sin firma) o algo no casa, la entrada se
descarta y se regenera desde el ONNX verificado. Sin clave utilizable (p. ej. POSIX con
permisos abiertos o dueño ajeno) no hay caché: se optimiza en memoria en cada arranque.
ORT escribe el grafo recién optimizado en una carpeta temporal PRIVADA (``mkdtemp``), no
con un nombre predecible en la carpeta de caché; se firman los bytes leídos y comprobados
(coherencia), nunca lo que quede en disco. Las entradas obsoletas del mismo modelo (otro
hash, más de un día) se borran al publicar una nueva.

Cirugía del grafo (``motores/grafo.py``, ``LEGERE_GRAFO=0`` la apaga): DESPUÉS de verificar el sha256 del
ONNX original se pliegan los bloques afines de PP-LCNetV3 en sus convoluciones. Es determinista, solo opera sobre
los bytes ya verificados, y el grafo optimizado resultante se cachea con otra clave y con ``+grafo<N>`` en el
campo ``ort`` firmado (nunca se reusa uno de otra versión de la transformación).

Thread-safety: una ``InferenceSession`` admite ``run()`` concurrente desde
varios hilos (garantía documentada de ONNX Runtime); lo correcto es compartir
UNA sesión por modelo en todo el proceso, no crear una por hilo.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

from . import clave_cache
from . import grafo as grafo_mod
from .dispositivo import avisar_respaldo, resolver_dispositivo

_log = logging.getLogger("legereocr.motores.sesiones")

INTRA_OP_DEFECTO = 4
ARENA_DEFECTO = False
# Arena solo en el reconocedor (perfil.arena_rec): la velocidad del arena viene del rec, la RAM del det.
ARENA_REC_DEFECTO = True
SPINNING_DEFECTO = False
VAR_ARENA_DET = "LEGERE_ARENA_DET"
# Opt-in «H2» (benchmark/velocidad/RESULTADOS-arena-oct20.md): arena también en el detector, con
# kSameAsRequested y encogimiento del arena tras cada run del det (la forma del det cambia por página).
_RUN_SHRINK = ("memory.enable_memory_arena_shrinkage", "cpu:0")


def arena_det_shrink() -> bool:
    """``LEGERE_ARENA_DET=shrink`` (opt-in): arena en el det con encogimiento tras cada run."""
    crudo = os.environ.get(VAR_ARENA_DET, "").strip().lower()
    if crudo in ("", "0", "off", "no"):
        return False
    if crudo == "shrink":
        return True
    _avisar_una_vez(f"arena-det:{crudo}", "%s=%r ignorada (solo vale «shrink»)", VAR_ARENA_DET, crudo)
    return False


def opciones_run_det(sesion):
    """``RunOptions`` con encogimiento del arena para el det, o ``None`` (por defecto y si no es ORT)."""
    if not arena_det_shrink():
        return None
    import onnxruntime as ort

    if not isinstance(sesion, ort.InferenceSession):
        return None
    opciones = ort.RunOptions()
    opciones.add_run_config_entry(*_RUN_SHRINK)
    return opciones

# Modo de threading de ORT en este proceso: None = sin decidir, "global" =
# threadpool global compartido, "sesion" = un pool por sesión. Es estado de
# proceso a la fuerza: el env de ORT es un singleton, y una vez creado CON
# pools globales toda sesión posterior debe usarlos (crear una per-session
# lanza "use_per_session_threads must be false when using a global thread
# pool" — verificado con ORT 1.26), y viceversa: las dos vías no se mezclan.
_candado_threading = threading.Lock()
_modo_threading: str | None = None


def _resolver_modo_threading(ort, spinning: bool, intra_op: int) -> str:
    """Fija (una vez por proceso) si las sesiones comparten el pool global de ORT.

    La PRIMERA sesión del proceso decide: con ``spinning=True`` (perfil
    servidor) se configura el pool global y todas las sesiones lo comparten; si no, pools por sesión. Las sesiones posteriores siguen el modo
    ya fijado aunque su perfil pida otro — mezclar perfiles en un proceso es
    caso de tests, no de uso real.
    """
    global _modo_threading
    with _candado_threading:
        if _modo_threading is None:
            if spinning:
                try:
                    ort.set_global_thread_pool_sizes(int(intra_op), 1)
                    _modo_threading = "global"
                except Exception as exc:
                    _log.warning("threadpool global de ORT no disponible (%s); "
                                 "se usan pools por sesión", exc)
                    _modo_threading = "sesion"
            else:
                _modo_threading = "sesion"
        elif spinning != (_modo_threading == "global"):
            _log.debug("modo de threading ORT ya fijado a %r para este proceso; "
                       "se ignora spinning=%s de esta sesión",
                       _modo_threading, spinning)
        return _modo_threading


def directorio_cache() -> Path:
    """Directorio del caché de grafos optimizados (no se crea hasta usarlo)."""
    base = os.environ.get("LOCALAPPDATA")
    raiz = Path(base) if base else Path.home() / ".cache"
    return raiz / "legereocr" / "cache"


def resolver_ruta_modelo(ruta_onnx: str | Path, perfil=None) -> Path:
    """Ruta efectiva del modelo: la variante INT8 si el perfil la activa y existe.

    Orden de resolución con ``perfil.int8`` verdadero:

    1. ``perfil.rec_int8``/``perfil.det_int8`` cuya base de nombre derive de la
       de ``ruta_onnx`` (así el campo del rec nunca sustituye al det ni a los
       clasificadores de orientación); si el campo es un nombre suelto o una
       ruta inexistente, se busca ese nombre junto al FP32.
    2. Convención hermana: ``<modelo>_int8.onnx`` en el directorio del FP32.

    Sin variante disponible (o ``int8`` falso) devuelve ``ruta_onnx`` intacta.
    """
    ruta = Path(ruta_onnx)
    if not getattr(perfil, "int8", False):
        return ruta
    prefijo = f"{ruta.stem}_int8"
    for atributo in ("rec_int8", "det_int8"):
        cruda = getattr(perfil, atributo, None)
        if not cruda:
            continue
        candidata = Path(cruda)
        if not candidata.stem.startswith(prefijo):
            continue  # variante de OTRO modelo: no aplica a esta ruta
        if not candidata.is_file():
            candidata = ruta.with_name(candidata.name)
        if candidata.is_file():
            _log.info("modelo %s: variante INT8 %s", ruta.name, candidata)
            return candidata
    hermana = ruta.with_name(f"{prefijo}{ruta.suffix}")
    if hermana.is_file():
        _log.info("modelo %s: variante INT8 %s (convención hermana)", ruta.name, hermana)
        return hermana
    return ruta


VAR_VERIFICAR_MODELOS = "LEGERE_VERIFICAR_MODELOS"

# Digest de cada modelo leído en este proceso, por identidad del archivo (ruta,
# inodo/file-id, tamaño, mtime, ctime): una nueva instancia ``Legere`` no relee
# ni re-hashea los ONNX. El digest completo sirve a la integridad y a la clave
# (firmada) del caché de grafos optimizados.
_candado_digest = threading.Lock()
_estados_sha256: dict[tuple, tuple[str, object]] = {}
_avisados: set[str] = set()


def _identidad(ruta: Path) -> tuple:
    st = ruta.stat()
    return (str(ruta.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _estado_sha256(ruta: Path) -> tuple[str, object]:
    """``(sha256 hex del contenido, estado hashlib tras el contenido)``, cacheado.

    Si el archivo cambia mientras se lee, el resultado vale para esta llamada
    pero no se cachea (la siguiente vuelve a leer).
    """
    antes = _identidad(ruta)
    with _candado_digest:
        previo = _estados_sha256.get(antes)
    if previo is not None:
        return previo
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while bloque := f.read(1 << 20):
            h.update(bloque)
    resultado = (h.hexdigest(), h)
    if _identidad(ruta) == antes:
        with _candado_digest:
            _estados_sha256[antes] = resultado
    return resultado


def _verificacion_activa() -> bool:
    """``LEGERE_VERIFICAR_MODELOS``: ausente o ``1`` = verificar; ``0`` = desactivar.

    Una errata NO desactiva la verificación (warning y sigue activa).
    """
    crudo = os.environ.get(VAR_VERIFICAR_MODELOS, "").strip()
    if crudo in ("", "1"):
        return True
    if crudo == "0":
        return False
    _log.warning("%s=%r ignorada (valores: 1 o 0): la verificación de modelos "
                 "sigue activa", VAR_VERIFICAR_MODELOS, crudo)
    return True


def _avisar_una_vez(clave: str, mensaje: str, *args) -> None:
    with _candado_digest:
        if clave in _avisados:
            return
        _avisados.add(clave)
    _log.warning(mensaje, *args)


def _digest_cacheado(ruta: Path) -> bool:
    """¿Ya se hasheó este archivo (misma identidad en disco) en este proceso?"""
    try:
        clave = _identidad(ruta)
    except OSError:
        return False
    with _candado_digest:
        return clave in _estados_sha256


def leer_modelo_verificado(ruta: str | Path) -> tuple[bytes, str]:
    """``(bytes, sha256)`` del modelo, leído UNA vez y verificado sobre esos mismos bytes.

    Misma política que ``verificar_modelo``, pero el SHA-256 se calcula sobre el
    buffer que luego recibe el motor: quien reemplace el archivo después de la
    lectura no cambia lo que se carga (cierra el TOCTOU de verificar-y-reabrir).
    """
    ruta = Path(ruta)
    antes = _identidad(ruta)
    datos = ruta.read_bytes()
    h = hashlib.sha256(datos)
    sha = _comprobar_sha(ruta, h.hexdigest())
    if _identidad(ruta) == antes:
        with _candado_digest:
            _estados_sha256[antes] = (sha, h)
    return datos, sha


def verificar_modelo(ruta: str | Path) -> str:
    """Exige que el ONNX en disco coincida con un SHA-256 fijado en código.

    Se llama al CREAR cada sesión, antes de que onnxruntime parsee el archivo
    (y aunque exista su grafo optimizado en caché). La referencia sale del
    registro de ``motores.descarga`` por nombre de archivo, incluidas las
    variantes ``*_int8.onnx``. Devuelve el SHA-256 calculado.

    - Coincide → se carga.
    - No coincide → ``ModeloAlteradoError`` (subclase de ``ErrorDescarga``),
      salvo ``LEGERE_VERIFICAR_MODELOS=0`` explícito (warning una vez).
    - Archivo sin referencia (modelo propio) → se carga con warning una vez.

    Costo: una lectura + sha256 por archivo y proceso; repetir la carga del mismo
    archivo sin cambios (misma identidad en disco) no relee nada. Decide si el
    modelo se acepta; lo que se CARGA sale de ``leer_modelo_verificado``.
    """
    ruta = Path(ruta)
    sha, _ = _estado_sha256(ruta)
    return _comprobar_sha(ruta, sha)


def _comprobar_sha(ruta: Path, sha: str) -> str:
    """Política de integridad sobre un SHA-256 ya calculado (ver ``verificar_modelo``)."""
    from .descarga import ModeloAlteradoError, sha256_conocidos_de_archivo

    conocidos = sha256_conocidos_de_archivo(ruta.name)
    if conocidos is None:
        _avisar_una_vez(f"sin-referencia:{ruta}",
                        "modelo %s sin SHA-256 de referencia en el registro: se "
                        "carga SIN verificar su integridad", ruta)
        return sha
    if sha in conocidos:
        return sha
    if not _verificacion_activa():
        _avisar_una_vez(f"desactivada:{ruta}:{sha}",
                        "modelo %s: SHA-256 %s... NO coincide con los fijados en "
                        "el código; se carga porque %s=0", ruta, sha[:12],
                        VAR_VERIFICAR_MODELOS)
        return sha
    esperados = ", ".join(sorted(h[:12] + "..." for h in conocidos))
    raise ModeloAlteradoError(
        f"modelo '{ruta}': SHA-256 {sha[:12]}... no coincide con los fijados en el "
        f"código ({esperados}): archivo alterado o corrupto, NO se carga. Vuelva a "
        "obtenerlo (python -m legereocr.motores.descarga, o el paquete de modelos "
        f"del release); si es una conversión propia legítima, {VAR_VERIFICAR_MODELOS}=0.")


def _opciones_ligeras(ort):
    """``SessionOptions`` de las sesiones auxiliares (UVDoc, modelos verificados, fórmulas, gráficos): sin arena de CPU ni
    patrón de memoria salvo ``LEGERE_ARENA=1``. Con las opciones por defecto de ORT el arena retiene las activaciones del
    mayor tamaño visto durante el resto del proceso (UVDoc: ~460 MB); la salida no cambia."""
    crudo = os.environ.get("LEGERE_ARENA", "").strip().lower()
    arena = ARENA_DEFECTO if not crudo else crudo not in ("0", "false", "no", "off")
    opciones = ort.SessionOptions()
    opciones.log_severity_level = 3
    if not arena:
        opciones.enable_cpu_mem_arena = False
        opciones.enable_mem_pattern = False
    return opciones


def _opciones(ort, intra_op: int, arena: bool, spinning: bool):
    opciones = ort.SessionOptions()
    opciones.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opciones.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opciones.enable_cpu_mem_arena = bool(arena)
    opciones.log_severity_level = 3
    if os.environ.get("LEGERE_PROFILING"):
        # Profiling de ORT SOLO bajo demanda (diagnóstico de rendimiento): el
        # valor es el prefijo del JSON de traza; la traza se vuelca al llamar
        # session.end_profiling() o al destruir la sesión. Jamás por defecto.
        opciones.enable_profiling = True
        opciones.profile_file_prefix = os.environ["LEGERE_PROFILING"]
    if _resolver_modo_threading(ort, spinning, intra_op) == "global":
        # threadpool global compartido det/rec/cls (spinning ON es el
        # default del pool global; los tamaños per-session se ignoran con él).
        opciones.use_per_session_threads = False
    else:
        opciones.intra_op_num_threads = int(intra_op)
        opciones.inter_op_num_threads = 1
        # allow_spinning solo surte efecto en pools por sesión (# spinning OFF en la laptop — los hilos duermen entre inferencias).
        opciones.add_session_config_entry("session.intra_op.allow_spinning",
                                          "1" if spinning else "0")
    return opciones


_LONGITUD_HASH_CACHE = 16
_EDAD_MIN_OBSOLETA_S = 24 * 3600
_MAGIA = b"LEGERE-ORTC\x01"
EXTENSION_CACHE = ".ortc"
_OPTIMIZACION = "ORT_ENABLE_ALL"           # la de ``_opciones``: el grafo serializado depende de ella


def componentes_cache(ort, sha_modelo: str, version_ort: str,
                      proveedores=("CPUExecutionProvider",)) -> dict:
    """Todo lo que, si cambia, invalida un grafo optimizado (va FIRMADO dentro de la entrada).

    ``version_ort`` ya trae ``+grafo<N>`` si se aplicó la cirugía del grafo. Con ``ORT_ENABLE_ALL`` el
    grafo serializado lleva transformaciones de layout propias de la CPU (NCHWc, cuyo bloque depende de
    AVX-512 o AVX2): de ahí la huella de CPU. La build y los proveedores disponibles separan paquetes de
    ORT con el mismo número de versión.
    """
    build = getattr(ort, "get_build_info", None)
    return clave_cache.normalizar({
        "formato": 1, "modelo_sha256": sha_modelo, "ort": version_ort,
        "ort_build": str(build()) if callable(build) else None,
        "proveedores": list(proveedores), "disponibles": list(ort.get_available_providers()),
        "optimizacion": _OPTIMIZACION, "cpu": clave_cache.huella_cpu_basica()})


def ruta_entrada(carpeta: Path, stem: str, componentes: dict) -> Path:
    return Path(carpeta) / clave_cache.nombre_entrada(f"{stem}_", componentes, EXTENSION_CACHE)


def _leer_cache_verificado(entrada: Path, componentes: dict, clave: bytes) -> bytes | None:
    """Bytes del grafo cacheado si la firma es de esta cuenta y casan modelo, ORT, proveedores y CPU.

    El SHA-256 se calcula sobre el MISMO buffer que se entrega a ORT (un solo descriptor).
    """
    return clave_cache.leer_firmado(entrada, componentes, magia=_MAGIA, clave=clave)


def _cache_valido(entrada: Path, componentes: dict, clave: bytes) -> bool:
    return _leer_cache_verificado(entrada, componentes, clave) is not None


def _descartar_cache(entrada: Path) -> None:
    try:
        entrada.unlink(missing_ok=True)
    except OSError:
        pass


def limpiar_obsoletas(carpeta: Path, stem: str, vigente: Path) -> int:
    """Borra del caché las entradas del MISMO modelo con otro hash y más de un día.

    Casa solo ``<stem>_<hex>`` exacto (el ``_int8`` de otro modelo no es un hash hex,
    así que no se confunde): entradas firmadas ``.ortc``, las viejas sin firma
    (``.onnx`` + ``.json``) y temporales huérfanos de procesos muertos. Devuelve cuántos archivos borró. Nunca falla: es mantenimiento.
    """
    patron = re.compile(rf"^{re.escape(stem)}_[0-9a-f]{{8,{_LONGITUD_HASH_CACHE}}}"
                        r"(\.json|\.onnx|\.ortc)$")
    # .pid[.hilo].tmp.* (formato viejo) o el temporal de mkstemp de una publicación cortada
    huerfano = re.compile(rf"^{re.escape(stem)}_[0-9a-f]+((\.\d+)+\.tmp\.(onnx|json)|\.ortc\.\w+\.tmp)$")
    borrados = 0
    ahora = time.time()
    try:
        entradas = list(carpeta.iterdir())
    except OSError:
        return 0
    vigentes = {vigente.name}
    for ruta in entradas:
        if ruta.name in vigentes or not (patron.match(ruta.name) or huerfano.match(ruta.name)):
            continue
        try:
            if ahora - ruta.stat().st_mtime < _EDAD_MIN_OBSOLETA_S:
                continue
            ruta.unlink()
            borrados += 1
        except OSError:
            continue
    if borrados:
        _log.info("caché de grafos: %d archivos obsoletos de %s borrados", borrados, stem)
    return borrados


def _cache_coherente(ort, grafo: Path | bytes, sesion) -> bool:
    """El grafo serializado debe exponer las MISMAS entradas que la sesión original.

    Los ONNX multilingües oficiales (exportados desde Paddle con ``p2o.*``) pierden
    sus initializers al serializar con ``ORT_ENABLE_ALL``: el caché recargado pide 53
    entradas en vez de ``x`` y toda inferencia falla. Un caché incoherente no se publica.
    ``grafo``: la ruta del temporal o, mejor, sus bytes ya leídos (los mismos que se
    hashean para el manifiesto).
    """
    try:
        opciones = ort.SessionOptions()
        opciones.log_severity_level = 4
        opciones.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opciones.intra_op_num_threads = 1
        fuente = grafo if isinstance(grafo, bytes) else str(grafo)
        recargada = ort.InferenceSession(fuente, sess_options=opciones,
                                         providers=["CPUExecutionProvider"])
        _soltar_bytes(recargada)
        return ([i.name for i in recargada.get_inputs()]
                == [i.name for i in sesion.get_inputs()])
    except Exception:
        return False


def _soltar_bytes(sesion) -> None:
    """Que la sesión de ORT no retenga la copia Python de los bytes del modelo.

    ``InferenceSession(bytes)`` guarda el buffer mientras viva la sesión, solo para
    re-crearla en el *fallback* de proveedor (CUDA/TensorRT -> CPU), que en CPU no
    aplica: se apaga ese fallback y se suelta el buffer (si no, cada sesión
    retendría una copia completa del modelo: ~90 MB el det_server).
    """
    if getattr(sesion, "_model_bytes", None) is not None:
        sesion.disable_fallback()
        sesion._model_bytes = None


def abrir_sesion_bytes(datos: bytes, opciones=None, proveedores=("CPUExecutionProvider",)):
    """``InferenceSession`` desde bytes YA verificados (nunca por ruta), sin retener el buffer."""
    import onnxruntime as ort

    sesion = ort.InferenceSession(datos, sess_options=opciones, providers=list(proveedores))
    _soltar_bytes(sesion)
    return sesion



# PP-DocLayoutV3 (orden de lectura por red, 131 MB): en OpenVINO retiene ~950 MB de activaciones y en ORT ~250 MB
# de pico, y en ORT corre igual o mas rapido (0.34 vs 0.44 s a 800x800, 8 hilos): ver RESULTADOS-ram-oct21.md.
_SOLO_ORT = ("det_server", "medium_det", "doclayoutv3")


def _intentar_openvino(ruta: Path, perfil, sha_modelo: str, intra_op: int,
                       *, explicito: bool = True, dir_cache: Path | None = None):
    """Sesión OpenVINO f32 para ``ruta`` o ``None`` para caer a ORT.

    ``explicito``: se pidió ``openvino`` a mano, así que si no está o no compila se avisa
    (una vez). Con ``auto`` (``explicito=False``) la caída a ORT es silenciosa.
    """
    from . import openvino_motor

    def _caer(motivo: str):
        if explicito:
            _avisar_una_vez(f"ov:{motivo}", "motor openvino no disponible (%s): se usa "
                            "ONNX Runtime", motivo)
        else:
            _log.debug("motor auto: sin openvino (%s), se usa ONNX Runtime", motivo)
        return None

    if not openvino_motor.disponible():
        return _caer("paquete 'openvino' no instalado; pip install openvino (extra rapido)")
    if ruta.stem.endswith("_int8"):
        return None                    # QDQ INT8: solo tiene sentido en ORT
    extra = tuple(m.strip() for m in os.environ.get("LEGERE_OV_SOLO_ORT", "").split(",") if m.strip())
    if any(marca in ruta.stem for marca in _SOLO_ORT + extra):
        # Detectores grandes (y el layout V3, que en OpenVINO cuesta +950 MB sin ganar tiempo): medido, OpenVINO casi no los acelera (1.1x a 4 hilos) y con
        # formas dinámicas (tiling, una forma distinta por página) la primera pasada por cada
        # forma cuesta decenas de segundos de CPU.
        _log.debug("modelo %s: se queda en ONNX Runtime (detector grande)", ruta.name)
        return None
    try:
        sesion = openvino_motor.SesionOpenVINO(
            ruta, sha_modelo, intra_op, *(() if dir_cache is None else (dir_cache,)))
    except Exception as exc:
        (_log.warning if explicito else _log.debug)(
            "openvino no pudo compilar %s (%s): se usa ONNX Runtime", ruta.name, exc)
        return None
    _log.info("modelo %s: motor openvino f32 (%d hilos)", ruta.name, intra_op)
    return sesion


def _crear_sesion_gpu(ort, ruta: Path, datos: bytes | None, sha_modelo: str,
                      dispositivo: str, proveedores: list[str], perfil, intra_op: int):
    """Sesión en GPU con los bytes YA verificados, o ``None`` para caer al camino de CPU.

    Sin caché de grafo ni OpenVINO (son de CPU). Cualquier fallo —proveedor que no carga,
    controlador ausente, ORT que deja la CPU al frente— se avisa una vez y devuelve ``None``.
    """
    try:
        if datos is None:
            datos, sha_leido = leer_modelo_verificado(ruta)
            if sha_leido != sha_modelo:
                _log.warning("modelo %s cambió durante la carga: se usan los bytes verificados "
                             "recién leídos", ruta)
        arena = getattr(perfil, "arena", None)
        spinning = getattr(perfil, "spinning", None)
        opciones = _opciones(ort, intra_op, ARENA_DEFECTO if arena is None else bool(arena),
                             SPINNING_DEFECTO if spinning is None else bool(spinning))
        if dispositivo == "directml":
            opciones.enable_mem_pattern = False     # requisito documentado de DirectML
        sesion = abrir_sesion_bytes(datos, opciones, proveedores)
    except Exception as exc:
        avisar_respaldo(dispositivo, f"{type(exc).__name__}: {exc}"[:200])
        return None
    activos = list(sesion.get_providers())
    if not activos or activos[0] != proveedores[0]:
        avisar_respaldo(dispositivo, f"ORT dejó {activos} al frente")
        return None
    _log.info("modelo %s: dispositivo %s (%s)", ruta.name, dispositivo, activos[0])
    return sesion


def trabajadores_propio(perfil=None) -> int:
    """Hilos del motor Tesela: ``LEGERE_PROPIO_TRABAJADORES`` o ``min(8, workers x intra_op)`` del perfil."""
    crudo = os.environ.get("LEGERE_PROPIO_TRABAJADORES", "").strip()
    if crudo.isdigit() and int(crudo) > 0:
        return int(crudo)
    n = int(getattr(perfil, "workers", 1) or 1) * int(getattr(perfil, "intra_op", 1) or 1)
    return max(1, min(8, n))


def crear_sesion(ruta_onnx: str | Path, perfil=None, *, dir_cache: Path | None = None,
                 rol: str | None = None):
    """``InferenceSession`` CPU con las opciones de rendimiento y caché del grafo optimizado.

    ``perfil`` aporta ``intra_op``, ``arena`` y ``spinning`` (defaults sanos si
    es ``None`` o no trae el atributo: intra_op=4, arena=False, spinning=False)
    y, con ``int8`` activo, la sustitución por la variante cuantizada
    (``resolver_ruta_modelo``). ``dir_cache`` permite aislar el caché (tests);
    por defecto ``%LOCALAPPDATA%/legereocr/cache``.

    El caché es por máquina a propósito: con ``ORT_ENABLE_ALL`` el grafo
    serializado incluye transformaciones de layout específicas de la CPU
    (la variante INT8 cachea aparte: stem y hash de contenido distintos).
    """
    import onnxruntime as ort

    ruta = resolver_ruta_modelo(ruta_onnx, perfil)
    if not ruta.is_file():
        raise FileNotFoundError(f"Modelo ONNX inexistente: {ruta}")
    # Primera vez en el proceso: UNA lectura da digest y bytes. Con el digest ya
    # cacheado no se relee el ONNX salvo que haga falta (sin grafo en caché).
    datos: bytes | None = None
    if _digest_cacheado(ruta):
        sha_modelo = verificar_modelo(ruta)
    else:
        datos, sha_modelo = leer_modelo_verificado(ruta)

    intra_op = getattr(perfil, "intra_op", None) or INTRA_OP_DEFECTO
    dispositivo, proveedores = resolver_dispositivo(getattr(perfil, "dispositivo", "auto"))
    if dispositivo != "cpu":
        sesion_gpu = _crear_sesion_gpu(ort, ruta, datos, sha_modelo, dispositivo,
                                       proveedores, perfil, intra_op)
        if sesion_gpu is not None:
            return sesion_gpu
    motor = str(getattr(perfil, "motor", "ort") or "ort").lower()
    if motor in ("propio", "pagina"):   # el rec (propio) o la página entera (pagina) los atiende la extensión; el resto, como "auto"
        motor = "auto"
    if motor in ("openvino", "auto"):
        sesion_ov = _intentar_openvino(ruta, perfil, sha_modelo, intra_op,
                                       explicito=motor == "openvino", dir_cache=dir_cache)
        if sesion_ov is not None:
            return sesion_ov
    elif motor != "ort":
        _avisar_una_vez(f"motor:{motor}", "motor %r desconocido (auto/ort/openvino): se usa ort",
                        motor)
    arena = getattr(perfil, "arena", None)
    arena = ARENA_DEFECTO if arena is None else bool(arena)
    proveedores_cpu = ("CPUExecutionProvider",)
    if rol == "rec" and not arena:
        arena = bool(getattr(perfil, "arena_rec", ARENA_REC_DEFECTO))
    elif rol == "det" and arena_det_shrink():
        arena = True
    if arena and rol in ("det", "rec") and arena_det_shrink():
        # H2 medida: kSameAsRequested en los DOS arenas (det y rec), no solo en el del det
        proveedores_cpu = (("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}),)

    def _abrir(datos_, opciones_):
        if proveedores_cpu == ("CPUExecutionProvider",):
            return abrir_sesion_bytes(datos_, opciones_)
        return abrir_sesion_bytes(datos_, opciones_, proveedores_cpu)

    spinning = getattr(perfil, "spinning", None)
    spinning = SPINNING_DEFECTO if spinning is None else bool(spinning)

    transformar = (grafo_mod.activo() and grafo_mod.disponible()
                   and not ruta.stem.endswith("_int8"))
    version_ort = ort.__version__ + (grafo_mod.sufijo_cache() if transformar else "")

    entrada = componentes = clave = carpeta = None
    try:
        clave = clave_cache.obtener()
        if clave is not None:
            carpeta = Path(dir_cache) if dir_cache is not None else directorio_cache()
            clave_cache.crear_carpeta_cache(carpeta)
            componentes = componentes_cache(ort, sha_modelo, version_ort)
            entrada = ruta_entrada(carpeta, ruta.stem, componentes)
    except Exception as exc:  # noqa: BLE001  sin caché utilizable se optimiza en memoria
        _log.debug("caché de grafos no disponible para %s: %s", ruta.name, exc)
        entrada = None

    if entrada is not None and os.path.lexists(entrada):
        grafo = _leer_cache_verificado(entrada, componentes, clave)
        if grafo is None:
            _log.info("caché %s sin firma válida o de otra configuración: se regenera", entrada.name)
            _descartar_cache(entrada)
        else:
            datos = None  # el ONNX original no hace falta: un solo modelo en RAM a la vez
            try:
                return _abrir(grafo, _opciones(ort, intra_op, arena, spinning))
            except Exception:
                _descartar_cache(entrada)  # firmado pero ORT no lo acepta: regenerar
            finally:
                del grafo
        if os.path.lexists(entrada):
            entrada = None                 # no se pudo quitar: esta vez sin caché

    if datos is None:
        datos, sha_leido = leer_modelo_verificado(ruta)
        if sha_leido != sha_modelo:
            # Cambió en disco tras la primera verificación (y el nuevo también es
            # válido): se carga lo leído, sin caché, para no asociarlo a otra clave.
            _log.warning("modelo %s cambió durante la carga: se usa sin caché de grafo", ruta)
            sha_modelo, entrada = sha_leido, None

    datos_originales = datos
    if transformar:
        datos, _ = grafo_mod.transformar_bytes(datos)

    if entrada is not None:
        # ORT escribe el grafo optimizado durante la construcción. Se le da una carpeta
        # temporal PRIVADA y de nombre aleatorio (nada predecible en la carpeta de caché,
        # que podría estar abierta a otros); se publica firmado con mkstemp + os.replace.
        privada = sesion = None
        try:
            privada = Path(tempfile.mkdtemp(prefix="legere_ort_"))
            opciones = _opciones(ort, intra_op, arena, spinning)
            opciones.optimized_model_filepath = str(privada / "grafo.onnx")
            sesion = _abrir(datos, opciones)
        except Exception:
            pass  # el fallo pudo venir de la escritura del caché: reintentar sin él
        if sesion is not None:
            datos = datos_originales = None
            _publicar_cache(ort, sesion, privada / "grafo.onnx", entrada, carpeta, ruta.stem,
                            componentes, clave)
        if privada is not None:
            shutil.rmtree(privada, ignore_errors=True)
        if sesion is not None:
            return sesion

    try:
        return _abrir(datos, _opciones(ort, intra_op, arena, spinning))
    except Exception:
        if datos is datos_originales:
            raise
        _log.warning("modelo %s: el grafo transformado no cargó; se usa el original", ruta.name)
        return _abrir(datos_originales, _opciones(ort, intra_op, arena, spinning))


def _publicar_cache(ort, sesion, temporal: Path, entrada: Path, carpeta: Path, stem: str,
                    componentes: dict, clave: bytes) -> None:
    """Publica firmado el grafo recién optimizado (o lo descarta). Nunca falla.

    El grafo se lee UNA vez: esos bytes se comprueban (coherencia), se hashean y se firman. Lo que
    quede después en ``temporal`` no llega nunca a la caché.
    """
    try:
        grafo = temporal.read_bytes()
        if _cache_coherente(ort, grafo, sesion):
            clave_cache.escribir_firmado(entrada, grafo, componentes, magia=_MAGIA, clave=clave)
            limpiar_obsoletas(carpeta, stem, entrada)
    except (OSError, ValueError) as exc:
        _log.debug("no se pudo publicar el grafo de %s en caché: %s", stem, exc)
