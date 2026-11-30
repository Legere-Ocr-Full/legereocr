"""Backend OpenVINO (f32) con la misma cara que ``onnxruntime.InferenceSession``.

Opcional (extra ``[rapido]``) y SIEMPRE con respaldo: ``motores.sesiones.crear_sesion`` lo usa con
``motor="auto"`` (el defecto: caída silenciosa a ONNX Runtime) o ``motor="openvino"`` (pedido a mano:
si OpenVINO falta, el modelo no compila o la precisión no queda en f32, cae a ONNX Runtime con un aviso).

Por qué existe (benchmark/rendimiento, oct-2026): en esta CPU el reconocedor corre ~4x más rápido y el
det_mobile ~3.3x que en ORT, con el MISMO texto (44/44 páginas idénticas). Reglas duras:

* **f32 forzado** (``INFERENCE_PRECISION_HINT=f32``). OpenVINO elige bf16 por defecto en Zen 4/5
  (diferencia de 0.04 en probabilidades, sin compuerta de calidad: el mismo patrón del INT8 refutado).
  Tras compilar se comprueba la propiedad efectiva; si no es f32 el modelo NO se usa con OpenVINO.
* **Caché de compilados en disco, FIRMADA** (``LEGERE_OV_CACHE=0`` la apaga): compilar cuesta ~0.35 s por
  modelo en cada arranque. El blob exportado lo deserializa el plugin de CPU (no endurecido contra entrada
  hostil): se trata como código nativo. Un solo archivo ``<modelo>_ov_<huella>.ovc`` = cabecera JSON
  (componentes de la clave + sha256 y largo del blob) + HMAC-SHA256 de la cabecera con la clave privada de
  la cuenta (``clave_cache``: DPAPI en Windows, 0600 en POSIX, FUERA de la carpeta de caché) + blob. Se lee
  con UN solo descriptor y se entrega a ``import_model`` el MISMO buffer cuyo sha256 se comprobó. Quien
  pueda escribir en la carpeta pero no use esta cuenta no puede fabricar una entrada válida. La clave de
  la caché incluye el sha256 del ONNX verificado, la versión de OpenVINO y de su plugin de CPU, la huella
  de la CPU (ISA que ve numpy, nombre, capacidades, núcleos) y toda la configuración de compilación.
  Cualquier discrepancia (o un ``import_model`` que falle) recompila desde el ONNX verificado.
* Una petición de inferencia por hilo y por modelo compilado (``InferRequest`` no es reentrante); los
  modelos compilados son compartibles entre hilos.

Superficie imitada: ``run``, ``get_inputs``, ``get_outputs``, ``get_modelmeta`` (metadatos ONNX leídos
con un lector mínimo de protobuf, sin cargar ORT) y ``cerrar``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

from . import clave_cache

_log = logging.getLogger("legereocr.motores.openvino")

VAR_STREAMS = "LEGERE_OV_STREAMS"     # medición: NUM_STREAMS explícito
VAR_LOTE_POT2 = "LEGERE_OV_LOTE_POT2"  # redondea el lote (dim 0) a potencia de 2 con relleno de ceros (menos formas)
VAR_POOL = "LEGERE_OV_POOL"           # K peticiones compartidas por modelo en vez de una por hilo
VAR_CACHE = "LEGERE_OV_CACHE"         # ``0`` apaga el caché de modelos compilados en disco
VAR_LIBERAR = "LEGERE_OV_LIBERAR"     # ``modo[:modelo,modelo]``: devuelve las activaciones con ``release_memory()``
VAR_PROPS = "LEGERE_OV_PROPS"         # propiedades extra de compilación: ``CLAVE=valor,CLAVE=valor``


def propiedades_extra(texto: str) -> dict:
    """Interpreta ``LEGERE_OV_PROPS``: pares ``CLAVE=valor`` separados por coma (enteros como int).

    ``INFERENCE_PRECISION_HINT`` no se puede pisar: f32 es innegociable.
    """
    salida: dict = {}
    for par in (texto or "").split(","):
        clave, sep, valor = par.partition("=")
        clave, valor = clave.strip(), valor.strip()
        if not sep or not clave or clave == "INFERENCE_PRECISION_HINT":
            continue
        salida[clave] = int(valor) if valor.lstrip("-").isdigit() else valor
    return salida

def politica_liberar(texto: str, nombre: str) -> str:
    """Interpreta ``LEGERE_OV_LIBERAR``: ``modo`` o ``modo:parte,parte`` (partes del nombre del modelo).

    Modos: ``run`` (al terminar cada inferencia) o ``forma`` (al cambiar la forma de entrada). Devuelve el
    modo que aplica a ``nombre`` o ``""``.
    """
    modo, _, filtro = (texto or "").strip().partition(":")
    if modo not in ("run", "forma"):
        return ""
    partes = [p.strip() for p in filtro.split(",") if p.strip()]
    return modo if not partes or any(p in nombre for p in partes) else ""


# Reentrante: el cierre de una sesión puede llegar por ``__del__`` desde un gc
# que salte con el candado ya tomado por este mismo hilo.
_candado_core = threading.RLock()
_core = None
_vivas = 0                            # sesiones OpenVINO sin cerrar en este proceso


def disponible() -> bool:
    """``openvino`` instalado (sin importarlo: sondear no debe cargar 100 MB de DLL)."""
    try:
        return importlib.util.find_spec("openvino") is not None
    except (ImportError, ValueError):
        return False


def _obtener_core():
    global _core
    with _candado_core:
        if _core is None:
            import openvino as ov
            _core = ov.Core()
        return _core


def _soltar_core() -> None:
    """Con la última sesión cerrada, suelta el ``Core`` (y con él los plugins cargados).

    Sin ``gc.collect()``: este camino corre desde ``__del__`` con candados de los
    motores tomados, y una recolección completa ahí ejecuta finalizadores
    arbitrarios bajo esos candados (y cuesta una recolección por sesión).
    """
    global _core
    with _candado_core:
        if _vivas <= 0:
            _core = None


# --- caché de modelos compilados (blob = código nativo: firma e integridad ANTES de cargarlo) ---------
_MAGIA = b"LEGERE-OVC\x01"
_EXTENSION = ".ovc"
_OBSOLETA_S = 7 * 86400          # otras entradas del mismo modelo más viejas que esto se borran al publicar


def cache_activa() -> bool:
    return os.environ.get(VAR_CACHE, "").strip() != "0"


def _isa_numpy() -> list:
    return clave_cache.huella_cpu_basica()["isa"]


def huella_cpu(core) -> dict:
    """Lo que hace distinto un compilado entre CPU: ISA real (CPUID de numpy, sin subprocesos), nombre y
    capacidades según OpenVINO, arquitectura y núcleos."""
    huella = clave_cache.huella_cpu_basica()
    for prop in ("FULL_DEVICE_NAME", "OPTIMIZATION_CAPABILITIES", "DEVICE_ARCHITECTURE"):
        try:
            valor = core.get_property("CPU", prop)
            huella[prop] = sorted(map(str, valor)) if isinstance(valor, (list, tuple)) else str(valor).strip()
        except Exception:                                   # noqa: BLE001  propiedad ausente en esa versión
            huella[prop] = None
    return huella


def componentes_cache(sha_modelo: str, version_ov: str, plugin_cpu: str, cpu: dict, config: dict) -> dict:
    """Todo lo que, si cambia, invalida un compilado. Normalizado a tipos JSON (se compara tal cual)."""
    return clave_cache.normalizar({
        "formato": 1, "modelo_sha256": sha_modelo, "openvino": version_ov, "plugin_cpu": plugin_cpu,
        "cpu": cpu, "config": sorted([str(k), str(v)] for k, v in config.items())})


def nombre_entrada(stem: str, componentes: dict) -> str:
    return clave_cache.nombre_entrada(f"{stem}_ov_", componentes, _EXTENSION)


def leer_entrada(ruta: Path, componentes: dict, clave: bytes) -> bytes | None:
    """Bytes del blob si la firma es de esta cuenta y todo casa (``clave_cache.leer_firmado``); si no, ``None``."""
    return clave_cache.leer_firmado(ruta, componentes, magia=_MAGIA, clave=clave)


def escribir_entrada(ruta: Path, datos: bytes, componentes: dict, clave: bytes) -> None:
    """Publica atómicamente (``clave_cache.escribir_firmado``) y borra entradas viejas del mismo modelo."""
    clave_cache.escribir_firmado(ruta, datos, componentes, magia=_MAGIA, clave=clave)
    stem = ruta.name.split("_ov_")[0]
    limite = time.time() - _OBSOLETA_S
    for vieja in ruta.parent.glob(f"{stem}_ov_*{_EXTENSION}"):
        try:
            if vieja.name != ruta.name and vieja.stat().st_mtime < limite:
                vieja.unlink()
        except OSError:
            pass


def _crear_carpeta_cache(carpeta: Path) -> None:
    clave_cache.crear_carpeta_cache(carpeta)


class _Meta:
    """Entrada/salida con ``name`` y ``shape`` (dimensión dinámica = ``str``, como en ORT)."""

    def __init__(self, name: str, shape: list):
        self.name = name
        self.shape = shape


class _MetaModelo:
    def __init__(self, custom_metadata_map: dict[str, str]):
        self.custom_metadata_map = custom_metadata_map


def _campo_varint(datos: memoryview, pos: int) -> tuple[int, int]:
    resultado = 0
    desplazamiento = 0
    while True:
        byte = datos[pos]
        pos += 1
        resultado |= (byte & 0x7F) << desplazamiento
        if not byte & 0x80:
            return resultado, pos
        desplazamiento += 7


def metadatos_onnx(contenido: bytes) -> dict[str, str]:
    """``metadata_props`` (campo 14 de ``ModelProto``) sin dependencias ni cargar el grafo.

    Recorre solo el primer nivel saltando los campos de longitud variable por su largo (el grafo
    pesa decenas de MB pero no se parsea). Devuelve ``{}`` ante cualquier irregularidad.
    """
    datos = memoryview(contenido)
    n = len(datos)
    pos = 0
    resultado: dict[str, str] = {}
    try:
        while pos < n:
            etiqueta, pos = _campo_varint(datos, pos)
            campo, tipo = etiqueta >> 3, etiqueta & 7
            if tipo == 0:
                _, pos = _campo_varint(datos, pos)
            elif tipo == 1:
                pos += 8
            elif tipo == 5:
                pos += 4
            elif tipo == 2:
                largo, pos = _campo_varint(datos, pos)
                if campo == 14:
                    sub = datos[pos:pos + largo]
                    clave = valor = ""
                    q = 0
                    while q < len(sub):
                        et, q = _campo_varint(sub, q)
                        if et & 7 != 2:
                            raise ValueError("entrada de metadatos inesperada")
                        ln, q = _campo_varint(sub, q)
                        texto = bytes(sub[q:q + ln]).decode("utf-8", errors="replace")
                        q += ln
                        if et >> 3 == 1:
                            clave = texto
                        elif et >> 3 == 2:
                            valor = texto
                    resultado[clave] = valor
                pos += largo
            else:
                raise ValueError(f"tipo de campo protobuf {tipo} no soportado")
    except (IndexError, ValueError):
        return {}
    return resultado


def _dimensiones(parcial) -> list:
    return [d.get_length() if d.is_static else "dinamica" for d in parcial]


class SesionOpenVINO:
    """Modelo ONNX compilado en OpenVINO CPU, intercambiable por una ``InferenceSession``."""

    def __init__(self, ruta: Path, sha256_esperado: str, hilos: int, dir_cache: Path | None = None):
        global _vivas
        import openvino as ov

        self._ov = ov
        self._ruta = Path(ruta)
        contenido = self._ruta.read_bytes()
        # Los bytes que se compilan son los verificados: se re-comprueba el digest del buffer leído.
        if hashlib.sha256(contenido).hexdigest() != sha256_esperado:
            raise RuntimeError(f"{self._ruta.name} cambió en disco tras verificar su SHA-256")
        self._meta = metadatos_onnx(contenido)
        self._config = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": int(hilos),
            "INFERENCE_PRECISION_HINT": "f32",
        }
        streams = os.environ.get(VAR_STREAMS, "").strip()
        if streams.isdigit() and int(streams) > 0:
            self._config["NUM_STREAMS"] = int(streams)
        self._config.update(propiedades_extra(os.environ.get(VAR_PROPS, "")))
        self._modelo = None
        self._local = threading.local()
        self._lote_pot2 = os.environ.get(VAR_LOTE_POT2, "").strip() == "1"
        pool = os.environ.get(VAR_POOL, "").strip()
        self._pool_k = int(pool) if pool.isdigit() else 0
        self._pool = None
        self._liberar = politica_liberar(os.environ.get(VAR_LIBERAR, ""), self._ruta.stem)
        self._activas = 0
        self._ultima_forma = None
        self._candado_run = threading.Lock()
        self._compilado = self._compilar_con_cache(contenido, sha256_esperado, dir_cache)
        self._exigir_f32(self._compilado)
        self._entradas = [(i.get_any_name(), _dimensiones(i.partial_shape)) for i in self._compilado.inputs]
        self._salidas = [(o.get_any_name(), _dimensiones(o.partial_shape)) for o in self._compilado.outputs]
        with _candado_core:
            _vivas += 1
        self._cerrada = False

    def _compilar(self, modelo):
        return _obtener_core().compile_model(modelo, "CPU", self._config)

    def _compilar_con_cache(self, contenido: bytes, sha_modelo: str, dir_cache: Path | None):
        """Compilado desde una entrada firmada y verificada o, si no hay/no sirve, compilando y publicándola."""
        ruta = componentes = clave = None
        if cache_activa():
            try:
                clave = clave_cache.obtener()
                if clave is not None:
                    if dir_cache is None:
                        from .sesiones import directorio_cache
                        dir_cache = directorio_cache()
                    _crear_carpeta_cache(Path(dir_cache))
                    core = _obtener_core()
                    componentes = componentes_cache(
                        sha_modelo, str(self._ov.__version__),
                        str(core.get_versions("CPU")["CPU"].build_number), huella_cpu(core), self._config)
                    ruta = Path(dir_cache) / nombre_entrada(self._ruta.stem, componentes)
            except Exception as exc:                        # noqa: BLE001  la caché nunca impide compilar
                _log.debug("caché de OpenVINO no disponible para %s: %s", self._ruta.name, exc)
                ruta = None
        if ruta is not None:
            datos = leer_entrada(ruta, componentes, clave)
            if datos is not None:
                try:
                    return _obtener_core().import_model(datos, "CPU", self._config)
                except Exception as exc:                    # noqa: BLE001
                    _log.info("entrada %s no cargó (%s): se recompila", ruta.name, exc)
            elif ruta.exists():
                _log.info("entrada %s sin firma válida o de otra configuración: se recompila", ruta.name)
        self._modelo = _obtener_core().read_model(model=contenido)
        compilado = self._compilar(self._modelo)
        if ruta is not None:
            try:
                exportado = compilado.export_model()
                datos = exportado.getvalue() if hasattr(exportado, "getvalue") else bytes(exportado)
                escribir_entrada(ruta, datos, componentes, clave)
            except Exception as exc:          # exportar es una optimización, nunca un requisito
                _log.debug("no se pudo guardar el compilado de %s: %s", self._ruta.name, exc)
        return compilado

    def _exigir_f32(self, compilado) -> None:
        efectiva = str(compilado.get_property("INFERENCE_PRECISION_HINT")).lower()
        if "f32" not in efectiva and "float32" not in efectiva:
            raise RuntimeError(f"OpenVINO no respetó f32 (precisión efectiva {efectiva!r}); "
                               "bf16 está prohibido sin compuerta de calidad")

    def get_inputs(self):
        return [_Meta(n, s) for n, s in self._entradas]

    def get_outputs(self):
        return [_Meta(n, s) for n, s in self._salidas]

    def get_modelmeta(self):
        return _MetaModelo(dict(self._meta))

    def run(self, _salidas, alimentacion: dict):
        if self._cerrada:
            raise RuntimeError("Sesión OpenVINO cerrada")
        nombres = [n for n, _ in self._entradas]
        arrays = [np.ascontiguousarray(alimentacion[n]) for n in nombres]
        n_real = None
        if self._lote_pot2 and arrays and arrays[0].ndim >= 1 and arrays[0].shape[0] > 1:
            n_real = arrays[0].shape[0]
            destino = 1 << (n_real - 1).bit_length()
            if destino != n_real:
                arrays = [np.concatenate([a, np.zeros((destino - n_real,) + a.shape[1:], a.dtype)])
                          if a.shape[0] == n_real else a for a in arrays]
            else:
                n_real = None
        comp = self._compilado
        if self._liberar:
            salidas = self._run_liberando(comp, nombres, arrays)
        elif self._pool_k:
            salidas = self._inferir_con_pool(comp, dict(zip(nombres, arrays)))
        else:
            peticiones = getattr(self._local, "p", None)
            if peticiones is None:
                peticiones = self._local.p = {}
            pet = peticiones.get(id(comp))
            if pet is None:
                pet = peticiones[id(comp)] = comp.create_infer_request()
            resultado = pet.infer(dict(zip(nombres, arrays)))
            salidas = [np.array(resultado[o]) for o in comp.outputs]
        if n_real is not None:
            salidas = [o[:n_real] if o.ndim >= 1 and o.shape[0] == arrays[0].shape[0] else o for o in salidas]
        return salidas

    def _run_liberando(self, comp, nombres, arrays):
        """Inferencia que devuelve las activaciones al SO cuando ya nadie infiere con este modelo.

        ``release_memory()`` solo es seguro sin inferencias en curso: se cuenta las activas y se libera
        (bajo el candado, sin que entre otra) cuando la cuenta llega a 0 (modo ``run``) o cuando la
        forma de entrada cambió respecto de la última (modo ``forma``).
        """
        forma = tuple(a.shape for a in arrays)
        with self._candado_run:
            self._activas += 1
            if self._liberar == "forma" and self._ultima_forma is not None and forma != self._ultima_forma                     and self._activas == 1:
                comp.release_memory()
            self._ultima_forma = forma
        try:
            peticiones = getattr(self._local, "p", None)
            if peticiones is None:
                peticiones = self._local.p = {}
            pet = peticiones.get(id(comp))
            if pet is None:
                pet = peticiones[id(comp)] = comp.create_infer_request()
            resultado = pet.infer(dict(zip(nombres, arrays)))
            return [np.array(resultado[o]) for o in comp.outputs]
        finally:
            with self._candado_run:
                self._activas -= 1
                if self._liberar == "run" and self._activas == 0:
                    comp.release_memory()

    def _inferir_con_pool(self, comp, entrada: dict):
        """Reparte K peticiones entre los hilos (cola): cada una la usa un solo hilo a la vez."""
        import queue
        with _candado_core:
            if self._pool is None:
                self._pool = queue.Queue()
                for _ in range(self._pool_k):
                    self._pool.put(comp.create_infer_request())
        pet = self._pool.get()
        try:
            resultado = pet.infer(entrada)
            return [np.array(resultado[o]) for o in comp.outputs]
        finally:
            self._pool.put(pet)

    def cerrar(self) -> None:
        """Libera los modelos compilados; con la última sesión viva suelta también el ``Core``."""
        global _vivas
        if getattr(self, "_cerrada", True):
            return
        # Comprobar y marcar DENTRO del candado: dos cierres concurrentes
        # descontaban dos veces ``_vivas`` y soltaban el Core con sesiones vivas.
        with _candado_core:
            if self._cerrada:
                return
            self._cerrada = True
            _vivas -= 1
        self._compilado = None
        self._pool = None
        self._local = threading.local()
        self._modelo = None
        _soltar_core()

    def __del__(self):
        try:
            self.cerrar()
        except Exception:      # pragma: no cover - destrucción durante el apagado del intérprete
            pass
