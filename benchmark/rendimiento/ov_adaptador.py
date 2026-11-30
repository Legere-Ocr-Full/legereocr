"""Prototipo: OpenVINO como backend de inferencia SIN tocar ``legereocr/`` (monkeypatch de ``crear_sesion``).

Expone una clase que imita lo mínimo de ``onnxruntime.InferenceSession`` que usa Legere
(``run``, ``get_inputs``, ``get_outputs``) y se instala sustituyendo ``crear_sesion`` en los módulos que
la importaron por nombre. Estrategias de forma:

- ``dinamico``: el grafo se compila UNA vez con dimensiones dinámicas (batch/ancho/alto).
- ``estatico``: se compila un modelo por forma de entrada vista (caché por forma): más rápido por
  llamada, más memoria y un costo de compilación la primera vez que aparece cada forma.

Uso: ``ov_adaptador.instalar(hilos=4, estrategia="dinamico", hint="LATENCY", modelos=("rec",))``.
Solo hace falta el venv con ``openvino`` (<venv-ov>) y el repo en ``sys.path``.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np

_core = None
_candado = threading.Lock()


def _core_ov():
    global _core
    if _core is None:
        import openvino as ov
        _core = ov.Core()
    return _core


class _Meta:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class SesionOV:
    def __init__(self, ruta: Path, hilos: int, estrategia: str, hint: str, streams: int | None,
                 precision: str = "f32"):
        import openvino as ov
        self._ov = ov
        self._ruta = ruta
        self._estrategia = estrategia
        self._modelo = _core_ov().read_model(str(ruta))
        self._config = {"PERFORMANCE_HINT": hint, "INFERENCE_NUM_THREADS": hilos}
        if precision:
            self._config["INFERENCE_PRECISION_HINT"] = precision   # sin esto OV usa bf16 en Zen 4/5
        if streams:
            self._config["NUM_STREAMS"] = streams
        self._local = threading.local()
        self._cache: dict[tuple, object] = {}
        self._entradas = [(i.get_any_name(), list(i.partial_shape.to_shape()) if i.partial_shape.is_static
                           else [d.get_length() if d.is_static else -1 for d in i.partial_shape])
                          for i in self._modelo.inputs]
        self._salidas = [(o.get_any_name(), [d.get_length() if d.is_static else -1 for d in o.partial_shape])
                         for o in self._modelo.outputs]
        if estrategia == "dinamico":
            self._compilado = self._compilar(self._modelo)
        else:
            self._compilado = None

    def _compilar(self, modelo):
        return _core_ov().compile_model(modelo, "CPU", self._config)

    def get_inputs(self):
        return [_Meta(n, s) for n, s in self._entradas]

    def get_outputs(self):
        return [_Meta(n, s) for n, s in self._salidas]

    def _para_forma(self, forma: tuple):
        c = self._cache.get(forma)
        if c is None:
            with _candado:
                c = self._cache.get(forma)
                if c is None:
                    m = self._ov.Core().read_model(str(self._ruta))
                    m.reshape({m.inputs[0].get_any_name(): list(forma)})
                    c = self._compilar(m)
                    self._cache[forma] = c
        return c

    def run(self, _salidas, alimentacion: dict):
        nombres = [n for n, _ in self._entradas]
        arrays = [np.ascontiguousarray(alimentacion[n]) for n in nombres]
        if self._estrategia == "dinamico":
            comp = self._compilado
        else:
            comp = self._para_forma(tuple(arrays[0].shape))
        # una petición de inferencia por hilo y por modelo compilado
        peticiones = getattr(self._local, "p", None)
        if peticiones is None:
            peticiones = self._local.p = {}
        pet = peticiones.get(id(comp))
        if pet is None:
            pet = peticiones[id(comp)] = comp.create_infer_request()
        resultado = pet.infer(dict(zip(nombres, arrays)))
        return [np.array(resultado[o]) for o in comp.outputs]


def instalar(hilos: int = 4, estrategia: str = "dinamico", hint: str = "LATENCY",
             modelos: tuple[str, ...] = ("rec",), streams: int | None = None, precision: str = "f32"):
    """Sustituye ``crear_sesion`` para los modelos cuyo nombre de archivo contenga alguna clave de ``modelos``."""
    import legereocr.motores.sesiones as ses
    original = ses.crear_sesion

    def crear(ruta, perfil=None, **k):
        nombre = Path(ruta).name.lower()
        if any(m in nombre for m in modelos):
            ses.verificar_modelo(Path(ruta))
            return SesionOV(Path(ruta), hilos, estrategia, hint, streams, precision)
        return original(ruta, perfil, **k)

    for nombre_mod in ("legereocr.motores.sesiones", "legereocr.motores.deteccion",
                       "legereocr.motores.reconocimiento", "legereocr.motores.orientacion",
                       "legereocr.motores", "legereocr.tablas.detector", "legereocr.tablas.estructura"):
        try:
            mod = __import__(nombre_mod, fromlist=["x"])
        except Exception:
            continue
        if hasattr(mod, "crear_sesion"):
            mod.crear_sesion = crear
    return crear


if __name__ == "__main__":
    print("módulo de prototipo; ver micro_ov.py", file=sys.stderr)
