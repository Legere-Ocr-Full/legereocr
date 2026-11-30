"""Opt-in LEGERE_ARENA_DET=shrink: arena en el det con encogimiento; por defecto todo igual."""
from types import SimpleNamespace

import numpy as np
import pytest

from legereocr.motores import deteccion, sesiones


def test_apagado_por_defecto(monkeypatch):
    monkeypatch.delenv("LEGERE_ARENA_DET", raising=False)
    assert sesiones.arena_det_shrink() is False
    assert sesiones.opciones_run_det(object()) is None


@pytest.mark.parametrize("valor,esperado", [("shrink", True), ("SHRINK", True), ("0", False),
                                            ("off", False), ("", False), ("raro", False)])
def test_valores(monkeypatch, valor, esperado):
    monkeypatch.setenv("LEGERE_ARENA_DET", valor)
    assert sesiones.arena_det_shrink() is esperado


def test_sesion_no_ort_no_lleva_run_options(monkeypatch):
    monkeypatch.setenv("LEGERE_ARENA_DET", "shrink")
    assert sesiones.opciones_run_det(SimpleNamespace(run=lambda *a: None)) is None


def test_run_options_con_shrink(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setenv("LEGERE_ARENA_DET", "shrink")
    sesion = ort.InferenceSession.__new__(ort.InferenceSession)
    assert isinstance(sesiones.opciones_run_det(sesion), ort.RunOptions)


class _Sesion:
    def __init__(self):
        self.llamadas = []

    def get_inputs(self):
        return [SimpleNamespace(name="x")]

    def run(self, salidas, entrada, *opciones):
        self.llamadas.append(opciones)
        return [np.zeros((1, 1, 32, 32), dtype=np.float32)]


@pytest.mark.parametrize("modo,con_opciones", [("shrink", True), ("", False)])
def test_detector_pasa_run_options_solo_con_shrink(monkeypatch, modo, con_opciones):
    ort = pytest.importorskip("onnxruntime")
    sesion = _Sesion()
    sentinela = ort.RunOptions()
    monkeypatch.setattr(deteccion, "crear_sesion", lambda ruta, perfil, rol=None: sesion)
    monkeypatch.setattr(deteccion, "opciones_run_det", lambda s: sentinela if modo else None)
    det = deteccion.Detector("det_x.onnx")
    det.detectar(np.full((64, 64, 3), 255, np.uint8))
    assert len(sesion.llamadas) == 1
    assert (sesion.llamadas[0] == (sentinela,)) is con_opciones
    assert (sesion.llamadas[0] == ()) is (not con_opciones)


def test_crear_sesion_det_pide_arena_y_same_as_requested(monkeypatch, tmp_path):
    """Con shrink, el det abre con arena ON y kSameAsRequested; sin la variable, igual que antes."""
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("LEGERE_ARENA_DET", "shrink")
    visto = {}

    def falso_abrir(datos, opciones=None, proveedores=("CPUExecutionProvider",)):
        visto["arena"] = opciones.enable_cpu_mem_arena
        visto["prov"] = proveedores
        return object()

    modelo = tmp_path / "det_x.onnx"
    modelo.write_bytes(b"no es un modelo")
    monkeypatch.setattr(sesiones, "resolver_ruta_modelo", lambda r, p: modelo)
    monkeypatch.setattr(sesiones, "_digest_cacheado", lambda r: False)
    monkeypatch.setattr(sesiones, "leer_modelo_verificado", lambda r: (b"x", "sha"))
    monkeypatch.setattr(sesiones, "abrir_sesion_bytes", falso_abrir)
    monkeypatch.setattr(sesiones.grafo_mod, "activo", lambda: False)
    sesiones.crear_sesion(modelo, SimpleNamespace(arena=False, intra_op=2, spinning=False, motor="ort"),
                          dir_cache=tmp_path / "c", rol="det")
    assert visto["arena"] is True
    assert visto["prov"][0][1] == {"arena_extend_strategy": "kSameAsRequested"}
    monkeypatch.delenv("LEGERE_ARENA_DET")
    sesiones.crear_sesion(modelo, SimpleNamespace(arena=False, intra_op=2, spinning=False, motor="ort"),
                          dir_cache=tmp_path / "c2", rol="det")
    assert visto["arena"] is False
    assert visto["prov"] == ("CPUExecutionProvider",)


def test_crear_sesion_rec_con_shrink_tambien_same_as_requested(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("LEGERE_ARENA_DET", "shrink")
    visto = {}

    def falso_abrir(datos, opciones=None, proveedores=("CPUExecutionProvider",)):
        visto["arena"], visto["prov"] = opciones.enable_cpu_mem_arena, proveedores
        return object()

    modelo = tmp_path / "rec_x.onnx"
    modelo.write_bytes(b"no es un modelo")
    monkeypatch.setattr(sesiones, "resolver_ruta_modelo", lambda r, p: modelo)
    monkeypatch.setattr(sesiones, "_digest_cacheado", lambda r: False)
    monkeypatch.setattr(sesiones, "leer_modelo_verificado", lambda r: (b"x", "sha"))
    monkeypatch.setattr(sesiones, "abrir_sesion_bytes", falso_abrir)
    monkeypatch.setattr(sesiones.grafo_mod, "activo", lambda: False)
    perfil = SimpleNamespace(arena=False, arena_rec=True, intra_op=2, spinning=False, motor="ort")
    sesiones.crear_sesion(modelo, perfil, dir_cache=tmp_path / "c", rol="rec")
    assert visto["arena"] is True and visto["prov"][0][1] == {"arena_extend_strategy": "kSameAsRequested"}
    # un modelo que no es det ni rec (orientacion) no cambia
    sesiones.crear_sesion(modelo, perfil, dir_cache=tmp_path / "c2", rol="otro")
    assert visto["arena"] is False and visto["prov"] == ("CPUExecutionProvider",)
