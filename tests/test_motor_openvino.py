"""Backend OpenVINO: respaldo a ORT, paridad numérica f32, metadatos y cierre.

Los tests con ``openvino`` se saltan si el extra ``[rapido]`` no está instalado.
"""

import logging
from pathlib import Path

import numpy as np
import pytest

from legereocr.motores import openvino_motor, sesiones
from legereocr.motores.sesiones import crear_sesion
from legereocr.perfiles import resolver_perfil

from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
ORI = MODELOS / "ch_PP-LCNet_x0_25_textline_ori.onnx"
REC = MODELOS / "latin_PP-OCRv5_rec_mobile.onnx"
requiere_ori = pytest.mark.skipif(not ORI.exists(), reason="modelos/ no descargados")
HW = {"hilos_logicos": 24, "nucleos_fisicos": 12, "ram_total_mb": 65536,
      "ram_disponible_mb": 58000, "avx2": True, "avx512": True, "vnni": False,
      "nombre_cpu": "simulado", "metodo_nucleos": "simulado"}


class _Perfil:
    intra_op = 2
    arena = False
    spinning = False
    int8 = False

    def __init__(self, motor):
        self.motor = motor


def test_legere_motor_por_entorno(monkeypatch, caplog):
    assert resolver_perfil("equilibrado", HW).motor == "auto"
    monkeypatch.setenv("LEGERE_MOTOR", "openvino")
    assert resolver_perfil("equilibrado", HW).motor == "openvino"
    monkeypatch.setenv("LEGERE_MOTOR", "tensorrt")
    with caplog.at_level(logging.WARNING, logger="legereocr.perfiles"):
        assert resolver_perfil("equilibrado", HW).motor == "auto"
    assert any("LEGERE_MOTOR" in r.message and "ignorada" in r.message for r in caplog.records)


def test_metadatos_onnx_basura_devuelve_vacio():
    assert openvino_motor.metadatos_onnx(b"\xff\xff\xff") == {}
    assert openvino_motor.metadatos_onnx(b"") == {}


@pytest.mark.skipif(not REC.exists(), reason="modelos/ no descargados")
def test_metadatos_onnx_igual_a_los_de_ort():
    ort = pytest.importorskip("onnxruntime")
    esperado = ort.InferenceSession(str(REC), providers=["CPUExecutionProvider"]
                                    ).get_modelmeta().custom_metadata_map
    assert esperado and openvino_motor.metadatos_onnx(REC.read_bytes()) == esperado


@pytest.mark.slow
@requiere_ori
def test_sin_openvino_cae_a_ort_con_aviso_una_vez(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(openvino_motor, "disponible", lambda: False)
    sesiones._avisados.discard("ov:paquete 'openvino' no instalado; pip install openvino (extra rapido)")
    with caplog.at_level(logging.WARNING, logger="legereocr.motores.sesiones"):
        s1 = crear_sesion(ORI, _Perfil("openvino"), dir_cache=tmp_path)
        crear_sesion(ORI, _Perfil("openvino"), dir_cache=tmp_path)
    assert type(s1).__name__ == "InferenceSession"
    avisos = [r for r in caplog.records if "openvino" in r.getMessage()]
    assert len(avisos) == 1


@pytest.mark.slow
@requiere_ori
def test_openvino_igual_que_ort_en_f32_y_se_cierra(tmp_path):
    pytest.importorskip("openvino")
    entrada = np.random.default_rng(1).random((3, 3, 80, 160), dtype=np.float32)
    ort = crear_sesion(ORI, _Perfil("ort"), dir_cache=tmp_path)
    ov = crear_sesion(ORI, _Perfil("openvino"), dir_cache=tmp_path)
    assert isinstance(ov, openvino_motor.SesionOpenVINO)
    nombre = ov.get_inputs()[0].name
    a = ort.run(None, {nombre: entrada})[0]
    b = ov.run(None, {nombre: entrada})[0]
    assert np.abs(a - b).max() < 1e-4            # f32: bf16 daría ~4e-2
    assert ov._config["INFERENCE_PRECISION_HINT"] == "f32"
    ov.cerrar()
    ov.cerrar()                                  # idempotente
    with pytest.raises(RuntimeError, match="cerrada"):
        ov.run(None, {nombre: entrada})
    assert openvino_motor._vivas == 0


@pytest.mark.slow
@requiere_ori
def test_openvino_modelo_cambiado_tras_verificar_no_se_compila(tmp_path):
    pytest.importorskip("openvino")
    with pytest.raises(RuntimeError, match="cambió en disco"):
        openvino_motor.SesionOpenVINO(ORI, "0" * 64, 2)


# ----------------------------- motor "auto" -----------------------------

def test_auto_sin_openvino_cae_a_ort_sin_avisos(monkeypatch, caplog):
    monkeypatch.setattr(openvino_motor, "disponible", lambda: False)
    with caplog.at_level(logging.INFO, logger="legereocr.motores.sesiones"):
        assert sesiones._intentar_openvino(Path("rec.onnx"), _Perfil("auto"), "x", 2,
                                           explicito=False) is None
    assert not caplog.records


def test_openvino_explicito_sin_paquete_avisa(monkeypatch, caplog):
    monkeypatch.setattr(openvino_motor, "disponible", lambda: False)
    sesiones._avisados.discard("ov:paquete 'openvino' no instalado; pip install openvino (extra rapido)")
    with caplog.at_level(logging.WARNING, logger="legereocr.motores.sesiones"):
        assert sesiones._intentar_openvino(Path("rec.onnx"), _Perfil("openvino"), "x", 2) is None
    assert len(caplog.records) == 1


def test_auto_con_openvino_usa_la_sesion_ov(monkeypatch):
    monkeypatch.setattr(openvino_motor, "disponible", lambda: True)
    monkeypatch.setattr(openvino_motor, "SesionOpenVINO", lambda ruta, sha, hilos: ("ov", hilos))
    assert sesiones._intentar_openvino(Path("rec.onnx"), _Perfil("auto"), "x", 3,
                                       explicito=False) == ("ov", 3)
    # detectores grandes y INT8 se quedan en ORT también con auto
    assert sesiones._intentar_openvino(Path("det_server.onnx"), _Perfil("auto"), "x", 3,
                                       explicito=False) is None
    assert sesiones._intentar_openvino(Path("rec_int8.onnx"), _Perfil("auto"), "x", 3,
                                       explicito=False) is None


def test_auto_compilacion_fallida_cae_a_ort_en_silencio(monkeypatch, caplog):
    def _falla(ruta, sha, hilos):
        raise RuntimeError("no compila")
    monkeypatch.setattr(openvino_motor, "disponible", lambda: True)
    monkeypatch.setattr(openvino_motor, "SesionOpenVINO", _falla)
    with caplog.at_level(logging.INFO, logger="legereocr.motores.sesiones"):
        assert sesiones._intentar_openvino(Path("rec.onnx"), _Perfil("auto"), "x", 3,
                                           explicito=False) is None
    assert not caplog.records


def test_motor_auto_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_MOTOR", "auto")
    assert resolver_perfil("equilibrado", HW).motor == "auto"
    monkeypatch.setenv("LEGERE_MOTOR", "ort")
    assert resolver_perfil("equilibrado", HW).motor == "ort"


def test_propiedades_extra_interpreta_pares_y_no_pisa_la_precision():
    props = openvino_motor.propiedades_extra(
        "CPU_RUNTIME_CACHE_CAPACITY=8, NUM_STREAMS=1,INFERENCE_PRECISION_HINT=bf16,ENABLE_CPU_PINNING=NO,basura,=3")
    assert props == {"CPU_RUNTIME_CACHE_CAPACITY": 8, "NUM_STREAMS": 1, "ENABLE_CPU_PINNING": "NO"}
    assert openvino_motor.propiedades_extra("") == {}


def test_solo_ort_por_entorno_deja_el_modelo_en_ort(monkeypatch, tmp_path):
    monkeypatch.setattr(openvino_motor, "disponible", lambda: True)
    monkeypatch.setenv("LEGERE_OV_SOLO_ORT", "doclayout, otro")
    perfil = resolver_perfil("equilibrado")
    assert sesiones._intentar_openvino(tmp_path / "pp_doclayoutv3.onnx", perfil, "0" * 64, 2,
                                       explicito=False) is None


def test_layout_v3_se_queda_en_ort_por_defecto(monkeypatch, tmp_path):
    monkeypatch.setattr(openvino_motor, "disponible", lambda: True)
    monkeypatch.delenv("LEGERE_OV_SOLO_ORT", raising=False)
    perfil = resolver_perfil("equilibrado")
    assert sesiones._intentar_openvino(tmp_path / "pp_doclayoutv3.onnx", perfil, "0" * 64, 2,
                                       explicito=False) is None


def test_politica_liberar_modo_y_filtro():
    f = openvino_motor.politica_liberar
    assert f("", "PP-OCRv6_tiny_det") == ""
    assert f("nada", "x") == ""
    assert f("run", "PP-OCRv6_tiny_det") == "run"
    assert f("forma:det,rec", "PP-OCRv6_tiny_rec") == "forma"
    assert f("run:det", "PP-OCRv6_tiny_rec") == ""


@requiere_ori
def test_liberar_memoria_no_cambia_la_salida(monkeypatch):
    pytest.importorskip("openvino")
    from legereocr.motores.sesiones import verificar_modelo  # noqa: F401
    import hashlib
    sha = hashlib.sha256(ORI.read_bytes()).hexdigest()
    entrada = np.random.default_rng(0).random((2, 3, 80, 160), dtype=np.float32)
    base = openvino_motor.SesionOpenVINO(ORI, sha, 2)
    nombre = base.get_inputs()[0].name
    esperado = base.run(None, {nombre: entrada})
    for modo in ("run", "forma"):
        monkeypatch.setenv(openvino_motor.VAR_LIBERAR, modo)
        s = openvino_motor.SesionOpenVINO(ORI, sha, 2)
        for _ in range(2):
            for forma in (entrada, entrada[:1]):
                np.testing.assert_array_equal(s.run(None, {nombre: forma})[0], base.run(None, {nombre: forma})[0])
        s.cerrar()
    base.cerrar()
    assert esperado[0].shape[0] == 2


@requiere_ori
def test_cerrar_suelta_compilado_peticiones_y_core():
    """Tras ``cerrar()`` nada nuestro retiene el modelo compilado, ni sus peticiones por hilo, ni el Core."""
    pytest.importorskip("openvino")
    import gc
    import hashlib
    import threading
    import weakref

    sha = hashlib.sha256(ORI.read_bytes()).hexdigest()
    entrada = np.random.default_rng(0).random((1, 3, 80, 160), dtype=np.float32)
    s = openvino_motor.SesionOpenVINO(ORI, sha, 2)
    nombre = s.get_inputs()[0].name
    hilos = [threading.Thread(target=lambda: s.run(None, {nombre: entrada})) for _ in range(3)]
    for h in hilos:
        h.start()
    s.run(None, {nombre: entrada})
    refs = [weakref.ref(s), weakref.ref(s._compilado)]
    s.cerrar()
    for h in hilos:
        h.join()
    del s, hilos
    gc.collect()
    assert [r() for r in refs] == [None, None]
    assert openvino_motor._core is None
