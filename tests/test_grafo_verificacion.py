"""Verificación independiente de la cirugía del grafo (ConvTranspose del det y clave del caché)."""
from __future__ import annotations

import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from legereocr.motores import grafo, sesiones  # noqa: E402
from tests.test_grafo import _correr  # noqa: E402
from tests.test_grafo_multiling import _cabeza_det  # noqa: E402


def _un_ct(rng, **atributos):
    w = rng.normal(size=(4, 3, atributos.get("k", 2), atributos.get("k", 2))).astype(np.float32)
    atributos = {k: v for k, v in atributos.items() if k != "k"}
    nodo = helper.make_node("ConvTranspose", ["x", "w"], ["y"], **atributos)
    g = helper.make_graph([nodo], "t", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 5, 6])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
                          [numpy_helper.from_array(w, "w")])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)], ir_version=9)


@pytest.mark.parametrize("atributos", [
    dict(k=3, kernel_shape=[3, 3], strides=[2, 2]),
    dict(kernel_shape=[2, 2], strides=[1, 1]),
    dict(kernel_shape=[2, 2], strides=[2, 2], pads=[1, 0, 0, 0]),
    dict(kernel_shape=[2, 2], strides=[2, 2], output_padding=[1, 1]),
    dict(kernel_shape=[2, 2], strides=[2, 2], dilations=[2, 2]),
])
def test_convtranspose_que_no_es_2x2_sin_solape_no_se_toca(atributos):
    m = _un_ct(np.random.default_rng(90301), **atributos)
    stats = grafo.convtranspose_a_conv(m)
    assert stats == {"ct": 0, "cadena": 0}
    assert [n.op_type for n in m.graph.node] == ["ConvTranspose"]


def test_cadena_con_relu_compartida_no_se_funde_y_sigue_siendo_exacta():
    """Si la salida del Relu tiene otro consumidor la cadena no se forma; cada CT se reescribe suelto."""
    rng = np.random.default_rng(90302)
    m = _cabeza_det(rng)
    m.graph.node.append(helper.make_node("ReduceMean", ["r1"], ["extra"], keepdims=0))
    m.graph.output.append(helper.make_tensor_value_info("extra", TensorProto.FLOAT, None))
    x = rng.normal(size=(1, 16, 5, 7)).astype(np.float32)
    ref = _correr(m, x)
    stats = grafo.convtranspose_a_conv(m)
    assert stats["cadena"] == 0
    np.testing.assert_allclose(_correr(m, x), ref, rtol=1e-5, atol=1e-6)


def test_sufijo_del_cache_distingue_ct_y_cirugia(monkeypatch):
    monkeypatch.setattr(grafo, "disponible", lambda: True)
    claves = {}
    for tag, env in {"def": {}, "ct0": {grafo.VAR_CT: "0"}, "g0": {grafo.VAR_GRAFO: "0"},
                     "g0ct0": {grafo.VAR_GRAFO: "0", grafo.VAR_CT: "0"}}.items():
        monkeypatch.delenv(grafo.VAR_GRAFO, raising=False)
        monkeypatch.delenv(grafo.VAR_CT, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        claves[tag] = grafo.sufijo_cache()
    assert len({claves["def"], claves["ct0"], claves["g0"]}) == 3
    assert claves["g0"] == claves["g0ct0"] == ""
    assert claves["def"] == f"+grafo{grafo.VERSION_GRAFO}"


def test_sin_onnx_no_se_transforma_ni_cambia_la_clave(monkeypatch):
    monkeypatch.setattr(grafo, "disponible", lambda: False)
    assert grafo.sufijo_cache() == ""
    assert grafo.transformar_bytes(b"no es un onnx")[0] == b"no es un onnx"


def _cabecera(entrada):
    datos = entrada.read_bytes()
    m = len(sesiones._MAGIA)
    largo = int.from_bytes(datos[m:m + 4], "big")
    return json.loads(datos[m + 4:m + 4 + largo]), datos[m + 4 + largo + 32:]


@pytest.fixture
def clave_aislada(tmp_path, monkeypatch):
    from legereocr.motores import clave_cache
    monkeypatch.setattr(clave_cache, "ruta_clave", lambda: tmp_path / "privado" / "clave")
    clave_cache._olvidar()
    yield clave_cache
    clave_cache._olvidar()


def test_cache_de_version_anterior_del_grafo_se_regenera(tmp_path, monkeypatch, clave_aislada):
    """Una entrada FIRMADA por esta cuenta pero con '+grafo1' (aun bajo el nombre vigente) no se carga: se
    regenera con la marca actual."""
    from tests.test_grafo import _modelo_lcnet

    monkeypatch.setenv("LEGERE_MOTOR", "ort")
    monkeypatch.delenv(grafo.VAR_GRAFO, raising=False)
    monkeypatch.delenv(grafo.VAR_CT, raising=False)
    ruta = tmp_path / "sintetico_lcnet.onnx"
    ruta.write_bytes(_modelo_lcnet(np.random.default_rng(90303)).SerializeToString())
    caches = tmp_path / "cache"
    sesiones.crear_sesion(ruta, None, dir_cache=caches)
    (entrada,) = caches.glob("*.ortc")
    cab, blob = _cabecera(entrada)
    assert cab["componentes"]["ort"].endswith(f"+grafo{grafo.VERSION_GRAFO}")
    viejos = dict(cab["componentes"], ort=cab["componentes"]["ort"].replace(f"+grafo{grafo.VERSION_GRAFO}",
                                                                           "+grafo1"))
    clave_aislada.escribir_firmado(entrada, blob, viejos, magia=sesiones._MAGIA)
    sesiones.crear_sesion(ruta, None, dir_cache=caches)
    assert _cabecera(entrada)[0]["componentes"]["ort"].endswith(f"+grafo{grafo.VERSION_GRAFO}")


@pytest.mark.parametrize("dano", ["truncado", "vacio", "cabecera_rota"])
def test_cache_corrupto_o_a_medias_se_regenera(tmp_path, monkeypatch, dano, clave_aislada):
    from tests.test_grafo import _modelo_lcnet

    monkeypatch.setenv("LEGERE_MOTOR", "ort")
    monkeypatch.delenv(grafo.VAR_GRAFO, raising=False)
    ruta = tmp_path / "sintetico_lcnet.onnx"
    ruta.write_bytes(_modelo_lcnet(np.random.default_rng(90304)).SerializeToString())
    caches = tmp_path / "cache"
    x = np.random.default_rng(90305).normal(size=(1, 3, 17, 23)).astype(np.float32)
    ref = sesiones.crear_sesion(ruta, None, dir_cache=caches).run(None, {"x": x})[0]
    (entrada,) = caches.glob("*.ortc")
    datos = entrada.read_bytes()
    if dano == "truncado":
        entrada.write_bytes(datos[: len(datos) // 2])
    elif dano == "vacio":
        entrada.write_bytes(b"")
    else:
        entrada.write_bytes(datos.replace(b'"formato": 1', b'"formato": 2', 1))
    s = sesiones.crear_sesion(ruta, None, dir_cache=caches)
    np.testing.assert_allclose(s.run(None, {"x": x})[0], ref, rtol=1e-5, atol=1e-6)
    comp = sesiones.componentes_cache(ort, sesiones.verificar_modelo(ruta), ort.__version__ + grafo.sufijo_cache())
    assert sesiones._cache_valido(entrada, comp, clave_aislada.obtener())
