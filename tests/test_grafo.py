"""Cirugía del grafo (motores/grafo.py): equivalencia numérica con modelos sintéticos."""
from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from legereocr.motores import grafo  # noqa: E402


def _cte(nombre, arr):
    return numpy_helper.from_array(np.asarray(arr, dtype=np.float32), nombre)


def _modelo_lcnet(rng, c=8, k_dw=3) -> onnx.ModelProto:
    """Conv -> Add(sesgo) -> [Mul a, Add b] -> HardSwish -> [Mul a2, Add b2] -> Conv(dw, relleno)
    -> mismo patrón -> Conv 1x1 (sin relleno) -> ReduceMean espacial."""
    ini = [
        _cte("w1", rng.normal(size=(c, 3, 3, 3)) * 0.3), _cte("sb1", rng.normal(size=(1, c, 1, 1))),
        _cte("a1", [0.7]), _cte("b1", [0.2]), _cte("a2", [0.4]), _cte("b2", [-0.3]),
        _cte("wdw", rng.normal(size=(c, 1, k_dw, k_dw)) * 0.3), _cte("sb2", rng.normal(size=(1, c, 1, 1))),
        _cte("a3", [1.3]), _cte("b3", [0.1]), _cte("a4", [0.2]), _cte("b4", [0.5]),
        _cte("wpw", rng.normal(size=(2 * c, c, 1, 1)) * 0.3),
    ]
    n = [
        helper.make_node("Conv", ["x", "w1"], ["c1"], pads=[1, 1, 1, 1], kernel_shape=[3, 3]),
        helper.make_node("Add", ["c1", "sb1"], ["s1"]),
        helper.make_node("Identity", ["s1"], ["s1i"]),
        helper.make_node("Mul", ["a1", "s1i"], ["m1"]),
        helper.make_node("Add", ["m1", "b1"], ["p1"]),
        helper.make_node("HardSwish", ["p1"], ["h1"]),
        helper.make_node("Mul", ["a2", "h1"], ["m2"]),
        helper.make_node("Add", ["m2", "b2"], ["p2"]),
        helper.make_node("Conv", ["p2", "wdw"], ["c2"], pads=[k_dw // 2] * 4, kernel_shape=[k_dw, k_dw],
                         group=c),
        helper.make_node("Add", ["c2", "sb2"], ["s2"]),
        helper.make_node("Mul", ["a3", "s2"], ["m3"]),
        helper.make_node("Add", ["m3", "b3"], ["p3"]),
        helper.make_node("HardSwish", ["p3"], ["h2"]),
        helper.make_node("Mul", ["a4", "h2"], ["m4"]),
        helper.make_node("Add", ["m4", "b4"], ["p4"]),
        helper.make_node("Conv", ["p4", "wpw"], ["c3"], kernel_shape=[1, 1]),
        helper.make_node("ReduceMean", ["c3"], ["y"], axes=[2, 3], keepdims=1),
    ]
    g = helper.make_graph(
        n, "t", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 17, 23])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2 * c, 1, 1])], ini)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)], ir_version=9)


def _correr(modelo, x, nivel=ort.GraphOptimizationLevel.ORT_DISABLE_ALL):
    o = ort.SessionOptions()
    o.graph_optimization_level = nivel
    s = ort.InferenceSession(modelo.SerializeToString(), o, providers=["CPUExecutionProvider"])
    return s.run(None, {"x": x})[0]


@pytest.mark.parametrize("k_dw", [3, 5])
def test_plegado_exacto_con_relleno_y_sin_el(k_dw):
    rng = np.random.default_rng(0)
    m = _modelo_lcnet(rng, k_dw=k_dw)
    x = rng.normal(size=(1, 3, 17, 23)).astype(np.float32)
    ref = _correr(m, x)
    stats = grafo.plegar_afines(m)
    stats["gap"] = grafo.reducemean_a_gap(m)
    onnx.checker.check_model(m)
    tipos = [n.op_type for n in m.graph.node]
    assert stats["pre"] == 6 and stats["post_exacto"] == 1 and stats["post_add"] == 1
    assert stats["gap"] == 1 and "ReduceMean" not in tipos and "Identity" not in tipos
    assert "Mul" not in tipos          # todos los afines se plegaron
    np.testing.assert_allclose(_correr(m, x), ref, rtol=1e-4, atol=1e-5)


def test_bordes_del_relleno_no_se_alteran():
    """El sesgo b NO puede plegarse en una conv con relleno: los bordes lo delatarían."""
    rng = np.random.default_rng(3)
    m = _modelo_lcnet(rng, c=4)
    x = rng.normal(size=(1, 3, 17, 23)).astype(np.float32)
    ref = _correr(m, x)
    grafo.plegar_afines(m)
    got = _correr(m, x)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)


def test_transformar_bytes_es_determinista_y_no_toca_modelos_ajenos():
    rng = np.random.default_rng(1)
    datos = _modelo_lcnet(rng).SerializeToString()
    a, sa = grafo.transformar_bytes(datos)
    b, _ = grafo.transformar_bytes(datos)
    assert a == b and a != datos and sa["pre"] == 6
    # un modelo sin patrones sale con los mismos bytes
    g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "r",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])])
    crudo = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)], ir_version=9).SerializeToString()
    assert grafo.transformar_bytes(crudo)[0] is crudo
    assert grafo.transformar_bytes(b"no es un onnx")[0] == b"no es un onnx"


def test_activo_se_apaga_solo_con_cero(monkeypatch):
    monkeypatch.delenv(grafo.VAR_GRAFO, raising=False)
    assert grafo.activo()
    monkeypatch.setenv(grafo.VAR_GRAFO, "0")
    assert not grafo.activo() and grafo.sufijo_cache() == ""
    monkeypatch.setenv(grafo.VAR_GRAFO, "xx")
    assert grafo.activo()


def test_cache_de_grafos_separa_con_y_sin_cirugia(tmp_path, monkeypatch):
    """La clave del caché y lo firmado llevan '+grafo<N>': ni se mezclan ni se reusan."""
    import json

    from legereocr.motores import sesiones

    ruta = tmp_path / "sintetico_lcnet.onnx"
    ruta.write_bytes(_modelo_lcnet(np.random.default_rng(2)).SerializeToString())
    x = np.random.default_rng(5).normal(size=(1, 3, 17, 23)).astype(np.float32)
    caches = tmp_path / "cache"
    monkeypatch.setenv("LEGERE_MOTOR", "ort")
    salidas = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(grafo.VAR_GRAFO, flag)
        for _ in range(2):          # la segunda carga sale del caché
            s = sesiones.crear_sesion(ruta, None, dir_cache=caches)
        salidas[flag] = s.run(None, {"x": x})[0]
    m = len(sesiones._MAGIA)
    cabeceras = [json.loads(d[m + 4:m + 4 + int.from_bytes(d[m:m + 4], "big")])["componentes"]
                 for d in (p.read_bytes() for p in caches.glob("*.ortc"))]
    assert len(cabeceras) == 2
    assert sorted(c["ort"].endswith(f"+grafo{grafo.VERSION_GRAFO}") for c in cabeceras) == [False, True]
    np.testing.assert_allclose(salidas["1"], salidas["0"], rtol=1e-4, atol=1e-5)


def _mini(nodos, ini):
    g = helper.make_graph(
        nodos, "m", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])], ini)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=9).SerializeToString()


@pytest.mark.parametrize("ciclo", [[("a", "b"), ("b", "a")], [("a", "a")]])
def test_ciclo_de_identity_no_cuelga_y_devuelve_el_original(ciclo):
    nodos = [helper.make_node("Identity", [e], [s]) for e, s in ciclo]
    nodos.append(helper.make_node("Add", ["a", "x"], ["y"]))
    crudo = _mini(nodos, [])
    assert grafo.transformar_bytes(crudo)[0] == crudo


@pytest.mark.parametrize("a", [float("nan"), float("inf"), 1e-40])
def test_afin_que_desborda_float32_deja_el_modelo_intacto(a):
    ini = [_cte("w", np.ones((4, 1, 1, 1))), _cte("a", [a]), _cte("b", [1.0])]
    nodos = [helper.make_node("Mul", ["x", "a"], ["t"]), helper.make_node("Add", ["t", "b"], ["u"]),
             helper.make_node("Conv", ["u", "w"], ["y"], group=4, pads=[1, 1, 1, 1], kernel_shape=[1, 1])]
    crudo = _mini(nodos, ini)
    assert grafo.transformar_bytes(crudo)[0] == crudo
