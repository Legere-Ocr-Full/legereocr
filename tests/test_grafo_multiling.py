"""Cirugía del grafo en el estilo de exportación de los rec multilingües (Constant + Reshape de sesgos)."""
from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import helper, numpy_helper  # noqa: E402

from legereocr.motores import grafo  # noqa: E402
from tests.test_grafo import _correr, _modelo_lcnet  # noqa: E402


def _estilo_paddle(m):
    """Los inicializadores pasan a nodos Constant y cada sesgo (1,C,1,1) a Reshape(b[C], forma Constante)."""
    g = m.graph
    nodos, nuevos = [], []
    for i in g.initializer:
        a = numpy_helper.to_array(i)
        if i.name.startswith("sb"):
            c = a.size
            nodos.append(helper.make_node("Constant", [], [i.name + "_v"], value=numpy_helper.from_array(a.reshape(c), i.name + "_t")))
            nodos.append(helper.make_node("Constant", [], [i.name + "_s"], value=numpy_helper.from_array(np.array([1, c, 1, 1], dtype=np.int64), i.name + "_f")))
            nodos.append(helper.make_node("Reshape", [i.name + "_v", i.name + "_s"], [i.name]))
        elif a.size == 1 or i.name.startswith("w"):
            nodos.append(helper.make_node("Constant", [], [i.name], value=i))
        else:
            nuevos.append(i)
    orden = nodos + list(g.node)
    del g.node[:]
    g.node.extend(orden)
    del g.initializer[:]
    g.initializer.extend(nuevos)
    return m


def test_pliega_constantes_y_reshapes_de_sesgo():
    rng = np.random.default_rng(3)
    m = _estilo_paddle(_modelo_lcnet(rng))
    x = rng.normal(size=(1, 3, 17, 23)).astype(np.float32)
    ref = _correr(m, x)
    nuevo, stats = grafo.transformar_bytes(m.SerializeToString())
    assert stats["pre"] > 0 and stats["post_exacto"] + stats["post_add"] > 0
    m2 = onnx.load_from_string(nuevo)
    tipos = {n.op_type for n in m2.graph.node}
    assert "Constant" not in tipos and "Reshape" not in tipos
    np.testing.assert_allclose(_correr(m2, x), ref, rtol=1e-4, atol=1e-5)


def test_reshape_con_ceros_o_cero_permitido_se_deja():
    g = helper.make_graph(
        [helper.make_node("Reshape", ["w", "f"], ["y"])], "t", [],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 3])],
        [numpy_helper.from_array(np.zeros(6, np.float32), "w"), numpy_helper.from_array(np.array([0, 3], np.int64), "f")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)], ir_version=9)
    assert grafo.reshapes_constantes(m) == 0


def _cabeza_det(rng, cin=16, c1=16, c2=1):
    ini = [numpy_helper.from_array(a.astype(np.float32), n) for n, a in {
        "w1": rng.normal(size=(cin, c1, 2, 2)), "b1": rng.normal(size=(c1,)), "sb1": rng.normal(size=(1, c1, 1, 1)),
        "w2": rng.normal(size=(c1, c2, 2, 2)), "b2": rng.normal(size=(c2,)), "sb2": rng.normal(size=(1, c2, 1, 1))}.items()]
    n = [
        helper.make_node("ConvTranspose", ["x", "w1", "b1"], ["t1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Add", ["t1", "sb1"], ["a1"]),
        helper.make_node("Relu", ["a1"], ["r1"]),
        helper.make_node("ConvTranspose", ["r1", "w2", "b2"], ["t2"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Add", ["t2", "sb2"], ["a2"]),
        helper.make_node("Sigmoid", ["a2"], ["y"]),
    ]
    g = helper.make_graph(n, "t", [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, cin, 5, 7])],
                          [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, c2, 20, 28])], ini)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)], ir_version=9)


@pytest.mark.parametrize("c2", [1, 3])
def test_cabeza_convtranspose_en_cadena_es_equivalente(c2):
    rng = np.random.default_rng(5)
    m = _cabeza_det(rng, c2=c2)
    x = rng.normal(size=(1, 16, 5, 7)).astype(np.float32)
    ref = _correr(m, x)
    stats = grafo.convtranspose_a_conv(m)
    assert stats["cadena"] == 1
    assert "ConvTranspose" not in {n.op_type for n in m.graph.node}
    np.testing.assert_allclose(_correr(m, x), ref, rtol=1e-5, atol=1e-6)


def test_convtranspose_suelto_es_equivalente():
    rng = np.random.default_rng(6)
    m = _cabeza_det(rng)
    x = rng.normal(size=(1, 16, 5, 7)).astype(np.float32)
    ref = _correr(m, x)
    assert grafo.convtranspose_a_conv(m, cadena=False)["ct"] == 2
    np.testing.assert_allclose(_correr(m, x), ref, rtol=1e-5, atol=1e-6)
