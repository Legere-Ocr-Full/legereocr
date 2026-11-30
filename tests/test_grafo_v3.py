"""Cirugía de PP-DocLayoutV3 (grafo.mascara_a_cajas): el bloque de «caja de la máscara» se reduce a un
ReduceMax sobre los logits sin cambiar un solo valor. Modelo sintético que imita el bloque + prueba con el
modelo real (si está en ``modelos/``)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from legereocr.motores import grafo  # noqa: E402

K, H, W = 5, 6, 7


def _modelo_bloque(grid_x_por_columnas=True, tercera_salida=True) -> onnx.ModelProto:
    gx = np.tile(np.arange(W, dtype=np.float32), (H, 1))              # constante por filas: varía en x
    gy = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))     # constante por columnas: varía en y
    if not grid_x_por_columnas:
        gx = gx + np.arange(H, dtype=np.float32)[:, None]             # varía en los dos ejes -> no aplica
    ini = [
        numpy_helper.from_array(gx, "gx"), numpy_helper.from_array(gy, "gy"),
        numpy_helper.from_array(np.zeros((), np.float32), "c0"),
        numpy_helper.from_array(np.array([0.0], np.float32), "z1"),
        numpy_helper.from_array(np.array([1e8], np.float32), "grande"),
        numpy_helper.from_array(np.array([1, K, H, W], np.int64), "forma4"),
        numpy_helper.from_array(np.array([1, K, -1], np.int64), "forma3"),
    ]
    n = [
        helper.make_node("Reshape", ["L", "forma4"], ["R"]),
        helper.make_node("Greater", ["R", "c0"], ["G"]),
        helper.make_node("Cast", ["G"], ["Cf"], to=TensorProto.FLOAT),
    ]
    salidas_red = []
    for e, g in (("x", "gx"), ("y", "gy")):
        n += [
            helper.make_node("Mul", [g, "Cf"], [f"M{e}"]),
            helper.make_node("Reshape", [f"M{e}", "forma3"], [f"Ms{e}"]),
            helper.make_node("ReduceMax", [f"Ms{e}"], [f"{e}max"], axes=[-1], keepdims=0),
            helper.make_node("Shape", [f"M{e}"], [f"S{e}"]),
            helper.make_node("Expand", ["z1", f"S{e}"], [f"Z{e}"]),
            helper.make_node("Add", ["grande", f"Z{e}"], [f"B{e}"]),
            helper.make_node("Where", ["G", f"M{e}", f"B{e}"], [f"W{e}"]),
            helper.make_node("Reshape", [f"W{e}", "forma3"], [f"Ws{e}"]),
            helper.make_node("ReduceMin", [f"Ws{e}"], [f"{e}min"], axes=[-1], keepdims=0),
        ]
        salidas_red += [f"{e}max", f"{e}min"]
    n += [
        helper.make_node("Cast", ["G"], ["Ci"], to=TensorProto.INT32),
        helper.make_node("ReduceMax", ["Ci"], ["hay"], axes=[2, 3], keepdims=0),
        helper.make_node("Cast", ["hay"], ["hayf"], to=TensorProto.FLOAT),
        helper.make_node("Concat", salidas_red + ["hayf"], ["o0"], axis=0),
        helper.make_node("ReduceSum", ["R"], ["o1"], keepdims=0),
        helper.make_node("Relu", ["R"], ["o2"]),                     # «máscaras»: nadie las lee
    ]
    salidas = [helper.make_tensor_value_info("o0", TensorProto.FLOAT, None),
               helper.make_tensor_value_info("o1", TensorProto.FLOAT, None)]
    if tercera_salida:
        salidas.append(helper.make_tensor_value_info("o2", TensorProto.FLOAT, None))
    g = helper.make_graph(n, "bloque", [helper.make_tensor_value_info("L", TensorProto.FLOAT, [1, K, H, W])],
                          salidas, ini)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


def _correr(datos: bytes, x: np.ndarray):
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(datos, o, providers=["CPUExecutionProvider"])
    return s.run(None, {"L": x}), [o.name for o in s.get_outputs()]


def _entradas():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1, K, H, W)).astype(np.float32)
    x[0, 1] = -np.abs(x[0, 1]) - 0.1          # instancia vacía
    x[0, 2] = np.abs(x[0, 2]) + 0.1           # instancia llena
    x[0, 3] = -1.0
    x[0, 3, 4, 2] = 0.5                       # un solo píxel
    return x


def test_bloque_de_mascara_exacto_y_sin_la_tercera_salida():
    m = _modelo_bloque()
    nuevo, stats = grafo.transformar_bytes(m.SerializeToString())
    assert stats.get("v3") == 1
    assert nuevo != m.SerializeToString()
    x = _entradas()
    (a0, a1, _a2), _ = _correr(m.SerializeToString(), x)
    (b0, b1), nombres = _correr(nuevo, x)
    assert nombres == ["o0", "o1"]
    assert np.array_equal(a0, b0) and np.array_equal(a1, b1)
    # la instancia vacía da max 0 y min 1e8; la de un píxel, sus coordenadas
    assert a0.reshape(-1)[:K].tolist()[3] == 2.0        # xmax de la instancia de un píxel


def test_sin_el_patron_no_toca_el_modelo():
    m = _modelo_bloque(grid_x_por_columnas=False)           # rejilla que varía en ambos ejes
    datos = m.SerializeToString()
    assert grafo.mascara_a_cajas(onnx.load_from_string(datos)) == {"v3": 0}
    assert grafo.transformar_bytes(datos)[0] == datos
    # dos salidas (no es V3): intacto
    assert grafo.mascara_a_cajas(onnx.load_from_string(_modelo_bloque(tercera_salida=False).SerializeToString())) == {"v3": 0}


def test_apagado_por_variable(monkeypatch):
    monkeypatch.setenv("LEGERE_GRAFO_V3", "0")
    assert not grafo.v3_activo()
    nuevo, stats = grafo.transformar_bytes(_modelo_bloque().SerializeToString())
    assert not stats.get("v3")
    assert "sv3" in grafo.sufijo_cache()


def test_modelo_real_v3_igual_en_filas_usadas():
    ruta = Path(os.environ.get("LEGERE_MODELOS") or Path(__file__).resolve().parents[1] / "modelos") / "pp_doclayoutv3.onnx"
    if not ruta.is_file():
        pytest.skip("falta pp_doclayoutv3.onnx")
    datos = ruta.read_bytes()
    nuevo, stats = grafo.transformar_bytes(datos)
    assert stats.get("v3") == 1 and len(nuevo) < len(datos)
    rng = np.random.default_rng(1)
    ent = {"im_shape": np.array([[800, 800]], np.float32), "scale_factor": np.array([[1.0, 1.0]], np.float32),
           "image": np.clip(rng.normal(0.8, 0.2, (1, 3, 800, 800)), 0, 1).astype(np.float32)}

    def correr(b):
        o = ort.SessionOptions()
        o.intra_op_num_threads = 4
        s = ort.InferenceSession(b, o, providers=["CPUExecutionProvider"])
        return s.run(None, ent)[0]

    a, b = correr(datos), correr(nuevo)
    a, b = a[a[:, 1] >= 0.05], b[b[:, 1] >= 0.05]
    a, b = a[np.lexsort((a[:, 2].round(-1), a[:, 0], a[:, 6]))], b[np.lexsort((b[:, 2].round(-1), b[:, 0], b[:, 6]))]
    assert a.shape == b.shape and np.abs(a - b).max(initial=0) <= 0.5
