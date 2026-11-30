"""RAM por modelo y por forma en OpenVINO, sin el pipeline: compila un ONNX con una configuración y le pasa formas.

    python ovram_modelos.py --modelo <ruta.onnx> --formas rec|det --props "CLAVE=valor,..." [--hilos 3]
Imprime el working set tras leer, compilar y tras cada tanda de formas (JSON en una línea).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rendimiento"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402

import _comun as C  # noqa: E402
from legereocr.motores.openvino_motor import propiedades_extra  # noqa: E402


def ws():
    return C.memoria_proceso()["ws_mb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--formas", default="rec")
    ap.add_argument("--props", default="")
    ap.add_argument("--hilos", type=int, default=3)
    a = ap.parse_args()
    import openvino as ov
    core = ov.Core()
    ev = {"props": a.props, "base": ws()}
    m = core.read_model(a.modelo)
    ev["leido"] = ws()
    cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": a.hilos, "INFERENCE_PRECISION_HINT": "f32"}
    cfg.update(propiedades_extra(a.props))
    c = core.compile_model(m, "CPU", cfg)
    ev["compilado"] = ws()
    pet = c.create_infer_request()
    nombre = c.inputs[0]
    rng = np.random.default_rng(0)
    if a.formas == "rec":
        formas = [(b, 3, 48, w) for w in range(320, 1601, 64) for b in (1, 3, 6, 8)]
    else:
        formas = [(1, 3, h, w) for h in range(480, 961, 32) for w in range(480, 961, 64)]
    paso = max(1, len(formas) // 4)
    datos = {f: rng.standard_normal(f).astype(np.float32) for f in formas}
    import time
    for vuelta in (1, 2):                 # la 2a repite las mismas formas: costo de recompilar si la caché las soltó
        t0 = time.perf_counter()
        for i, f in enumerate(formas, 1):
            pet.infer({nombre: datos[f]})
            if vuelta == 1 and (i == 1 or i % paso == 0 or i == len(formas)):
                ev[f"formas_{i}"] = ws()
        ev[f"vuelta{vuelta}_s"] = round(time.perf_counter() - t0, 2)
    ev["pico"] = C.memoria_proceso()["pico_ws_mb"]
    print(json.dumps(ev))


main()
