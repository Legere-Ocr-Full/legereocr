"""Micro-benchmark A/B de motores de inferencia por modelo y forma de entrada (ORT vs OpenVINO).

Intercala los backends ronda a ronda (A,B,C,A,B,C...) para repartir la contención del host por igual y
reporta mediana y MAD de PARED y de CPU del proceso por llamada, más la equivalencia numérica.
Se corre con el venv que tenga ``onnxruntime`` y ``openvino`` (<venv-ov>).

    <venv-ov>\\Scripts\\python.exe benchmark\\rendimiento\\micro_motor.py --modelo rec \\
        --formas 24x48x320,8x48x1600 --rondas 7 --backends ort4,ov_dyn4,ov_sta4 --salida <tmp>\\micro_rec.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _comun as C  # noqa: E402

C.salida_utf8()
MODELOS = C.RAIZ / "modelos"
ARCHIVOS = {"rec": "latin_PP-OCRv5_rec_mobile.onnx", "det_server": "ch_PP-OCRv5_det_server.onnx",
            "det_mobile": "ch_PP-OCRv5_det_mobile.onnx", "det_v6m": "PP-OCRv6_medium_det.onnx",
            "layout": "pp_doclayout_s.onnx"}


def crear(backend: str, ruta: Path):
    """Devuelve ``fn(tensor) -> ndarray`` y metadatos de la creación."""
    t0 = time.perf_counter()
    if backend.startswith("ort"):
        import onnxruntime as ort
        hilos = int(backend[3:].split("_")[0])   # ort<N>[_basic|_ext|_nospin|_noarena]
        o = ort.SessionOptions()
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "_basic" in backend:
            o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        elif "_ext" in backend:
            o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        if "_nomem" in backend:
            o.enable_mem_pattern = False
        if "_noarena" in backend:
            o.enable_cpu_mem_arena = False
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.intra_op_num_threads = hilos
        o.inter_op_num_threads = 1
        if backend.endswith("_nospin"):
            o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        s = ort.InferenceSession(str(ruta), sess_options=o, providers=["CPUExecutionProvider"])
        nombre = s.get_inputs()[0].name
        return (lambda x: s.run(None, {nombre: x})[0]), {"carga_s": round(time.perf_counter() - t0, 3)}
    import openvino as ov
    tokens = backend.split("_")
    estrategia = "dyn" if tokens[1].startswith("dyn") else "sta"
    hilos = int("".join(ch for ch in tokens[1] if ch.isdigit()))
    hint = "THROUGHPUT" if "thr" in tokens else "LATENCY"
    core = ov.Core()
    cfg = {"PERFORMANCE_HINT": hint, "INFERENCE_NUM_THREADS": hilos}
    if "f32" in tokens:
        cfg["INFERENCE_PRECISION_HINT"] = "f32"
    modelo = core.read_model(str(ruta))
    if estrategia == "dyn":
        comp = core.compile_model(modelo, "CPU", cfg)
        req = comp.create_infer_request()
        nombre = modelo.inputs[0].get_any_name()
        meta = {"carga_s": round(time.perf_counter() - t0, 3)}
        return (lambda x: req.infer({nombre: x})[comp.outputs[0]]), meta
    cache = {}

    def f(x):
        forma = x.shape
        if forma not in cache:
            tt = time.perf_counter()
            m = core.read_model(str(ruta))
            m.reshape({m.inputs[0].get_any_name(): list(forma)})
            comp = core.compile_model(m, "CPU", cfg)
            cache[forma] = (comp, comp.create_infer_request(), m.inputs[0].get_any_name())
            meta["compila_forma_s"] = meta.get("compila_forma_s", 0) + round(time.perf_counter() - tt, 3)
        comp, req, nombre = cache[forma]
        return req.infer({nombre: x})[comp.outputs[0]]
    meta = {"carga_s": round(time.perf_counter() - t0, 3)}
    return f, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, choices=list(ARCHIVOS))
    ap.add_argument("--formas", required=True, help="rec: NxHxW (alto 48 fijo); det: HxW (batch 1). Separadas por coma")
    ap.add_argument("--backends", default="ort4,ov_dyn4,ov_sta4")
    ap.add_argument("--rondas", type=int, default=7)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    ruta = MODELOS / ARCHIVOS[a.modelo]
    rng = np.random.default_rng(0)
    entradas = {}
    for f in a.formas.split(","):
        p = [int(v) for v in f.split("x")]
        forma = (p[0], 3, p[1], p[2]) if a.modelo == "rec" else (1, 3, p[0], p[1])
        entradas[f] = np.clip(rng.normal(0, 0.8, forma), -2.5, 2.5).astype(np.float32)
    host0 = C.carga_host()
    fns, meta = {}, {}
    for b in a.backends.split(","):
        fns[b], meta[b] = crear(b, ruta)
    res = {"modelo": a.modelo, "host_antes": host0, "meta": meta, "formas": {}}
    for f, x in entradas.items():
        tiempos = {b: {"pared": [], "cpu": []} for b in fns}
        salidas = {}
        for b in fns:                       # calentamiento (y compilación por forma)
            salidas[b] = fns[b](x)
            fns[b](x)
        for r in range(a.rondas):
            for b in fns:                   # intercalado A/B
                c0, w0 = time.process_time(), time.perf_counter()
                fns[b](x)
                tiempos[b]["pared"].append(time.perf_counter() - w0)
                tiempos[b]["cpu"].append(time.process_time() - c0)
        base = list(fns)[0]
        ref = salidas[base]
        filas = {}
        for b in fns:
            pw, pc = tiempos[b]["pared"], tiempos[b]["cpu"]
            dif = float(np.max(np.abs(salidas[b].astype(np.float64) - ref))) if salidas[b].shape == ref.shape else None
            arg = (float(np.mean(np.argmax(salidas[b], -1) == np.argmax(ref, -1)))
                   if a.modelo == "rec" and salidas[b].shape == ref.shape else None)
            filas[b] = {"pared_med_ms": round(1000 * statistics.median(pw), 1),
                        "pared_mad_ms": round(1000 * statistics.median([abs(v - statistics.median(pw)) for v in pw]), 1),
                        "cpu_med_ms": round(1000 * statistics.median(pc), 1),
                        "max_dif_vs_" + base: dif, "argmax_igual": arg}
        res["formas"][f] = filas
        print(f, {b: (v["pared_med_ms"], v["cpu_med_ms"]) for b, v in filas.items()}, flush=True)
    res["host_despues"] = C.carga_host()
    res["mem"] = C.memoria_proceso()
    Path(a.salida).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("host", host0, "->", res["host_despues"], "mem", res["mem"])


if __name__ == "__main__":
    main()
