"""Microbenchmark de session.run del reconocedor: mismo tensor, distinto modelo / versión de ORT / opciones.

  python -I micro_rec.py MODELO.onnx [--hilos 8] [--forma 8,512] [--n 15] [--nivel all] [--spin 1]

Imprime versión de ORT, mediana de ms por run y los metadatos útiles del modelo. Sin datos de documentos.
"""
import argparse
import statistics
import time

import numpy as np
import onnxruntime as ort


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo")
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--forma", default="8,512", help="B,W")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--nivel", default="all", choices=["disable", "basic", "extended", "all"])
    ap.add_argument("--spin", type=int, default=1)
    ap.add_argument("--arena", type=int, default=0)
    a = ap.parse_args()
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.hilos
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = {"disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
                                   "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                                   "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
                                   "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}[a.nivel]
    so.enable_cpu_mem_arena = bool(a.arena)
    so.add_session_config_entry("session.intra_op.allow_spinning", str(a.spin))
    s = ort.InferenceSession(a.modelo, so, providers=["CPUExecutionProvider"])
    b, w = (int(v) for v in a.forma.split(","))
    x = np.random.RandomState(0).uniform(-1, 1, (b, 3, 48, w)).astype(np.float32)
    nombre = s.get_inputs()[0].name
    for _ in range(3):
        s.run(None, {nombre: x})
    ts = []
    for _ in range(a.n):
        t = time.perf_counter()
        s.run(None, {nombre: x})
        ts.append((time.perf_counter() - t) * 1000)
    print(f"ORT {ort.__version__} nivel={a.nivel} hilos={a.hilos} spin={a.spin} forma={b}x{w} "
          f"mediana={statistics.median(ts):.1f}ms min={min(ts):.1f} salida={s.get_outputs()[0].shape} "
          f"modelo={a.modelo.split('/')[-1].split(chr(92))[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
