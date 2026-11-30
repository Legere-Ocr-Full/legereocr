"""Perfil por operador de PP-DocLayoutV3 (RT-DETR) con ORT.

    LEGERE_MODELOS=<modelos> python benchmark/velocidad/perfil_v3.py SALIDA_DIR [--cirugia] [--hilos 8] [--reps 6]

Imprime el tiempo de kernel por tipo de operador y los nodos mas caros. Con carga solo valen los porcentajes.
"""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
MODELOS = Path(os.environ["LEGERE_MODELOS"])
SALIDA = Path(sys.argv[1])
SALIDA.mkdir(parents=True, exist_ok=True)
CIRUGIA = "--cirugia" in sys.argv
HILOS = int(sys.argv[sys.argv.index("--hilos") + 1]) if "--hilos" in sys.argv else 8
REPS = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 6
datos = (MODELOS / "pp_doclayoutv3.onnx").read_bytes()
if CIRUGIA:
    from legereocr.motores import grafo
    datos = grafo.transformar_bytes(datos)[0]
op = ort.SessionOptions()
op.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
op.intra_op_num_threads = HILOS
op.enable_cpu_mem_arena = False
op.enable_profiling = True
op.profile_file_prefix = str(SALIDA / f"perfil_v3_{ort.__version__}")
s = ort.InferenceSession(datos, op, providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0)
ent = {"im_shape": np.array([[800, 800]], np.float32), "image": rng.random((1, 3, 800, 800), dtype=np.float32),
       "scale_factor": np.array([[1, 1]], np.float32)}
ent = {k: v for k, v in ent.items() if k in {i.name for i in s.get_inputs()}}
for _ in range(2):
    s.run(None, ent)
for _ in range(REPS):
    s.run(None, ent)
ev = json.loads(Path(s.end_profiling()).read_text(encoding="utf-8"))
por_op, por_nodo = collections.Counter(), collections.Counter()
for e in ev:
    if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time"):
        por_op[e["args"].get("op_name", "?")] += e["dur"]
        por_nodo[e["name"]] += e["dur"]
total = sum(por_op.values())
print(f"v3 ort {ort.__version__} cirugia={CIRUGIA}: {total / REPS / 1000:.1f} ms/pasada (kernels), {len(por_nodo)} nodos")
for k, v in por_op.most_common(14):
    print(f"   {k:24s} {100 * v / total:5.1f} %  {v / REPS / 1000:7.1f} ms")
print("   nodos top:", ", ".join(f"{k[:-12]}={100 * v / total:.1f}%" for k, v in por_nodo.most_common(6)))
