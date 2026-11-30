"""Verifica y mide la cirugia de PP-DocLayoutV3 (mascara_a_cajas): salida 0 y 1 iguales y tiempo A/B intercalado.

    LEGERE_MODELOS=<modelos> LEGERE_OMNI_BASE=<omnidocbench> python benchmark/velocidad/verif_v3.py [N paginas] [reps]
"""
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from legereocr.motores import grafo  # noqa: E402

MODELOS = Path(os.environ["LEGERE_MODELOS"])
BASE = Path(os.environ["LEGERE_OMNI_BASE"])
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
datos = (MODELOS / "pp_doclayoutv3.onnx").read_bytes()
nuevos, stats = grafo.transformar_bytes(datos)
print("ort", ort.__version__, "stats", {k: v for k, v in stats.items() if k.startswith("v3")}, "bytes", len(datos), "->", len(nuevos))


def abrir(b):
    op = ort.SessionOptions()
    op.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    op.intra_op_num_threads = 8
    op.enable_cpu_mem_arena = False
    return ort.InferenceSession(b, op, providers=["CPUExecutionProvider"])


sa, sb = abrir(datos), abrir(nuevos)
REF = "--ref" in sys.argv
if REF:
    o0 = ort.SessionOptions()
    o0.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    o0.intra_op_num_threads = 8
    o0.enable_cpu_mem_arena = False
    s0 = ort.InferenceSession(datos, o0, providers=["CPUExecutionProvider"])
ruido = [0, 0]      # (original optimizado vs sin optimizar, cirugia vs sin optimizar) discordancias
print("salidas", [o.name for o in sa.get_outputs()], [o.name for o in sb.get_outputs()])
imgs = sorted(p for p in (BASE / "images").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))[:N]


def entrada(p):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    al, an = img.shape[:2]
    x = cv2.resize(img, (800, 800), interpolation=cv2.INTER_CUBIC)
    x = np.ascontiguousarray(x[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
    return {"im_shape": np.array([[800, 800]], np.float32), "image": x,
            "scale_factor": np.array([[800 / al, 800 / an]], np.float32)}


def comparar(a, b, piso=0.05, tol=0.5):
    """Las filas que Legere usa (score >= piso): clase y orden exactos, geometria y score a ``tol``.
    Las de score < piso y los empates exactos de score pueden reordenarse por ruido de float."""
    a, b = a[a[:, 1] >= piso], b[b[:, 1] >= piso]
    a, b = a[np.lexsort((a[:, 2].round(-1), a[:, 0], a[:, 6]))], b[np.lexsort((b[:, 2].round(-1), b[:, 0], b[:, 6]))]     # empates de score: orden de filas libre
    return (a.shape == b.shape and np.array_equal(a[:, [0, 6]], b[:, [0, 6]])
            and float(np.abs(a - b).max(initial=0)) <= tol)


ta, tb, iguales, difs = [], [], 0, 0
for p in imgs:
    e = entrada(p)
    ra = sa.run(None, e)
    rb = sb.run(None, e)
    ok = comparar(ra[0], rb[0]) and np.array_equal(ra[1], rb[1])
    iguales += ok
    if REF:
        r0 = s0.run(None, e)
        ruido[0] += not comparar(r0[0], ra[0])
        ruido[1] += not comparar(r0[0], rb[0])
    if not ok:
        difs += 1
        print("  DIFIERE", p.name, ra[0].shape, rb[0].shape,
              float(np.abs(ra[0] - rb[0]).max()) if ra[0].shape == rb[0].shape else "forma")
    for _ in range(REPS):
        t = time.perf_counter(); sa.run(None, e); ta.append(time.perf_counter() - t)
        t = time.perf_counter(); sb.run(None, e); tb.append(time.perf_counter() - t)
print(f"paginas {len(imgs)}: filas usadas identicas (clase/orden exactos, geometria <= 0.5 px) {iguales}/{len(imgs)}")
ta, tb = np.array(ta), np.array(tb)
if REF:
    print(f"referencia ORT sin optimizar: discordancias original {ruido[0]}, cirugia {ruido[1]} de {len(imgs)}")
print(f"original: mediana {np.median(ta):.3f} s  min {ta.min():.3f}   cirugia: mediana {np.median(tb):.3f} s  min {tb.min():.3f}   razon mediana {np.median(tb)/np.median(ta):.3f}  min {tb.min()/ta.min():.3f}")
