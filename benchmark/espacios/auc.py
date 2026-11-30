"""AUC por característica (positivo = la verdad tiene un espacio entre el par) y percentiles. Uso: auc.py gt|det aj|te"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import datos, nucleo_esp as ne

modo, banco = sys.argv[1], sys.argv[2]
tab = datos.tabla(); ne.TAB_GLOBAL[:] = tab
docs = datos.cord(banco, modo); ne.preparar(docs, tab)
P = [p for d in docs for ln in d["lineas"] for p in ln["_r"]["pares"] if p["y"] is not None]
y = np.array([p["y"] for p in P])
print(modo, banco, "pares", len(y), "pos", int(y.sum()))
def auc(s, y):
    from rapidfuzz.distance import Levenshtein  # noqa
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
for k in ne.FEATS:
    s = np.array([p[k] for p in P], float)
    print(f"{k:10s} AUC {auc(s, y):.3f}  pos pct25/50/75 {np.percentile(s[y==1],[25,50,75]).round(2).tolist()}  neg pct50/90/99 {np.percentile(s[y==0],[50,90,99]).round(2).tolist()}")
from collections import Counter
print("pares positivos por (c0,c1) clase:", Counter((ne.clase_car(p['c0']), ne.clase_car(p['c1'])) for p in P if p['y']==1).most_common(8))
