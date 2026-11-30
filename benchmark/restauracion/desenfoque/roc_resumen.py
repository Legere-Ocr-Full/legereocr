import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from roc import auc
D = Path(sys.argv[1])
aj = json.loads((D / "roc_ajuste.json").read_text(encoding="utf-8")); pr = json.loads((D / "roc_prueba.json").read_text(encoding="utf-8"))
M = ["ancho_borde", "medios", "razon_fino", "pleno", "var_esq", "halo"]
def col(f, m, clase=None, var=None):
    return [r[m] for r in f if (clase is None or r["clase"] == clase) and (var is None or r["var"] == var)]
print("mediana por variante (ajuste)")
print("var".ljust(8), *[m[:10].rjust(11) for m in M])
for v in sorted({r["var"] for r in aj}, key=lambda v: [r["clase"] for r in aj if r["var"]==v][0]):
    print(v.ljust(8), *[f"{np.nanmedian(col(aj,m,var=v)):11.3f}" for m in M])
print("\nAUC pos vs neg   ajuste / prueba")
for m in M:
    sgn = 1
    a = auc(col(aj, m, "pos"), col(aj, m, "neg")); b = auc(col(pr, m, "pos"), col(pr, m, "neg"))
    print(m.ljust(12), f"{a:.3f} / {b:.3f}")
# umbral por medida (ajuste): el que da 0 falsos positivos en neg con la mayor sensibilidad; se aplica en prueba
print("\numbral en ajuste (FPR 0 sobre nítidas) -> sensibilidad y FPR en prueba, por variante nítida")
for m in ["ancho_borde", "medios", "razon_fino"]:
    pos_a, neg_a = np.array(col(aj, m, "pos")), np.array(col(aj, m, "neg"))
    hi = np.nanmedian(pos_a) > np.nanmedian(neg_a)
    t = np.nanmax(neg_a) if hi else np.nanmin(neg_a)
    f = (lambda x: np.array(x) > t) if hi else (lambda x: np.array(x) < t)
    sens = np.nanmean([f(r[m]) for r in pr if r["clase"] == "pos"])
    fp = {v: float(np.mean([f(r[m]) for r in pr if r["var"] == v])) for v in ["limpia","pequena","dpi150","negrita","fina","termica","palida"]}
    print(m, "umbral", round(float(t),3), "sens", round(float(sens),3), "FPR prueba", fp)
