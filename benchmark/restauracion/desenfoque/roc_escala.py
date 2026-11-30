r"""ROC de ``pre.desenfoque.es_borrosa`` sobre las variantes de roc.py (misma escala de tamaño que en producción: la
página normalizada a 1980 px). Reporta tasa de falsos positivos por clase de nítida y sensibilidad por clase borrosa.
Uso: python -I roc_escala.py --particion prueba"""
import argparse, os, sys
from pathlib import Path
import cv2, numpy as np, json
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI)); sys.path.insert(0, str(AQUI.parents[2]))
import generar, roc  # noqa: E402
from legereocr.pre import desenfoque  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--particion", required=True); a = ap.parse_args()
corpus = Path(os.environ["LEGERE_CORPUS_GT"])
man = {i["id"]: i for i in json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))["items"]}
res = {}
for ip, pid in enumerate(generar.PARTICIONES[a.particion]):
    pg = cv2.imdecode(np.fromfile(str(corpus / man[pid]["variantes"]["limpia"]["archivo"]), np.uint8), 0).astype(np.float32) / 255
    for k, nom in enumerate(roc.NEG + roc.POS + roc.DUDOSA):
        img = roc.variante(pg, nom, np.random.default_rng(91000 + ip * 100 + k))
        b, sc, d = desenfoque.es_borrosa(img)
        res.setdefault(nom, []).append((b, sc, d["motivo"]))
for nom, v in res.items():
    cl = "neg" if nom in roc.NEG else ("pos" if nom in roc.POS else "dud")
    print(cl, nom.ljust(8), "borrosa", f"{np.mean([x[0] for x in v]):.2f}", "puntaje med", f"{np.median([x[1] for x in v]):.3f}", sorted({x[2] for x in v}))
