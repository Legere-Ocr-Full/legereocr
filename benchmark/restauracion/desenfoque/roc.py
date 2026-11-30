r"""H4: ROC de las medidas de nitidez. Positivos = desenfocadas (que merecen deconvolución); negativos = nítidas, incl. las que
'parecen blandas': letra fina, negrita, letra de 5-8 px, 150 DPI, térmica de recibo, tinta pálida.
Uso: python -I roc.py --particion ajuste|prueba --salida r.json   (umbrales: se eligen en ajuste y se aplican en prueba)
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path
import cv2, numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import generar, nitidez  # noqa: E402

NEG = ["limpia", "pequena", "dpi150", "negrita", "fina", "termica", "palida"]
POS = ["d25", "d30", "d35", "d40", "f30", "m10_45", "m15_0", "m25_30"]
DUDOSA = ["d20", "f20", "m5_0"]


def variante(pg, nombre, rng):
    P, T = generar.P, generar.T
    if nombre in POS or nombre in DUDOSA:
        return generar.degradar(pg, nombre, rng)
    esc, sig, q, pap, tin = generar.ESCALA, 2.0, 85, P, T
    if nombre == "pequena":
        esc = 0.4
    elif nombre == "dpi150":
        esc = 0.5
    elif nombre == "negrita":
        pg = cv2.erode(pg, np.ones((3, 3), np.uint8))
    elif nombre == "fina":
        pg = cv2.dilate(pg, np.ones((2, 2), np.uint8))
    elif nombre == "termica":
        pap, tin, sig, q = 215.0, 150.0, 4.0, 80
        pg = cv2.GaussianBlur(pg, (0, 0), 0.6)
    elif nombre == "palida":
        pap, tin = 235.0, 205.0
    I = tin + (pap - tin) * pg
    I = cv2.resize(I, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
    I = I + rng.normal(0, sig, I.shape).astype(np.float32)
    _, j = cv2.imencode(".jpg", np.clip(I, 0, 255).round().astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(j, cv2.IMREAD_GRAYSCALE)


def auc(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particion", required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    corpus = Path(os.environ["LEGERE_CORPUS_GT"])
    man = {i["id"]: i for i in json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))["items"]}
    filas = []
    for ip, pid in enumerate(generar.PARTICIONES[a.particion]):
        arch = corpus / man[pid]["variantes"]["limpia"]["archivo"]
        pg = cv2.imdecode(np.fromfile(str(arch), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        for k, nom in enumerate(NEG + POS + DUDOSA):
            rng = np.random.default_rng(91000 + ip * 100 + k)
            m = nitidez.medidas(variante(pg, nom, rng))
            filas.append({"pag": pid, "var": nom, "clase": "neg" if nom in NEG else ("pos" if nom in POS else "dud"), **m})
        print(pid, flush=True)
    a.salida.write_text(json.dumps(filas), encoding="utf-8")


if __name__ == "__main__":
    main()
