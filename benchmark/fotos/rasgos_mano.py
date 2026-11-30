r"""Rasgos de letra a mano por renglon (H2 de ticketmano) sobre WildReceipt, para ver si separan lo inventado de lo bien leido
mas alla de la confianza del OCR. Una linea JSON por imagen con los renglones y sus rasgos:

    LEGERE_DESCARGAS=<descargas> LEGERE_MODELOS=<modelos> .venv\Scripts\python.exe -I -X utf8 \
        benchmark\fotos\rasgos_mano.py --banco wr_ajuste --salida r.jsonl [--n 200]

Rasgos (sobre la imagen corregida, con umbral adaptativo): ``sw`` grosor medio del trazo / alto del renglon, ``swcv`` su
variacion, ``bj`` desviacion de la base de las letras / alto, ``hcv`` variacion de la altura de las letras. Los relativos a la
pagina (``sw_rel``, ``bj_rel``) comparan cada renglon con la mediana de sus vecinos: la letra a mano es la «rara» de la hoja.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def rasgos(img, caja):
    import cv2
    import numpy as np
    x0, y0, x1, y1 = [int(round(v)) for v in caja]
    alto = y1 - y0
    g = cv2.cvtColor(img[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
    if g.size == 0 or alto < 8:
        return None
    b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, int(alto * 1.5) | 1, 12)
    n, lab, st_, _ = cv2.connectedComponentsWithStats(b, 8)
    hs, bt, sw = [], [], []
    for i in range(1, n):
        x, y, w, h, a = st_[i]
        if h < 0.4 * alto or h > 1.2 * alto or a < 0.02 * alto * alto:
            continue
        hs.append(h)
        bt.append(y + h)
        cs, _ = cv2.findContours((lab[y:y + h, x:x + w] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = sum(cv2.arcLength(c, True) for c in cs)
        sw.append(2 * a / max(per, 1))
    if len(hs) < 4:
        return None
    hs, bt, sw = np.array(hs, float), np.array(bt, float), np.array(sw)
    return {"hcv": float(hs.std() / hs.mean()), "bj": float(bt.std() / alto), "swcv": float(sw.std() / sw.mean()),
            "sw": float(sw.mean() / alto), "n": len(hs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    from rapidfuzz import fuzz

    from medir_tickettrans import banco

    from legereocr import Legere
    leg = Legere(modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    with open(a.salida, "w", encoding="utf-8") as f:
        for it in banco(a.banco, a.n):
            doc, imagenes = leg._doc_e_imagenes(it["img"], None, None, con_figuras=True)
            pag = doc.paginas[0]
            img = imagenes.get(0)
            verdad = ["".join(x.split()).lower() for x in it["gt_lineas"] if x.strip()]
            filas = []
            for ln in pag.lineas:
                t = "".join(ln.texto.split()).lower()
                if not t or img is None:
                    continue
                r = rasgos(img, ln.caja)
                mejor = max((fuzz.partial_ratio(t, g) for g in verdad), default=0) / 100.0
                filas.append({"conf": round(ln.confianza, 4), "n": len(t), "cer": round(1 - mejor, 3), "r": r,
                              "y": int(ln.caja[1]), "t": ln.texto[:30]})
            for clave in ("sw", "bj", "swcv", "hcv"):
                v = [x["r"][clave] for x in filas if x["r"] and x["conf"] >= 0.95]
                m = st.median(v) if v else None
                for x in filas:
                    if x["r"] and m:
                        x["r"][clave + "_rel"] = round(x["r"][clave] / m if clave in ("sw", "swcv", "hcv") else x["r"][clave] - m, 4)
            f.write(json.dumps({"id": it["id"], "lineas": filas}, ensure_ascii=False) + "\n")
            f.flush()
            imagenes.__exit__(None, None, None)
            print(it["id"], flush=True)
    leg.cerrar()


if __name__ == "__main__":
    main()
