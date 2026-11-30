r"""Mide detección y estado de ``legereocr.casillas`` con verdad sintética (PIL), por dpi y nivel.

    .venv\Scripts\python.exe -I benchmark\casillas\medir.py [--paginas 40] [--semilla 7]
Sin modelos ni datos reales. Imprime una tabla markdown: por (dpi, nivel) recall y precisión de
detección y, por marca de verdad, la fracción bien leída (``vacia`` = estado vacía; ``x``/``visto``/
``rellena`` = marcada con la marca correcta; ``tachon`` = tachada) y la binaria marcada/vacía.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sintetico  # noqa: E402
from legereocr import casillas  # noqa: E402

FORMAS = ("cuadrada", "redonda")


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def evaluar(dpi, nivel, paginas, semilla, formas=FORMAS):
    rng = random.Random(semilla * 1000 + dpi)
    tp = fn = fp = 0
    ok = {e: [0, 0] for e in sintetico.ESTADOS}
    bin_ok = [0, 0]
    dud = 0
    for _ in range(paginas):
        img, verdad = sintetico.pagina(rng, dpi, nivel, formas=formas)
        det = casillas.detectar_casillas(img)
        usado = set()
        for v in verdad:
            mejor, mi = 0.0, None
            for i, c in enumerate(det):
                u = _iou(v["caja"], c.caja)
                if u > mejor:
                    mejor, mi = u, i
            if mejor >= 0.5 and mi not in usado:
                usado.add(mi)
                tp += 1
                c = det[mi]
                ok[v["estado"]][1] += 1
                if v["estado"] == "vacia":
                    bien = c.estado == "vacia"
                elif v["estado"] == "tachon":
                    bien = c.estado == "tachada"
                else:
                    bien = c.estado == "marcada" and c.marca == {"rellena": "relleno"}.get(v["estado"], v["estado"])
                ok[v["estado"]][0] += bien
                dud += c.estado == "dudosa"
                bin_ok[1] += 1
                bin_ok[0] += (c.estado == "vacia") == (v["estado"] == "vacia") and c.estado != "dudosa"
            else:
                fn += 1
        fp += len(det) - len(usado)
    return {"recall": tp / max(1, tp + fn), "prec": tp / max(1, tp + fp), "fp": fp,
            **{e: ok[e][0] / max(1, ok[e][1]) for e in ok}, "bin": bin_ok[0] / max(1, bin_ok[1]),
            "dudosa": dud / max(1, tp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paginas", type=int, default=30)
    ap.add_argument("--semilla", type=int, default=7)
    ap.add_argument("--dpis", default="100,150,200,300")
    ap.add_argument("--niveles", default="limpio,medio,fuerte")
    ap.add_argument("--formas", default="cuadrada,redonda")
    a = ap.parse_args()
    cols = ["recall", "prec", "vacia", "x", "visto", "rellena", "tachon", "bin", "dudosa"]
    print("| dpi | nivel | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for dpi in map(int, a.dpis.split(",")):
        for nivel in a.niveles.split(","):
            r = evaluar(dpi, nivel, a.paginas, a.semilla, tuple(a.formas.split(",")))
            print(f"| {dpi} | {nivel} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + f" |  (fp {r['fp']})", flush=True)


if __name__ == "__main__":
    main()
