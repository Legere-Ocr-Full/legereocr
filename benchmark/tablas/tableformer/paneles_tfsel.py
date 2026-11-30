"""Paneles a la vista: recorte | rejilla del defecto | rejilla de la elegida, con las cajas de palabras del OCR.

Elige por la peor y la mejor diferencia de TEDS entre la política (por defecto ``GL1_0.7_esc_lazy`` de
``politicas_tfsel.py``) y el defecto, y añade las tablas donde la elegida PIERDE filas respecto del defecto.
Las cajas guardadas están en px de la imagen corregida de la página (recorte con margen): se escalan por
``geo.escala`` y se comprueba que las palabras caen sobre el texto (pie de cada panel: «palabras sobre tinta»).

    python -I paneles_tfsel.py fresca2.jsonl --muestras <carpeta> --salida <carpeta> [--n 3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import politicas_tfsel as P  # noqa: E402


def _con_margen(img):
    h, w = img.shape[:2]
    p = max(24, int(0.08 * max(h, w)))
    borde = img[[0, -1], :, :].reshape(-1, 3)
    fondo = [int(v) for v in np.median(borde, axis=0)]
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=fondo)


def _d(r, v):
    return (r[v].get("dims") or r[v]["dims_pre"])[0]


def _dd(r, v):
    d = r[v].get("dims") or r[v]["dims_pre"]
    return f"{d[0]}x{d[1]}"


def base(r, muestras: Path):
    img = cv2.imdecode(np.fromfile(str(muestras / r["banco"] / (r["id"] + ".png")), np.uint8), cv2.IMREAD_COLOR)
    if max(img.shape[:2]) < 1100:
        img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return _con_margen(img)


def tinta_bajo_palabras(img, cajas, sx, sy) -> float:
    """Fracción de las cajas de palabras que contienen tinta oscura (validación del espacio de coordenadas)."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok = 0
    for x0, y0, x1, y1 in cajas:
        a, b, c, d = int(x0 / sx), int(y0 / sy), int(x1 / sx), int(y1 / sy)
        sub = gris[max(0, b):max(0, d), max(0, a):max(0, c)]
        ok += int(sub.size > 0 and sub.min() < 140)
    return ok / max(1, len(cajas))


def dibuja(img, r, v, ancho_max=720, palabras=False, titulo=""):
    sx, sy = r["geo"]["escala"]
    out = img.copy()
    if palabras:
        for x0, y0, x1, y1 in r["geo"]["palabras"]:
            cv2.rectangle(out, (int(x0 / sx), int(y0 / sy)), (int(x1 / sx), int(y1 / sy)), (255, 120, 0), 1)
    else:
        for fila, col, rs, cs, x0, y0, x1, y1, n in r[v]["celdas"]:
            color = (0, 0, 220) if fila % 2 == 0 else (0, 150, 0)
            if n == 0:
                color = (160, 160, 160)
            cv2.rectangle(out, (int(x0 / sx), int(y0 / sy)), (int(x1 / sx), int(y1 / sy)), color, 2 if (rs > 1 or cs > 1) else 1)
            cv2.putText(out, str(fila), (int(x0 / sx) + 2, int(y0 / sy) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    f = ancho_max / out.shape[1]
    out = cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cab = np.full((46, out.shape[1], 3), 255, np.uint8)
    for i, t in enumerate(titulo.split("\n")[:2]):
        cv2.putText(cab, t, (4, 17 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return np.vstack([cab, out])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--muestras", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--politica", default="GL1_0.7_esc_lazy")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    filas = P.cargar(a.jsonl)
    f = P.politicas()[a.politica]
    sel = [f(r)[0] for r in filas]
    dif = np.array([(r["tf"] if s else r["def"])["teds"] - r["def"]["teds"] for r, s in zip(filas, sel)])
    orden = np.argsort(dif)
    peores = [i for i in orden[: a.n]]
    mejores = [i for i in orden[::-1][: a.n]]
    # tablas donde la elegida tiene menos filas que el defecto y que la verdad
    def filas_gt(r):
        return r["html_gt"].count("<tr")
    perd = [i for i, (r, s) in enumerate(zip(filas, sel)) if s and _d(r, "tf") < _d(r, "def") and _d(r, "tf") < filas_gt(r)]
    perd = sorted(perd, key=lambda i: dif[i])[: a.n]
    a.salida.mkdir(parents=True, exist_ok=True)
    resumen = []
    for etiqueta, idxs in (("peor", peores), ("mejor", mejores), ("pierde_filas", perd)):
        for k, i in enumerate(idxs):
            r, s = filas[i], sel[i]
            img = base(r, a.muestras)
            sx, sy = r["geo"]["escala"]
            tinta = tinta_bajo_palabras(img, r["geo"]["palabras"], sx, sy)
            ch = "tf" if s else "def"
            gt_f = filas_gt(r)
            p0 = dibuja(img, r, "def", palabras=True, titulo=f"{etiqueta} {k + 1} {r['banco']} {r['id'][:26]}\\npalabras sobre tinta {tinta:.2f}  filas GT {gt_f}")
            p1 = dibuja(img, r, "def", titulo=f"DEFECTO teds {r['def']['teds']:.3f} filas {_dd(r, 'def')}\\najuste {P.seleccion.puntaje(r['def']['rasgos']):.2f}")
            p2 = dibuja(img, r, "tf", titulo=f"TABLEFORMER teds {r['tf']['teds']:.3f} filas {_dd(r, 'tf')}\\najuste {P.seleccion.puntaje(r['tf']['rasgos']):.2f}  elegida: {ch}")
            h = max(p.shape[0] for p in (p0, p1, p2))
            ps = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in (p0, p1, p2)]
            nombre = a.salida / f"{etiqueta}_{k + 1}_{r['banco']}.png"
            cv2.imencode(".png", np.hstack(ps))[1].tofile(str(nombre))
            resumen.append({"panel": nombre.name, "dif_teds": round(float(dif[i]), 3), "elegida": ch,
                            "filas_def": _d(r, "def"), "filas_tf": _d(r, "tf"), "filas_gt": gt_f,
                            "palabras_sobre_tinta": round(tinta, 2)})
    print(json.dumps(resumen, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
