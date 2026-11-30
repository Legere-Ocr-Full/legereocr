r"""Cuenta renglones «inventados» (CER >= 0.5 contra su mejor renglón de la verdad) antes y después, y arma paneles
original | lo que recibe el detector, para las páginas donde cambia la lectura.

Uso: python -I inventados_jpeg.py --banco b.json --off a.jsonl --on b.jsonl [--paneles <dir> --n 12]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
import metricas  # noqa: E402


def inventados(texto: str, gt: str) -> int:
    ref = [metricas.normalizar(l) for l in gt.splitlines() if l.strip()]
    n = 0
    for l in texto.splitlines():
        t = metricas.normalizar(l)
        if len(t) < 4 or not ref:
            continue
        mejor = min(Levenshtein.distance(t, r) / max(len(t), len(r)) for r in ref)
        n += mejor >= 0.5
    return n


def cargar(ruta):
    return {json.loads(l)["id"]: json.loads(l) for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--on", type=Path, required=True)
    ap.add_argument("--paneles", type=Path)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    banco = {i["id"]: i for i in json.loads(a.banco.read_text(encoding="utf-8"))}
    off, on = cargar(a.off), cargar(a.on)
    tot = {}
    filas = []
    for k, it in banco.items():
        if k not in off or k not in on:
            continue
        gt = Path(it["gt"]).read_text(encoding="utf-8-sig")
        d_off, d_on = inventados(off[k]["texto"], gt), inventados(on[k]["texto"], gt)
        t = tot.setdefault(it["cond"], [0, 0])
        t[0] += d_off
        t[1] += d_on
        gd = Levenshtein.distance(metricas.normalizar(gt), metricas.normalizar(on[k]["texto"])) - \
            Levenshtein.distance(metricas.normalizar(gt), metricas.normalizar(off[k]["texto"]))
        filas.append((gd, k, it))
    print("renglones inventados (antes, después) por condición:", {c: tuple(v) for c, v in tot.items()})
    if a.paneles:
        a.paneles.mkdir(parents=True, exist_ok=True)
        filas.sort(key=lambda f: f[0])
        elegidas = filas[: a.n // 2][:] + filas[-(a.n // 2):]          # las que más mejoran y las 6 que más empeoran
        sys.path.insert(0, str(RAIZ))
        from legereocr.pre import jpeg
        for gd, k, it in elegidas:
            im = cv2.imdecode(np.fromfile(it["img"], np.uint8), cv2.IMREAD_GRAYSCALE)
            rec = jpeg.aplicar(im)[0]
            h = min(im.shape[0], 700)
            panel = np.hstack([im[:h, :], rec[:h, :]])
            cv2.imencode(".png", panel)[1].tofile(str(a.paneles / f"{k}_{gd:+d}.png"))
        print("paneles:", len(elegidas))


if __name__ == "__main__":
    main()
