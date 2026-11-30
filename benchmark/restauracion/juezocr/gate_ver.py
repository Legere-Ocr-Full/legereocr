r"""Mira antes/despues del modo ``juezl0`` en paginas REALES que dispara la compuerta (salida fuera del repo; no se versionan las imagenes).
Elige por fuente las N de mayor sigma_borde y N al azar (semilla fija) entre las que ``abre`` en el JSONL de ``gate_real.py``; corre
``deconvolver`` y guarda un panel original | despues (y el recorte ampliado de mayor cambio). Imprime SOLO numero, fuente, si cambio y tiempo.
Uso: python -I -X utf8 gate_ver.py --gate g.jsonl --salida DIR [--n 3] [--fuentes real,cord,wr,smartdoc,dln]"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or AQUI.parents[2])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "fotometria"))
os.environ["LEGERE_DESENFOQUE"] = "juezl0"
import gate_real as G  # noqa: E402
import cadenas  # noqa: E402
from legereocr.pre import deconvolucion as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--fuentes", default="real,cord,wr,smartdoc,dln")
    ap.add_argument("--indices", default="", help="solo estos indices (de una unica fuente), guardando paneles")
    a = ap.parse_args()
    filas = [json.loads(l) for l in a.gate.read_text(encoding="utf-8").splitlines() if l.strip()]
    real, cu = os.environ.get("LEGERE_CORPUS_REAL"), Path(os.environ["LEGERE_DESCARGAS"])
    gens = {"real": lambda: G.fuente_real(Path(real)), "cord": lambda: G.fuente_cord(cu),
            "wr": lambda: G.archivos(cu / "wildreceipt_verif" / "ext"), "dln": lambda: G.archivos(cu / "doclaynet" / "muestra300"),
            "smartdoc": lambda: G.archivos(cu / "smartdoc_qa" / "img")}
    rng = random.Random(7)
    lector = cadenas.Lector(pre=False)
    motores = lector.legere._asegurar_motores()[:2]
    a.salida.mkdir(parents=True, exist_ok=True)
    for fu in a.fuentes.split(","):
        ab = [r for r in filas if r["fuente"] == fu and (r.get("abre") or r.get("calibrada"))]
        if a.n == 0:                                                     # todas las que dispara la compuerta del hibrido, sin guardar imagenes
            elegidas = ab
        else:
            top = sorted(ab, key=lambda r: -r["sigma_borde"])[:a.n]
            resto = [r for r in ab if r not in top]
            elegidas = top + rng.sample(resto, min(a.n, len(resto)))
        idx = {r["i"] for r in elegidas}
        if a.indices:
            idx = {int(x) for x in a.indices.split(",")}
        for i, cargar in enumerate(gens[fu]()):
            if i not in idx:
                continue
            img = cargar()
            t0 = time.perf_counter()
            out, k, diag = D.deconvolver(img, motores, modo="1")
            dt = time.perf_counter() - t0
            cambio = out is not img
            print(fu, i, "cambio" if cambio else "intacta", diag.get("omitida"), diag.get("psf"), f"{dt:.1f}s", flush=True)
            if a.n == 0 and not a.indices:
                continue
            h = 900
            def red(x):
                return cv2.resize(x, None, fx=h / x.shape[0], fy=h / x.shape[0], interpolation=cv2.INTER_AREA)
            o3 = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            d3 = out if out.ndim == 3 else cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
            cv2.imencode(".png", np.hstack([red(o3), red(d3)]))[1].tofile(str(a.salida / f"{fu}_{i:04d}.png"))
            if cambio:
                dif = cv2.absdiff(cv2.cvtColor(o3, cv2.COLOR_BGR2GRAY), cv2.cvtColor(d3, cv2.COLOR_BGR2GRAY)).astype(np.float32)
                bl = 256
                mejor = max(((float(dif[y:y + bl, x:x + bl].mean()), y, x) for y in range(0, max(dif.shape[0] - bl, 1), bl // 2)
                             for x in range(0, max(dif.shape[1] - bl, 1), bl // 2)))
                _, y, x = mejor
                rec = np.hstack([o3[y:y + bl, x:x + bl], d3[y:y + bl, x:x + bl]])
                cv2.imencode(".png", cv2.resize(rec, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC))[1].tofile(str(a.salida / f"{fu}_{i:04d}_zoom.png"))


if __name__ == "__main__":
    main()
