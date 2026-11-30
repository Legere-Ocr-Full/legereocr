"""Captura por línea para el estudio de vistas sobre el banco DURO de fotometría (degradaciones puramente fotométricas).

GT de cada línea = lectura de la página LIMPIA original en la misma caja (escalada por la razón de tamaños; el banco
degrada a 0.6x). Mide, pues, cuánto daño de la degradación se recupera, sin alinear texto. Misma salida que
capturar_cord.py. Variables: LEGERE_MODELOS, LEGERE_BANCO_DURO (carpeta con banco.json), LEGERE_CORPUS_GT (opcional).

    python -I -X utf8 benchmark/vistas/capturar_duro.py --salida DIR [--conds r5,v85] [--bases gt_033,gt_034]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import vistas_lib as V  # noqa: E402
from capturar_cord import instalar_captura  # noqa: E402
from legereocr import Legere  # noqa: E402


MAX_LINEAS = 200     # paginas casi ruido puro (cientos de cajas) no aportan lineas legibles y cuestan horas


def leer_img(ruta):
    return cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True)
    ap.add_argument("--conds", default="")
    ap.add_argument("--bases", default="")
    ap.add_argument("--vistas", default="")
    ap.add_argument("--completar", action="store_true")
    a = ap.parse_args()
    banco_dir = Path(os.environ["LEGERE_BANCO_DURO"])
    corpus = Path(os.environ.get("LEGERE_CORPUS_GT") or RAIZ / "benchmark" / "fase0" / "corpus")
    banco = json.loads((banco_dir / "banco.json").read_text(encoding="utf-8"))
    conds = set(c for c in a.conds.split(",") if c)
    bases = set(c for c in a.bases.split(",") if c)
    banco = [b for b in banco if (not conds or b["cond"] in conds) and (not bases or b["base"] in bases)]
    nombres = [v for v in a.vistas.split(",") if v] or list(V.VISTAS)
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    cap = instalar_captura()
    legere = Legere()
    for b in banco:
        dest = salida / f"{b['id']}.pkl.gz"
        previo = None
        if dest.exists():
            if not a.completar:
                continue
            with gzip.open(dest, "rb") as fh:
                previo = pickle.load(fh)
            if not previo["lineas"] or all(n in previo["lineas"][0]["vistas"] for n in nombres):
                continue
        t0 = time.perf_counter()
        cap.clear()
        legere.analizar(Path(b["img"]), relaciones=False)
        reg = {"id": b["id"], "cond": b["cond"], "base": b["base"], "lineas": []}
        if previo is not None:
            img, rec = cap["img"], cap["rec"]
            cj = [ln["caja"] for ln in previo["lineas"]]
            for nom in [n for n in nombres if n not in previo["lineas"][0]["vistas"]]:
                for ln, l in zip(previo["lineas"], V.leer_vistas(rec, img, cj, [V.crear_vista(nom, img, c) for c in cj])):
                    ln["vistas"][nom] = l
            reg = previo
        elif "img" in cap and 0 < len(cap["cajas"]) <= MAX_LINEAS:
            img, cajas, rec = cap["img"], cap["cajas"], cap["rec"]
            limpia = leer_img(corpus / "imagenes" / f"{b['base']}__limpia.png")
            sy, sx = limpia.shape[0] / img.shape[0], limpia.shape[1] / img.shape[1]
            esc = np.array([sx, sy], dtype=np.float32)
            cajas_l = [c * esc for c in cajas]
            # GT: lectura de la limpia con la receta base (misma que el pipeline)
            gt = V.leer_vistas(rec, limpia, cajas_l, [V.recorte_base(limpia, c) for c in cajas_l])
            lect = {"base": V.leer_vistas(rec, img, cajas, cap["recortes"])}
            for nom in nombres:
                lect[nom] = V.leer_vistas(rec, img, cajas, [V.crear_vista(nom, img, c) for c in cajas])
            for n, c in enumerate(cajas):
                reg["lineas"].append({"caja": c, "gt": gt[n].texto, "gt_conf": gt[n].conf,
                                      "base_txt": cap["lineas"][n][0], "base_conf": cap["lineas"][n][1],
                                      "vistas": {nom: lect[nom][n] for nom in lect}})
        with gzip.open(dest, "wb", compresslevel=3) as f:
            pickle.dump(reg, f, protocol=4)
        print(f"[{b['id']}] lineas={len(reg['lineas'])} {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
