r"""Controles negativos del modo ``juez`` (que no pierda): imágenes que deben salir INTACTAS. (a) un banco con verdad (``--banco``: páginas
nítidas del corpus GT ``limpia``/``media``, o los ``lim`` de un banco fresco) y (b) ``--blancas N`` páginas en blanco con ruido y JPEG
(semilla fija; cuentan los cambios y los caracteres que el OCR lee de más).
Uso (bajo tope): python -I -X utf8 control_neg.py --metodo juez [--banco b.json --conds lim] [--blancas 56] --salida c.json"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI.parent / "fotometria"))
import cadenas  # noqa: E402
from legereocr.pre import deconvolucion as D  # noqa: E402


def blanca(i):
    rng = np.random.default_rng(555000 + i)
    papel = rng.uniform(200, 245)
    img = np.full((1980, 1530), papel, np.float32) + rng.normal(0, rng.uniform(1.5, 4.0), (1980, 1530)).astype(np.float32)
    u8 = np.clip(img, 0, 255).round().astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 91))])[1], cv2.IMREAD_GRAYSCALE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metodo", default="juez")
    ap.add_argument("--banco", type=Path)
    ap.add_argument("--conds", default="")
    ap.add_argument("--blancas", type=int, default=0)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    lector = cadenas.Lector(pre=False)
    motores = lector.legere._asegurar_motores()[:2]
    os.environ["LEGERE_DESENFOQUE"] = a.metodo
    lista = []
    if a.banco:
        for it in json.loads(a.banco.read_text(encoding="utf-8")):
            if not a.conds or it["cond"] in set(a.conds.split(",")):
                lista.append((it["id"], it["img"], it.get("gt")))
    for i in range(a.blancas):
        lista.append((f"blanca_{i:02d}", None, i))
    res = {"n": 0, "cambiadas": [], "dist_extra": 0, "seg": 0.0, "dist_gt_antes": 0, "dist_gt_despues": 0, "n_gt": 0, "chars_blanca_extra": 0}
    for iid, ruta, extra in lista:
        img = blanca(extra) if ruta is None else cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_GRAYSCALE)
        t = time.perf_counter()
        out, k, diag = D.deconvolver(img, motores, modo="1")
        res["seg"] += time.perf_counter() - t
        res["n"] += 1
        if out is not img and not np.array_equal(out, img):
            res["cambiadas"].append(iid)
            if ruta is None:
                antes, despues = lector.leer(img), lector.leer(out)
                res["chars_blanca_extra"] += max(despues["nchar"] - antes["nchar"], 0)
            elif extra:
                r0, r1 = lector.leer(img, extra), lector.leer(out, extra)
                res["dist_gt_antes"] += r0["dist"]
                res["dist_gt_despues"] += r1["dist"]
                res["n_gt"] += r0["n"]
    res["seg_medio"] = round(res["seg"] / max(res["n"], 1), 3)
    a.salida.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print({k: (v if k != "cambiadas" else len(v)) for k, v in res.items()})


if __name__ == "__main__":
    main()
