r"""Paneles lado a lado (recortes ampliados): crudo | L0 | juez | techo | limpia, con el CER de cada columna, para ``--ids`` (o los que
más empeoran/mejoran del JSONL). Las imágenes salen de ``correr.py --guardar DIR``. La región es el recorte (``--lado`` px) de más tinta
de la página limpia, o ``--region x,y`` fija. Uso: python -I -X utf8 paneles.py --banco B --jsonl s.jsonl --guardar DIR --salida OUT --ids a,b"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def leer(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--guardar", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--metodos", default="crudo,l0,juez,techo")
    ap.add_argument("--lado", type=int, default=300)
    ap.add_argument("--peores", type=int, default=0, help="añade los N que más empeoran el CER de juez contra l0 y contra crudo")
    ap.add_argument("--ampliar", type=float, default=2.0)
    a = ap.parse_args()
    banco = {i["id"]: i for i in json.loads(a.banco.read_text(encoding="utf-8"))}
    cer = defaultdict(dict)
    for l in a.jsonl.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            cer[r["id"]][r["metodo"].split("@")[0]] = r["cer"]
    ids = [i for i in a.ids.split(",") if i]
    if a.peores:
        dif = sorted(((c.get("juez", 0) - min(c.get("crudo", 9), c.get("l0", 9)), i) for i, c in cer.items() if "juez" in c), reverse=True)
        ids += [i for _, i in dif[:a.peores] if i not in ids]
    a.salida.mkdir(parents=True, exist_ok=True)
    mets = a.metodos.split(",")
    for iid in ids:
        it = banco[iid]
        ref = leer(it["ref"])
        w = (255 - ref.astype(np.float32)) / 255
        h, ww = ref.shape
        best, pos = -1, (0, 0)
        for y in range(0, h - a.lado, a.lado // 2):
            for x in range(0, ww - a.lado, a.lado // 2):
                v = float(w[y:y + a.lado, x:x + a.lado].sum())
                if v > best:
                    best, pos = v, (y, x)
        y, x = pos
        cols = []
        for m in mets + ["limpia"]:
            if m == "crudo":
                im = leer(it["img"])
            elif m == "limpia":
                im = ref
            else:
                p = a.guardar / f"{iid}__{m}.png"
                if not p.exists():
                    continue
                im = leer(p)
            c = cv2.resize(im[y:y + a.lado, x:x + a.lado], None, fx=a.ampliar, fy=a.ampliar, interpolation=cv2.INTER_CUBIC)
            c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
            rotulo = m + (f"  CER {cer[iid][m]:.3f}" if m in cer[iid] else "")
            c = cv2.copyMakeBorder(c, 26, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(c, rotulo, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 160), 1, cv2.LINE_AA)
            cols.append(c)
        cv2.imencode(".png", np.hstack(cols))[1].tofile(str(a.salida / f"{iid}.png"))
        print(iid, "->", len(cols), "columnas")


if __name__ == "__main__":
    main()
