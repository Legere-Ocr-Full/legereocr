r"""CORD (fotos reales de recibos, con verdad): crudo / l0 / juez / juezl0 sobre las paginas en que la compuerta abre. Mide CER (micro, IC95 pareado),
paginas que empeoran y «palabras fantasma» (palabras de >= 3 caracteres que el OCR escribe y no estan en la verdad: proxy de texto inventado).
Uso (bajo tope): python -I -X utf8 cord_comp.py --salida r.jsonl [--split test] [--max N]  (LEGERE_DESCARGAS = descargas publicas)"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or AQUI.parents[2])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI.parent / "fotometria"))
sys.path.insert(0, str(AQUI.parent / "deconv_calco"))
import cadenas  # noqa: E402
from legereocr.pre import deconvolucion as D, desenfoque as DS  # noqa: E402

METODOS = ["crudo", "l0", "juez", "juezl0"]


def gt_texto(g: dict) -> str:
    filas = []
    for ln in g["valid_line"]:
        ws = [w for w in ln["words"] if w["text"].strip()]
        if not ws:
            continue
        ys = min(w["quad"]["y1"] for w in ws)
        ws.sort(key=lambda w: w["quad"]["x1"])
        filas.append((ys, " ".join(w["text"] for w in ws)))
    filas.sort()
    return "\n".join(t for _, t in filas)


def recall(gt: str, ocr: str) -> tuple[int, int]:
    """(tokens de la verdad hallados en el OCR, tokens de la verdad), con multiplicidad; tokens de >= 2 caracteres."""
    from collections import Counter
    a = Counter(w for w in re.findall(r"\w+", gt.lower()) if len(w) >= 2)
    b = Counter(w for w in re.findall(r"\w+", ocr.lower()) if len(w) >= 2)
    return sum(min(v, b[k]) for k, v in a.items()), sum(a.values())


def tokens(t: str) -> list[str]:
    return [w for w in re.findall(r"\w+", t.lower()) if len(w) >= 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--split", default="cord_v2")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--metodos", default=",".join(METODOS))
    a = ap.parse_args()
    import pyarrow.parquet as pq
    cu = Path(os.environ["LEGERE_DESCARGAS"])
    ruta = sorted((cu / a.split).glob("*.parquet"))[0]
    tabla = pq.read_table(ruta)
    lector = cadenas.Lector(pre=False)
    motores = lector.legere._asegurar_motores()[:2]
    tmp = Path(tempfile.mkdtemp(prefix="cordgt_"))
    hechos = set()
    if a.salida.exists():
        hechos = {json.loads(l)["i"] for l in a.salida.read_text(encoding="utf-8").splitlines() if l.strip()}
    n = tabla.num_rows if not a.max else min(a.max, tabla.num_rows)
    with a.salida.open("a", encoding="utf-8") as fh:
        for i in range(n):
            if i in hechos:
                continue
            fila = tabla.slice(i, 1).to_pylist()[0]
            img = cv2.imdecode(np.frombuffer(fila["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            gt = gt_texto(json.loads(fila["ground_truth"]))
            gt_ruta = tmp / "gt.txt"
            gt_ruta.write_text(gt, encoding="utf-8")
            gts = set(tokens(gt))
            reg = {"i": i}
            os.environ["LEGERE_DESENFOQUE"] = "juezl0"
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            f = min(1.0, D.LADO_TRABAJO / max(g.shape))
            gt_ = g if f >= 1.0 else cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            c = D.compuerta(D.a_w(gt_), gt_)
            reg["abre"] = bool(c["abre"]) or bool(c.get("calibrada"))
            reg["abre_juez"] = bool(c["abre"])
            if reg["abre"]:
                for m in a.metodos.split(","):
                    t0 = time.perf_counter()
                    if m == "crudo":
                        out = img
                    elif m == "l0":
                        os.environ["LEGERE_DESENFOQUE"] = "l0"
                        out, _ = DS.aplicar(img)
                    else:
                        os.environ["LEGERE_DESENFOQUE"] = m
                        out, _k, _d = D.deconvolver(img, motores, modo="1")
                    dt = time.perf_counter() - t0
                    os.environ["LEGERE_DESENFOQUE"] = "0"
                    r = lector.leer(out, str(gt_ruta))
                    tk = tokens(r["texto"])
                    reg[m] = {"dist": r["dist"], "n": r["n"], "cer": r["cer"], "fantasma": sum(1 for w in tk if w not in gts), "rec": recall(gt, r["texto"]),
                              "cambio": bool(out is not img), "seg": round(dt, 2)}
            fh.write(json.dumps(reg) + "\n")
            fh.flush()
            print(i, reg["abre"], flush=True)


if __name__ == "__main__":
    main()
