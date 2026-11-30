r"""Subconjunto mínimo de recetas: dado ``oraculo.jsonl``, elige con avaricia las k recetas que, con selección por confianza
total (``sumconf``), dan el menor CER micro; también reporta el oráculo (mejor con la verdad) de ese subconjunto.

Uso: python -I -X utf8 subconjunto.py oraculo.jsonl [--k 8] [--siempre id]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oraculo", type=Path)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--siempre", default="")
    ap.add_argument("--clave", default="sumconf")
    a = ap.parse_args()
    d = defaultdict(dict)
    for l in a.oraculo.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            d[r["id"]][r["receta"]] = r
    recetas = sorted({k for v in d.values() for k in v})
    ids = [i for i in d if len(d[i]) == len(recetas)]
    n = sum(d[i]["id"]["n"] for i in ids)

    def cer(sub, orac=False):
        t = 0
        for i in ids:
            c = [d[i][k] for k in sub]
            t += (min(c, key=lambda r: r["dist"]) if orac else max(c, key=lambda r: r[a.clave]))["dist"]
        return t / n

    sub = [x for x in a.siempre.split(",") if x]
    while len(sub) < a.k:
        mejor = min((k for k in recetas if k not in sub), key=lambda k: cer(sub + [k]))
        sub.append(mejor)
        print(f"k={len(sub):2d} +{mejor:12s} seleccion={cer(sub):.4f}  oraculo={cer(sub, True):.4f}")


if __name__ == "__main__":
    main()
