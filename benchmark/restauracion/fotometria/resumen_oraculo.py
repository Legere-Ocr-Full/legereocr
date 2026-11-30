r"""Resume ``oraculo.jsonl``: por condición, CER micro de cada receta fija, del oráculo (mejor receta por imagen, elegida con
la verdad), de la selección por confianza total (``sumconf``) y de la receta única que mejor le va a toda la familia.

Uso: python -I -X utf8 resumen_oraculo.py oraculo.jsonl [defecto.jsonl] [--banco banco.json]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def micro(rs):
    return sum(r["dist"] for r in rs) / max(sum(r["n"] for r in rs), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oraculo", type=Path)
    ap.add_argument("--solo", default="")
    a = ap.parse_args()
    por_img = defaultdict(dict)
    cond_de = {}
    for l in a.oraculo.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            por_img[r["id"]][r["receta"]] = r
            cond_de[r["id"]] = r["cond"]
    recetas = sorted({k for d in por_img.values() for k in d})
    conds = []
    for i in por_img:
        if cond_de[i] not in conds:
            conds.append(cond_de[i])
    filas = {}
    print(f"{'cond':5s} {'id':>7s} {'ORACULO':>8s} {'sumconf':>8s} {'mejorfija':>10s}  receta(s) ganadora(s) del oráculo")
    for c in conds + ["TODO"]:
        ids = [i for i in por_img if c == "TODO" or cond_de[i] == c]
        completos = [i for i in ids if len(por_img[i]) == len(recetas)]
        if not completos:
            continue
        orac, sel, ganan = [], [], defaultdict(int)
        for i in completos:
            d = por_img[i]
            mejor = min(d.values(), key=lambda r: (r["dist"], r["receta"]))
            orac.append(mejor)
            ganan[mejor["receta"]] += 1
            sel.append(max(d.values(), key=lambda r: r["sumconf"]))
        fijas = {k: micro([por_img[i][k] for i in completos]) for k in recetas}
        mk = min(fijas, key=fijas.get)
        top = ",".join(f"{k}x{v}" for k, v in sorted(ganan.items(), key=lambda kv: -kv[1])[:3])
        print(f"{c:5s} {fijas.get('id', float('nan')):7.4f} {micro(orac):8.4f} {micro(sel):8.4f} {fijas[mk]:7.4f}({mk})  {top}")
        filas[c] = dict(id=fijas.get("id"), oraculo=micro(orac), sumconf=micro(sel), fija=fijas[mk], fija_nombre=mk, n=len(completos))
    print("\nCER micro de cada receta fija en TODO:")
    ids = [i for i in por_img if len(por_img[i]) == len(recetas)]
    for k in sorted(recetas, key=lambda k: micro([por_img[i][k] for i in ids])):
        print(f"  {k:12s} {micro([por_img[i][k] for i in ids]):.4f}")
    if a.solo:
        Path(a.solo).write_text(json.dumps(filas), encoding="utf-8")


if __name__ == "__main__":
    main()
