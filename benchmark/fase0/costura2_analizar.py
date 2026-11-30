"""Compara dos salidas de maxesc_medir.py (antes/despues): CER agregado, delta pareado con IC95 (bootstrap) y tiempo del detector.

    python costura2_analizar.py ANTES.json DESPUES.json
"""
from __future__ import annotations

import json
import sys

import numpy as np


def main() -> None:
    a = json.load(open(sys.argv[1], encoding="utf-8"))
    b = json.load(open(sys.argv[2], encoding="utf-8"))
    ids = sorted(set(a) & set(b))
    da = np.array([a[i]["dist"] for i in ids], float)
    db = np.array([b[i]["dist"] for i in ids], float)
    n = np.array([a[i]["n"] for i in ids], float)
    print("paginas", len(ids), "dist antes", da.sum(), "despues", db.sum(), "CER", da.sum() / n.sum(), db.sum() / n.sum())
    rng = np.random.default_rng(7)
    deltas = []
    for _ in range(4000):
        s = rng.integers(0, len(ids), len(ids))
        deltas.append(db[s].sum() / n[s].sum() - da[s].sum() / n[s].sum())
    print("delta CER", db.sum() / n.sum() - da.sum() / n.sum(), "IC95", np.percentile(deltas, [2.5, 97.5]).round(5).tolist())
    print("mejoran", int((db < da).sum()), "empeoran", int((db > da).sum()), "iguales", int((db == da).sum()))
    for campo in ("reg_det", "ms_esc", "ms"):
        va = sum((a[i].get(campo) or 0) for i in ids)
        vb = sum((b[i].get(campo) or 0) for i in ids)
        print(campo, round(va), round(vb), "cociente", round(vb / va, 3) if va else None)
    print("cambian:", [(i, int(a[i]["dist"]), int(b[i]["dist"])) for i in ids if a[i]["dist"] != b[i]["dist"]])


if __name__ == "__main__":
    main()
