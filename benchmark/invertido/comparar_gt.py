"""Compara dos corridas de ``gt_cer.py`` con IC95 pareado (bootstrap 2000, semilla 42), por nivel y en total.

Uso: python benchmark/invertido/comparar_gt.py ANTES.json DESPUES.json
"""
from __future__ import annotations

import json
import sys

from comparar import ic95


def main() -> None:
    a = json.load(open(sys.argv[1], encoding="utf-8"))["filas"]
    d = json.load(open(sys.argv[2], encoding="utf-8"))["filas"]
    for nivel in ("limpia", "leve", "media", "fuerte", None):
        pares = [(x, y) for x, y in zip(a, d) if nivel is None or x["nivel"] == nivel]
        if not pares:
            continue
        dif = [y["cer"] - x["cer"] for x, y in pares]
        m, lo, hi = ic95(dif)
        cambian = sum(1 for v in dif if abs(v) > 1e-12)
        print(f"{nivel or 'total':7s} n={len(pares):3d} CER {sum(x['cer'] for x, _ in pares) / len(pares):.5f} -> "
              f"{sum(y['cer'] for _, y in pares) / len(pares):.5f} dif {m:+.5f} IC95 [{lo:+.5f},{hi:+.5f}] "
              f"{'SIG' if lo > 0 or hi < 0 else 'ns'} cambian {cambian}")


if __name__ == "__main__":
    main()
