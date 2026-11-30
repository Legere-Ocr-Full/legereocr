"""Compara dos resultados.json de evaluar.py: media, IC95 pareado (bootstrap) por fila × salida × partición.

  python -I -X utf8 benchmark/hocralto/comparar.py ANTES.json DESPUES.json [--tipo hocr] [--metricas a,b]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

METRICAS = ["valido", "iou_lineas", "iou_palabras", "f1_palabras", "seg"]


def ic(difs, n=4000, sem=7):
    if not difs:
        return None
    rnd = random.Random(sem)
    medias = sorted(sum(rnd.choice(difs) for _ in difs) / len(difs) for _ in range(n))
    return sum(difs) / len(difs), medias[int(0.025 * n)], medias[int(0.975 * n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("antes", type=Path)
    ap.add_argument("despues", type=Path)
    ap.add_argument("--tipo", default="hocr,alto")
    ap.add_argument("--metricas", default=",".join(METRICAS))
    a = ap.parse_args()
    A, D = json.loads(a.antes.read_text("utf-8")), json.loads(a.despues.read_text("utf-8"))
    for fila in ("legere", "verdad"):
        for tipo in a.tipo.split(","):
            for part in ("ajuste", "prueba", "todo"):
                for met in a.metricas.split(","):
                    pares = []
                    for pid, x in A.get(fila, {}).items():
                        y = D.get(fila, {}).get(pid)
                        if not y or (part != "todo" and x["particion"] != part):
                            continue
                        u, w = x[tipo].get(met), y[tipo].get(met)
                        if u is None or w is None:
                            continue
                        pares.append((u, w))
                    if not pares:
                        continue
                    r = ic([w - u for u, w in pares])
                    mu, mw = sum(u for u, _ in pares) / len(pares), sum(w for _, w in pares) / len(pares)
                    sig = "" if r[1] <= 0 <= r[2] else (" SIG+" if r[0] > 0 else " SIG-")
                    print(f"{fila:6s} {tipo:5s} {part:6s} {met:13s} n={len(pares):2d} {mu:.4f} -> {mw:.4f}  d={r[0]:+.4f} [{r[1]:+.4f},{r[2]:+.4f}]{sig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
