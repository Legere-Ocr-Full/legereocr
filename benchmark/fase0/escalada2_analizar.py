"""Compara, sobre un banco con verdad, sin / texto (pagina entera, pcb>0.07) / regiones (varias compuertas).

Uso: escalada2_analizar.py RES_SIN.json RES_TEXTO_U0.json RES_REGIONES_U0.json [TAU ...]
Entradas = salidas de escalada2_medir.py / escalada_maximo_medir.py (texto y regiones corridos con --umbral 0).
Simulacion exacta como escalada_maximo_analizar.py: la compuerta depende solo de rasgos de la pasada base
(pcb, y el solape que registra la corrida de regiones); la pagina disparada toma el resultado de la config
escalada, la otra el de `sin`. IC95 = bootstrap pareado por pagina (5000 remuestras). Ganancia = CER(sin) - CER(x).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    rd = lambda f: json.loads(Path(f).read_text(encoding="utf-8"))  # noqa: E731
    sin, tex, reg = rd(sys.argv[1]), rd(sys.argv[2]), rd(sys.argv[3])
    taus = [float(x) for x in sys.argv[4:]] or [0.2, 0.3, 0.4, 0.5]
    ids = sorted(sin)
    n = np.array([sin[i]["n"] for i in ids], float)
    d0 = np.array([sin[i]["dist"] for i in ids], float)

    def sol(i):
        r = reg.get(i) or {}
        return (r.get("sol") or 0) / max(1, r.get("nlin") or 1) if r.get("nlin") else 0.0

    def vec(fuente, dispara):
        return np.array([fuente[i]["dist"] if (dispara(i) and i in fuente) else sin[i]["dist"] for i in ids], float)

    rng = np.random.default_rng(1)
    ix = [rng.integers(0, len(ids), len(ids)) for _ in range(5000)]

    def ic(da, db):
        v = [(da[k].sum() - db[k].sum()) / n[k].sum() for k in ix]
        return np.percentile(v, [2.5, 97.5])

    pcb = {i: sin[i]["pcb"] or 0 for i in ids}
    hay = {i: (reg.get(i) or {}).get("reg_n") is not None or pcb[i] > 0 for i in ids}
    filas = [("texto pcb>0.07", vec(tex, lambda i: pcb[i] > 0.07), lambda i: pcb[i] > 0.07),
             ("regiones pcb>0.07", vec(reg, lambda i: pcb[i] > 0.07), lambda i: pcb[i] > 0.07),
             ("regiones pcb>0", vec(reg, lambda i: pcb[i] > 0), lambda i: pcb[i] > 0)]
    for t in taus:
        filas.append((f"regiones solape>={t:g}", vec(reg, lambda i, t=t: pcb[i] > 0 and sol(i) >= t),
                      lambda i, t=t: pcb[i] > 0 and sol(i) >= t))
    ref = (d0.sum() - filas[2][1].sum()) / n.sum()
    print(f"CER sin {d0.sum() / n.sum():.4f}  ({len(ids)} paginas)")
    print(f"{'config':24}{'CER':>8}{'ganancia':>10}{'IC95 vs sin':>22}{'% de pcb>0':>12}{'disparo':>9}")
    for nom, v, cond in filas:
        g = (d0.sum() - v.sum()) / n.sum()
        lo, hi = ic(v, d0)
        print(f"{nom:24}{v.sum() / n.sum():8.4f}{g:+10.4f}   [{-hi:+.4f},{-lo:+.4f}]{g / ref:12.0%}{sum(map(cond, ids)) / len(ids):9.1%}")


if __name__ == "__main__":
    main()
