"""H3: subconjunto de vistas por avaricia sobre el oraculo (verdad) en AJUSTE, con la regla de fusion desplegable.

Reglas: ``mejor`` (mayor confianza, con histeresis ``delta`` sobre la base) y ``plural`` (cadena con mayor suma de
confianzas entre las lecturas). La compuerta ``umbral`` aplica la fusion solo a lineas con confianza base < umbral.

    python -I -X utf8 benchmark/vistas/subconjunto.py DIR_AJUSTE [--prueba DIR_PRUEBA] --umbral 0.95 --k 6
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analizar as A  # noqa: E402
import vistas_lib as V  # noqa: E402


def preparar(lineas, nombres):
    E, C = A.matriz(lineas, nombres)
    T = [[ln["vistas"][n].texto for n in nombres] for ln in lineas]
    ngt = np.array([len(ln["gt"]) for ln in lineas], dtype=float)
    grupos = np.array([ln["grupo"] for ln in lineas])
    return E, C, T, ngt, grupos


def errores(E, C, T, sel, regla, umbral, delta=0.0):
    """Errores por linea con la regla y el subconjunto ``sel`` (indices de columna; 0 = base)."""
    n = E.shape[0]
    e = E[:, 0].copy()
    gate = C[:, 0] < umbral
    cols = [0] + [s for s in sel if s != 0]
    if regla == "mejor":
        sub = C[:, cols]
        k = sub.argmax(axis=1)
        mejor_c = sub[np.arange(n), k]
        usar = gate & (k != 0) & (mejor_c > C[:, 0] + delta)
        e[usar] = E[np.arange(n), np.array(cols)[k]][usar]
    else:
        for i in np.nonzero(gate)[0]:
            acc = defaultdict(float)
            for c in cols:
                acc[T[i][c]] += C[i, c]
            texto = max(acc.items(), key=lambda kv: (kv[1], kv[0] == T[i][0]))[0]
            e[i] = E[i, cols[[T[i][c] for c in cols].index(texto)]]
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ajuste", nargs="+")
    ap.add_argument("--prueba", nargs="*", default=[])
    ap.add_argument("--umbral", type=float, default=0.95)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--regla", default="mejor")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--conds", default="")
    a = ap.parse_args()
    L = A.cargar(a.ajuste)
    P = A.cargar(a.prueba) if a.prueba else []
    if a.conds:
        c = set(a.conds.split(","))
        L = [l for l in L if l["cond"] in c]; P = [l for l in P if l["cond"] in c]
    nombres = ["base"] + [v for v in V.VISTAS if all(v in l["vistas"] for l in L[:3])]
    E, C, T, ngt, grupos = preparar(L, nombres)
    if P:
        Ep, Cp, Tp, ngtp, grp = preparar(P, nombres)
    sel: list[int] = []
    print(f"regla={a.regla} umbral<{a.umbral} delta={a.delta}; ajuste {len(L)} lineas, gateadas {(C[:,0] < a.umbral).mean():.1%}; CER base {E[:,0].sum()/ngt.sum():.4f}")
    for paso in range(a.k):
        mejor, mejor_e = None, errores(E, C, T, sel, a.regla, a.umbral, a.delta).sum()
        for j in range(1, len(nombres)):
            if j in sel:
                continue
            ee = errores(E, C, T, sel + [j], a.regla, a.umbral, a.delta).sum()
            if ee < mejor_e - 1e-9:
                mejor, mejor_e = j, ee
        if mejor is None:
            print("sin mas mejoras"); break
        sel.append(mejor)
        fr = (C[:, 0] < a.umbral).mean()
        linea = f"+{nombres[mejor]:12s} ajuste CER {mejor_e / ngt.sum():.4f}  costo~{1 + fr * len(sel):.2f}x(rec)"
        if P:
            ep = errores(Ep, Cp, Tp, sel, a.regla, a.umbral, a.delta)
            d, lo, hi = V.boot_pareado(ep, Ep[:, 0], ngtp, grp, B=500)
            linea += f" | prueba CER {ep.sum()/ngtp.sum():.4f} (base {Ep[:,0].sum()/ngtp.sum():.4f}) dif {d:+.4f} [{lo:+.4f},{hi:+.4f}]"
        print(linea)
    print("seleccion:", ",".join(nombres[j] for j in sel))


if __name__ == "__main__":
    main()
