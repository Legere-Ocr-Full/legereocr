"""H2 offline: recall de tablas de V3 que se perderia con cada compuerta (S ve tabla / rejilla de lineas) y tiempo ahorrado.

    python benchmark/velocidad/h2_analizar.py recolectado.pkl
"""
import pickle
import sys
from itertools import product

import numpy as np

TABLA_V3 = 21            # CLASES_V3.index("table")
res = pickle.load(open(sys.argv[1], "rb"))
claves = sorted(res)
print("paginas", len(claves), {b: sum(1 for k in claves if res[k]["banco"] == b) for b in sorted({res[k]["banco"] for k in claves})})


def tablas_v3(r, tau):
    f = r["v3"]
    return [x for x in f if int(x[0]) == TABLA_V3 and x[1] >= tau]


def s_tabla(r, tau):
    return max([c for cl, c, _ in r["s"] if cl == "table"] + [0.0]) >= tau


def rejilla(r, nh, nv):
    g = r["rejilla"]
    return g["nh"] >= nh and g["nv"] >= nv


t_v3 = np.mean([res[k]["t_v3"] for k in claves])
t_s = np.mean([res[k]["t_s"] for k in claves])
t_rej = np.mean([res[k]["t_rej"] for k in claves])
print(f"tiempos medios (con carga): V3 {t_v3:.3f} s, S {t_s:.3f} s, rasgos de rejilla {t_rej*1000:.1f} ms")
for tau in (0.2, 0.3, 0.5):
    pos = [k for k in claves if tablas_v3(res[k], tau)]
    n_reg = sum(len(tablas_v3(res[k], tau)) for k in claves)
    print(f"\nV3 con tabla (score >= {tau}): {len(pos)} paginas, {n_reg} regiones; por banco", {b: sum(1 for k in pos if res[k]['banco'] == b) for b in sorted({res[k]['banco'] for k in claves})})
    print("  compuerta                              | corre V3 | paginas con tabla perdidas | regiones perdidas | ahorro/pag (s)")
    reglas = []
    for st in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        reglas.append((f"S-tabla>={st}", lambda r, st=st: s_tabla(r, st)))
    for nh, nv in ((1, 0), (2, 0), (3, 0), (0, 2), (2, 2), (1, 1)):
        reglas.append((f"rejilla nh>={nh} nv>={nv}", lambda r, nh=nh, nv=nv: rejilla(r, nh, nv)))
    for st, (nh, nv) in product((0.05, 0.1, 0.2), ((2, 0), (3, 0), (1, 1), (2, 2))):
        reglas.append((f"S>={st} o rejilla({nh},{nv})", lambda r, st=st, nh=nh, nv=nv: s_tabla(r, st) or rejilla(r, nh, nv)))
    for nombre, f in reglas:
        corre = [f(res[k]) for k in claves]
        perd = [k for k, c in zip(claves, corre) if not c and tablas_v3(res[k], tau)]
        reg = sum(len(tablas_v3(res[k], tau)) for k in perd)
        frac = float(np.mean(corre))
        ahorro = (1 - frac) * t_v3 - t_s - t_rej
        print(f"  {nombre:36s} | {frac*100:5.1f}%  | {len(perd):3d} / {len(pos):3d}                  | {reg:3d} / {n_reg:3d}        | {ahorro:+.3f}")
