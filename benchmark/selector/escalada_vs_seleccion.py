"""Pieza 5: la escalada selectiva EXISTENTE (LEGERE_ESCALAR: si prop_conf_baja > umbral repite la pagina con det_server y
REEMPLAZA siempre) frente a la misma compuerta con ELECCION entre el defecto y la variante (sin verdad). Offline, sobre las
corridas guardadas (variante = perfil maximo con det_server). Base tiny: el umbral 0.07 no estaba medido con ella.
Uso: python benchmark/selector/escalada_vs_seleccion.py [salida.json]"""
import json, sys, random
import numpy as np
from comun import *
import curva as C
claves, cer, nch, peso, base, bases, DEF = C.claves, C.cer, C.nch, C.peso, C.base, C.bases, C.DEF
ALT = "max_ant"
cfgs = C.cfgs
pcb = {k: cfgs[DEF][k]["diagnostico"].get("prop_conf_baja") or 0.0 for k in claves}
def nbuenas(c, k): return sum(1 for l in cfgs[c][k]["lineas"] if not l.get("dudosa"))
def cmed(c, k): return cfgs[c][k]["diagnostico"].get("confianza_media") or 0.0
REGLAS = {
    "reemplaza_siempre(actual)": lambda k: ALT,
    "gana_nivel2(+lineas buenas, luego conf)": lambda k: ALT if (nbuenas(ALT, k), cmed(ALT, k)) > (nbuenas(DEF, k), cmed(DEF, k)) else DEF,
    "mas_texto": lambda k: ALT if nch[ALT][k] > nch[DEF][k] else DEF,
    "mas_texto+5%": lambda k: ALT if nch[ALT][k] > 1.05 * nch[DEF][k] else DEF,
    "mayor_conf_media": lambda k: ALT if cmed(ALT, k) > cmed(DEF, k) else DEF,
    "menor_prop_baja": lambda k: ALT if (cfgs[ALT][k]["diagnostico"].get("prop_conf_baja") or 0) < pcb[k] else DEF,
}
def boot(sel, n=2000):
    rnd = random.Random(3); porb = {b: [k for k in claves if base[k] == b] for b in bases}
    num = {b: sum((cer[sel[k]][k] - cer[DEF][k]) * peso[k] for k in porb[b]) for b in bases}
    den = {b: sum(peso[k] for k in porb[b]) for b in bases}
    v = sorted(sum(num[b] for b in m) / sum(den[b] for b in m) for m in ([rnd.choice(bases) for _ in bases] for _ in range(n)))
    return round(v[int(.025 * n)], 5), round(v[int(.975 * n)], 5)
out = {"defecto": round(C.cglob({k: DEF for k in claves}), 4), "variante_sola": round(C.cglob({k: ALT for k in claves}), 4)}
for um in (0.0, 0.03, 0.05, 0.07, 0.1, 0.15, 0.25):
    puerta = [k for k in claves if pcb[k] > um]
    fila = {"n_paginas_gated": len(puerta), "frac": round(len(puerta) / len(claves), 3)}
    for n, r in REGLAS.items():
        sel = {k: (r(k) if k in puerta else DEF) for k in claves}
        fila[n] = [round(C.cglob(sel), 4), boot(sel, 600)]
    out[f"umbral_prop_conf_baja>{um}"] = fila
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "escalada_vs_seleccion.json", "w"), indent=1)
print(json.dumps(out, indent=1))
