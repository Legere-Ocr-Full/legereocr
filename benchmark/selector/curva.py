"""Pieza 4: compuerta calidad-costo. Solo las paginas de baja confianza del defecto pagan la variante;
dentro de la compuerta elige la config que lee MAS texto confiable. Offline, IC95 por bootstrap pareado
sobre documentos base. Uso: python benchmark/selector/curva.py [salida.json]"""
import json, sys, random
import numpy as np
from comun import *
gt, cfgs, claves = cargar_todo()
peso = {k: max(1, len(M.normalizar(gt[k.split("__")[0]]))) for k in claves}
cer = {c: {k: M.cer(gt[k.split("__")[0]], cfgs[c][k]["texto"] or "") for k in claves} for c in cfgs}
base = {k: k.split("__")[0] for k in claves}; bases = sorted(set(base.values()))
nch = {c: {k: len(M.normalizar(cfgs[c][k]["texto"] or "")) for k in claves} for c in cfgs}
DEF = "eq_vig"

def p10(k):
    L = cfgs[DEF][k]["lineas"]
    if not L: return 0.0
    cs = np.array([l["confianza"] for l in L]); w = np.array([max(1, len(l["texto"])) for l in L], float)
    o = np.argsort(cs); cw = np.cumsum(w[o]) / w.sum(); return float(cs[o][np.searchsorted(cw, 0.10)])
D = lambda k, f: cfgs[DEF][k]["diagnostico"].get(f) or 0
GATES = {  # puntaje: MENOR = mas sospechosa
    "confianza_media": lambda k: D(k, "confianza_media"),
    "conf_p10": p10,
    "menos_dudosas": lambda k: -D(k, "n_dudosas"),
    "menos_prop_baja": lambda k: -D(k, "prop_conf_baja"),
    "calibrada": lambda k: D(k, "confianza_calibrada_media"),
    "pocos_chars": lambda k: nch[DEF][k],
}
def elegir(pool, k):  # lee mas texto confiable; empate -> defecto
    return max(pool, key=lambda c: (nch[c][k], c == DEF))
def cglob(sel, ks=claves): return sum(cer[sel[k]][k] * peso[k] for k in ks) / sum(peso[k] for k in ks)
def boot(sel, n=2000, sem=1):
    rnd = random.Random(sem); porb = {b: [k for k in claves if base[k] == b] for b in bases}
    num = {b: sum((cer[sel[k]][k] - cer[DEF][k]) * peso[k] for k in porb[b]) for b in bases}
    den = {b: sum(peso[k] for k in porb[b]) for b in bases}
    v = []
    for _ in range(n):
        m = [rnd.choice(bases) for _ in bases]; v.append(sum(num[b] for b in m) / sum(den[b] for b in m))
    v.sort(); return float(np.mean(v)), v[int(0.025 * n)], v[int(0.975 * n)]
def main():
    POOLS = {"eq+maxant": [DEF, "max_ant"], "eq+maxvig+maxant": [DEF, "max_vig", "max_ant"]}
    out = {"defecto": round(cglob({k: DEF for k in claves}), 4), "curvas": {}}
    fr = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
    for pn, pool in POOLS.items():
        for gn, g in list(GATES.items()) + [("ORACULO_verdad", None)]:
            if g is None:
                ordk = sorted(claves, key=lambda k: -(cer[DEF][k] - min(cer[c][k] for c in pool)))
            else:
                ordk = sorted(claves, key=g)
            fila = []
            for f in fr:
                n = round(f * len(claves)); puerta = set(ordk[:n])
                if g is None: sel = {k: (min(pool, key=lambda c: cer[c][k]) if k in puerta else DEF) for k in claves}
                else: sel = {k: (elegir(pool, k) if k in puerta else DEF) for k in claves}
                m, lo, hi = boot(sel, 600)
                fila.append({"frac": f, "cer": round(cglob(sel), 4), "dif_vs_def": round(m, 5), "ic95": [round(lo, 5), round(hi, 5)]})
            out["curvas"][f"{pn}|{gn}"] = fila
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "curva.json", "w"), indent=1)
    for n, fila in out["curvas"].items(): print(n, [(x["frac"], x["cer"]) for x in fila if x["frac"] in (0.1, 0.2, 0.3, 0.5, 1.0)])


if __name__ == "__main__":
    main()
