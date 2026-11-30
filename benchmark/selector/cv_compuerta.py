"""Pieza 2b/4b: compuerta + regla de eleccion con validacion cruzada por documento base (5 pliegues x 10 semillas).
Se ajustan en entrenamiento: puntaje de la compuerta, fraccion de paginas que pagan la variante y margen m de la regla
'la variante gana si lee > (1+m) veces los caracteres del defecto'. Offline. AUC de cada puntaje para 'pagina donde la
variante gana > 0.01 de CER'. Uso: python benchmark/selector/cv_compuerta.py [salida.json]"""
import json, sys, random, itertools
import numpy as np
import curva as C
from comun import *

claves, cer, nch, peso, base, bases, DEF = C.claves, C.cer, C.nch, C.peso, C.base, C.bases, C.DEF
ALT = "max_ant"
G = {n: {k: g(k) for k in claves} for n, g in C.GATES.items()}
MARG = (0.0, 0.05, 0.1, 0.2)
FRAC = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)

def elegir(k, m): return ALT if nch[ALT][k] > (1 + m) * nch[DEF][k] + 0 else DEF

def cer_de(ks, gate, frac, m, ref=None):
    ref = ref or ks
    # umbral por cuantil del puntaje en el conjunto de referencia (entrenamiento)
    pts = sorted(G[gate][k] for k in ref); t = pts[min(len(pts) - 1, int(frac * len(pts)) - 1)] if frac < 1 else float("inf")
    e = w = 0.0
    for k in ks:
        s = ALT if (G[gate][k] <= t and elegir(k, m) == ALT) else DEF
        e += cer[s][k] * peso[k]; w += peso[k]
    return e / w

def auc(pos, neg):
    a = np.array(pos + neg); srt = np.sort(a)
    rk = np.array([(np.searchsorted(srt, v, "left") + np.searchsorted(srt, v, "right") + 1) / 2 for v in a])
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def main():
    out = {"alt": ALT, "defecto": round(C.cglob({k: DEF for k in claves}), 4)}
    mejores = []
    for semilla in range(10):
        rnd = random.Random(semilla); b = bases[:]; rnd.shuffle(b); fold = {x: i % 5 for i, x in enumerate(b)}
        num = den = 0.0; nd = 0.0; elegido = []
        for f in range(5):
            tr = [k for k in claves if fold[base[k]] != f]; te = [k for k in claves if fold[base[k]] == f]
            mej = min(itertools.product(G, FRAC, MARG), key=lambda p: (cer_de(tr, *p), p[1]))
            elegido.append(mej)
            pts = sorted(G[mej[0]][k] for k in tr)
            t = pts[min(len(pts) - 1, int(mej[1] * len(pts)) - 1)] if mej[1] < 1 else float("inf")
            for k in te:
                s = ALT if (G[mej[0]][k] <= t and elegir(k, mej[2]) == ALT) else DEF
                num += cer[s][k] * peso[k]; den += peso[k]; nd += (s == ALT)
        mejores.append((num / den, nd / len(claves), elegido))
    v = [m[0] for m in mejores]
    out["cv_cer"] = [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
    out["cv_fraccion_que_paga_variante"] = round(float(np.mean([m[1] for m in mejores])), 3)
    cuenta = {}
    for m in mejores:
        for e in m[2]: cuenta[str(e)] = cuenta.get(str(e), 0) + 1
    out["elecciones_en_entrenamiento"] = dict(sorted(cuenta.items(), key=lambda x: -x[1])[:8])
    # AUC de cada puntaje (menor = mas sospechosa) para: la variante gana > 0.01 de CER
    pos = [k for k in claves if cer[DEF][k] - cer[ALT][k] > 0.01]; neg = [k for k in claves if cer[DEF][k] - cer[ALT][k] <= 0.01]
    gran = [k for k in claves if cer[DEF][k] - min(cer[c][k] for c in cer) > 0.05]
    out["auc_gana>0.01"] = {n: round(auc([-G[n][k] for k in pos], [-G[n][k] for k in neg]), 3) for n in G}
    out["n_pos"] = len(pos)
    out["auc_ganancia_oraculo>0.05"] = {n: round(auc([-G[n][k] for k in gran], [-G[n][k] for k in claves if k not in gran]), 3) for n in G}
    out["n_gran"] = len(gran)
    # puntaje fijo, sin ajuste (para citar): confianza_media bajo el 20 %, margen 0
    for fr in (0.1, 0.2, 0.3):
        out[f"fijo_confianza_media_frac{fr}_m0"] = round(cer_de(claves, "confianza_media", fr, 0.0), 4)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "cv_compuerta.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
