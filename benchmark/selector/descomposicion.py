"""Pieza 1: descomposicion del oraculo por item (offline). Uso: python benchmark/selector/descomposicion.py [salida.json]"""
import json, sys
import numpy as np
from comun import *
gt, cfgs, claves = cargar_todo()
peso = {k: max(1, len(M.normalizar(gt[k.split("__")[0]]))) for k in claves}
cer = {c: {k: M.cer(gt[k.split("__")[0]], cfgs[c][k]["texto"] or "") for k in claves} for c in cfgs}
W = sum(peso.values())
def agg(f, ks): return sum(f(k) * peso[k] for k in ks) / max(1, sum(peso[k] for k in ks))
estr = lambda k: k.split("__")[1]
out = {"items": len(claves), "por_config": {c: round(agg(lambda k: cer[c][k], claves), 4) for c in cfgs}}
pools = {"eq+maxant": ["eq_vig", "max_ant"], "vigentes+maxant": ["eq_vig", "max_vig", "max_ant"], "las_6": list(cfgs)}
out["oraculo"] = {n: round(agg(lambda k: min(cer[c][k] for c in p), claves), 4) for n, p in pools.items()}
# por estrato: defecto, oraculo, aporte al oraculo global (en puntos de CER global)
out["estrato"] = {}
for e in ["limpia", "leve", "media", "fuerte"]:
    ks = [k for k in claves if estr(k) == e]
    d = agg(lambda k: cer["eq_vig"][k], ks); o = agg(lambda k: min(cer[c][k] for c in cfgs), ks)
    out["estrato"][e] = {"n": len(ks), "defecto": round(d, 4), "oraculo6": round(o, 4),
                         "aporte_global": round((d - o) * sum(peso[k] for k in ks) / W, 5)}
# cubos por tamano de la ganancia del oraculo (defecto - mejor) y ruido: cuanto del oraculo viene de ganancias < umbral
g = {k: cer["eq_vig"][k] - min(cer[c][k] for c in cfgs) for k in claves}
tot = sum(g[k] * peso[k] for k in claves) / W
out["ganancia_total_oraculo"] = round(tot, 5)
cub = [(0, 0.002), (0.002, 0.01), (0.01, 0.05), (0.05, 9)]
out["cubos_ganancia"] = {}
for lo, hi in cub:
    ks = [k for k in claves if lo < g[k] <= hi] if lo else [k for k in claves if g[k] <= hi]
    out["cubos_ganancia"][f"{lo}-{hi}"] = {"n": len(ks), "aporte": round(sum(g[k] * peso[k] for k in ks) / W, 5)}
# ruido de la verdad: items cuyo CER del defecto ya es alto en limpia (gt sucio): oraculo en TODAS las configs ~ igual
# por item: quien gana y por que (caracteres leidos, lineas, dudosas)
def meta(c, k):
    r = cfgs[c][k]; d = r["diagnostico"]
    return {"chars": len(M.normalizar(r["texto"] or "")), "lineas": r["n_lineas"], "dudosas": d.get("n_dudosas", 0)}
exp = {}
for alt in ["max_ant", "max_vig", "eq_ant"]:
    gana = [k for k in claves if cer["eq_vig"][k] - cer[alt][k] > 0.01]
    pierde = [k for k in claves if cer[alt][k] - cer["eq_vig"][k] > 0.01]
    def dif(ks, campo): return round(float(np.mean([meta(alt, k)[campo] - meta("eq_vig", k)[campo] for k in ks])), 2) if ks else None
    exp[alt] = {"gana_n": len(gana), "pierde_n": len(pierde),
                "gana_estratos": {e: sum(1 for k in gana if estr(k) == e) for e in ["limpia", "leve", "media", "fuerte"]},
                "pierde_estratos": {e: sum(1 for k in pierde if estr(k) == e) for e in ["limpia", "leve", "media", "fuerte"]},
                "gana_dchars": dif(gana, "chars"), "gana_dlineas": dif(gana, "lineas"), "gana_ddudosas": dif(gana, "dudosas"),
                "pierde_dchars": dif(pierde, "chars"), "pierde_dlineas": dif(pierde, "lineas"), "pierde_ddudosas": dif(pierde, "dudosas")}
out["quien_gana_vs_eq_vig"] = exp
# rasgos del diagnostico del defecto en items donde el oraculo gana mucho (>0.01) frente al resto
RAS = ["nitidez", "contraste", "ruido", "sombra", "dpi_efectivo", "alto_texto_px", "n_dudosas", "confianza_media"]
gr = [k for k in claves if g[k] > 0.01]; rs = [k for k in claves if g[k] <= 0.002]
out["rasgos_gana_vs_empata"] = {r: [round(float(np.mean([cfgs["eq_vig"][k]["diagnostico"].get(r) or 0 for k in gr])), 3),
                                   round(float(np.mean([cfgs["eq_vig"][k]["diagnostico"].get(r) or 0 for k in rs])), 3)] for r in RAS}
out["n_gana_mas_de_0.01"] = len(gr); out["n_empata_o_<=0.002"] = len(rs)
# ruido de medida: el CER por item de eq_vig sobre la variante limpia de la misma base vs lo que da el oraculo
# (mide cuanto del oraculo es seleccion sobre variacion pura): oraculo entre dos configs casi identicas
out["oraculo_eq_vig+eq_v6(casi_identicas)"] = round(agg(lambda k: min(cer["eq_vig"][k], cer["eq_v6"][k]), claves), 4)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "descomposicion.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
