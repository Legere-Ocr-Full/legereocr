"""Oraculo por item del GT de 172 imagenes: re-puntua los textos ya guardados (sin correr modelos).

Uso: python benchmark/techos/oraculo_gt172.py REPO_PRINCIPAL [salida.json]
"""
import json, sys, glob, os, random
from pathlib import Path
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo / "benchmark" / "fase0"))
import metricas as M

gt = {p.stem: p.read_text(encoding="utf-8") for p in (repo/"benchmark/fase0/corpus/gt").glob("gt_*.txt")}
V = repo/"benchmark/validacion/crudos-oct2026"
LEG = {  # etiqueta -> ruta (configuraciones de Legere ya corridas sobre el GT de 172)
 "L-equilibrado-tiny(vigente)": repo/"benchmark/validacion/compuerta-2026-10-18/gt_equilibrado.jsonl",
 "L-maximo-tiny(vigente)": repo/"benchmark/validacion/compuerta-2026-10-18/gt_maximo.jsonl",
 "L-equilibrado-ant": V/"comparativa/datos/legere_equilibrado.jsonl",
 "L-maximo-ant": V/"comparativa/datos/legere_maximo.jsonl",
 "L-eq-tiny-v6": V/"v6tiny/gt_equilibrado_tiny.jsonl",
 "L-max-tiny-v6": V/"v6tiny/gt_maximo_tiny.jsonl",
}
PAD = {
 "P-v5mobile": "mejor_ort", "P-v5mobile1600": "mejor_ort1600", "P-v5server": "servidor_ort",
 "P-v5server1600": "servidor_ort1600", "P-v6": "v6sinuv_ort", "P-v61600": "v6sinuv_ort1600"}
PADD = {k: V/f"comparativa/datos/resultados_paddle_{v}.jsonl" for k, v in PAD.items()}

def cargar(p):
    out = {}
    for l in Path(p).read_text(encoding="utf-8").splitlines():
        if not l.strip(): continue
        r = json.loads(l)
        id_ = r.get("id"); var = r.get("variante") or r.get("nivel")
        if r.get("config") not in (None, "legere-nivel2") and "paddle" not in str(p): pass
        out[f"{id_}__{var}"] = r.get("texto") or ""
    return out

claves = None
def micro(d, ks):
    e = sum(M.cer(gt[k.split("__")[0]], d[k]) * max(1, len(M.normalizar(gt[k.split("__")[0]]))) for k in ks)
    n = sum(max(1, len(M.normalizar(gt[k.split("__")[0]]))) for k in ks)
    return e, n
res = {}
for etiqueta, p in {**LEG, **PADD}.items():
    if Path(p).exists(): res[etiqueta] = cargar(p)
    else: print("falta", etiqueta)
claves = sorted(set.intersection(*[set(d) for d in res.values()]))
print("items comunes", len(claves))
cers = {et: {k: M.cer(gt[k.split("__")[0]], d[k]) for k in claves} for et, d in res.items()}
L = [e for e in cers if e.startswith("L-")]; P = [e for e in cers if e.startswith("P-")]
peso = {k: max(1, len(M.normalizar(gt[k.split("__")[0]]))) for k in claves}
def agg(f, ks):
    return sum(f(k) * peso[k] for k in ks) / sum(peso[k] for k in ks)
estratos = ["TODOS", "limpia", "leve", "media", "fuerte"]
def ks_de(e): return claves if e == "TODOS" else [k for k in claves if k.endswith("__" + e)]
salida = {"items": len(claves), "config": {}, "oraculo": {}}
for et in cers:
    salida["config"][et] = {e: round(agg(lambda k: cers[et][k], ks_de(e)), 4) for e in estratos}
orc = {"Legere": L, "Paddle": P, "Legere+Paddle": L + P, "L-vigentes(eq,max)": L[:2]}
for nom, grupo in orc.items():
    salida["oraculo"][nom] = {e: round(agg(lambda k: min(cers[g][k] for g in grupo), ks_de(e)), 4) for e in estratos}
# techo de referencia: la MISMA base en variante limpia, leida por la mejor config vigente
def limpia_de(k): return k.split("__")[0] + "__limpia"
for et in L[:1]:
    salida["limpia_misma_pagina"] = {e: round(agg(lambda k: cers[et][limpia_de(k)], ks_de(e)), 4) for e in estratos}
# fraccion de items donde Paddle mejor que Legere vigente
v = L[0]
salida["items_donde_algun_paddle_gana_a_equilibrado"] = sum(1 for k in claves if min(cers[p][k] for p in P) < cers[v][k] - 1e-9)
salida["items_donde_algun_legere_alt_gana_a_equilibrado"] = sum(1 for k in claves if min(cers[g][k] for g in L) < cers[v][k] - 1e-9)
json.dump(salida, open(sys.argv[2] if len(sys.argv) > 2 else "oraculo_gt172.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(salida, indent=1, ensure_ascii=False))
