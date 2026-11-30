"""Pieza 3: fusion por LINEA entre variantes ya corridas (offline): alinea lineas por caja entre configuraciones,
elige por confianza (+ voto) y re-puntua el CER global. Uso: python benchmark/selector/fusion.py"""
import json, sys, itertools, random
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from comun import *

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0.0

def sim(a, b):
    a, b = M.normalizar(a), M.normalizar(b)
    return 1 - Levenshtein.distance(a, b) / max(1, len(a), len(b))

def confiables(lineas):
    """Vista de texto plano de la libreria: sin dudosas, en orden de lectura."""
    return sorted((l for l in lineas if not l.get("dudosa")), key=lambda l: l["orden"])

def fusionar(anclaje, otros, delta=0.05, w_voto=0.0, huerfanas=None, iou_min=0.3, novedad=None):
    """anclaje/otros: listas de lineas COMPLETAS (con dudosas). Salida: texto de las confiables.
    - Cada linea confiable del anclaje se sustituye por la del otro (confiable) con mayor score si
      score_otro > score_ancla + delta (score = conf + w_voto * acuerdos con >= 0.9 de similitud).
    - huerfanas (umbral de confianza o None): lineas confiables de otros sin pareja en NINGUNA linea del
      anclaje (ni dudosa) se anaden junto a la linea del anclaje mas cercana."""
    A = confiables(anclaje)
    todas_a = list(anclaje)
    grupos = [[(0, l)] for l in A]
    usados = [set() for _ in otros]
    for ci, O in enumerate(otros, 1):
        for gi, l in enumerate(A):
            mejor, mi = 0.0, None
            for j, o in enumerate(O):
                if j in usados[ci-1] or o.get("dudosa"): continue
                v = iou(l["caja"], o["caja"])
                if v > mejor: mejor, mi = v, j
            if mi is not None and mejor >= iou_min:
                usados[ci-1].add(mi); grupos[gi].append((ci, O[mi]))
    salida = []
    texto_a = M.normalizar(" ".join(l["texto"] for l in todas_a)) if novedad is not None else ""
    for g in grupos:
        base = g[0][1]
        def score(l):
            ac = sum(1 for _, o in g if o is not l and sim(o["texto"], l["texto"]) >= 0.9) if w_voto else 0
            return l["confianza"] + w_voto * ac
        sb = score(base)
        mejor = max(g[1:], key=lambda x: score(x[1]), default=None)
        if mejor is not None and score(mejor[1]) > sb + delta and mejor[1]["texto"].strip():
            salida.append((base["caja"], mejor[1]["texto"]))
        else:
            salida.append((base["caja"], base["texto"]))
    if huerfanas is not None:
        for ci, O in enumerate(otros, 1):
            for j, o in enumerate(O):
                if o.get("dudosa") or j in usados[ci-1] or o["confianza"] < huerfanas: continue
                if sum(c.isalnum() for c in o["texto"]) < 2: continue
                if any(iou(o["caja"], l["caja"]) >= iou_min for l in todas_a): continue
                if novedad is not None and fuzz.partial_ratio(M.normalizar(o["texto"]), texto_a) >= novedad: continue
                cy = (o["caja"][1] + o["caja"][3]) / 2; cx = (o["caja"][0] + o["caja"][2]) / 2
                best, bi = 1e18, None
                for i, (c, _) in enumerate(salida):
                    ly = (c[1] + c[3]) / 2
                    d = abs(ly - cy) + (0 if c[0] <= cx <= c[2] else 0.5 * min(abs(c[0] - cx), abs(c[2] - cx)))
                    if d < best: best, bi = d, i
                if bi is None: salida.append((o["caja"], o["texto"]))
                else:
                    ly = (salida[bi][0][1] + salida[bi][0][3]) / 2
                    salida.insert(bi if cy < ly else bi + 1, (o["caja"], o["texto"]))
    return chr(10).join(t for _, t in salida)

if __name__ == "__main__":
    gt, cfgs, claves = cargar_todo()
    peso = {k: max(1, len(M.normalizar(gt[k.split("__")[0]]))) for k in claves}
    def cer_texto(k, t): return M.cer(gt[k.split("__")[0]], t)
    def glob(txts): return sum(cer_texto(k, txts[k]) * peso[k] for k in claves) / sum(peso.values())
    res = {}
    base0 = {k: chr(10).join(l["texto"] for l in confiables(cfgs["eq_vig"][k]["lineas"])) for k in claves}
    res["eq_vig"] = round(glob(base0), 4)
    combos = {"eq+maxant": ("eq_vig", ["max_ant"]), "eq+maxvig": ("eq_vig", ["max_vig"]),
              "eq+maxvig+maxant": ("eq_vig", ["max_vig", "max_ant"]), "eq+todas": ("eq_vig", ["max_vig", "max_ant", "eq_ant", "max_v6", "eq_v6"])}
    for nom, (a, os_) in combos.items():
        for delta in (0.0, 0.03, 0.08):
            for wv in (0.0, 0.1):
                for h in (None, 0.9, 0.97):
                    t = {k: fusionar(cfgs[a][k]["lineas"], [cfgs[o][k]["lineas"] for o in os_], delta, wv, h) for k in claves}
                    res[f"{nom}|d{delta}|v{wv}|h{h}"] = round(glob(t), 4)
        print(nom, min((v, k) for k, v in res.items() if k.startswith(nom)), flush=True)
    json.dump(res, open("fusion_barrido.json", "w"), indent=1)
