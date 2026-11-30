"""Pieza 3b: fusion por linea con MEDOIDE (voto tipo ROVER a nivel de linea): en cada grupo de lineas alineadas por
caja se queda el texto mas parecido a los demas. Offline. Uso: python benchmark/selector/fusion_medoide.py"""
import json
from comun import *
from fusion import iou, sim, confiables

def fusionar_medoide(listas, iou_min=0.3, min_votos=3, ancla=0):
    """listas: lineas completas de cada config (la primera es el anclaje). Solo cambia la linea del anclaje si
    >= min_votos candidatos (incluida ella) y otro texto es estrictamente el medoide."""
    A = confiables(listas[ancla]); otros = [l for i, l in enumerate(listas) if i != ancla]
    grupos = [[l] for l in A]; usados = [set() for _ in otros]
    for ci, O in enumerate(otros):
        for gi, l in enumerate(A):
            mejor, mi = 0.0, None
            for j, o in enumerate(O):
                if j in usados[ci] or o.get("dudosa"): continue
                v = iou(l["caja"], o["caja"])
                if v > mejor: mejor, mi = v, j
            if mi is not None and mejor >= iou_min:
                usados[ci].add(mi); grupos[gi].append(O[mi])
    salida = []
    for g in grupos:
        if len(g) >= min_votos:
            sc = [sum(sim(a["texto"], b["texto"]) for b in g if b is not a) for a in g]
            m = max(range(len(g)), key=lambda i: (sc[i], i == 0))
            salida.append(g[m]["texto"])
        else:
            salida.append(g[0]["texto"])
    return chr(10).join(salida)

if __name__ == "__main__":
    gt, cfgs, claves = cargar_todo()
    peso = {k: max(1, len(M.normalizar(gt[k.split("__")[0]]))) for k in claves}
    glob = lambda f: sum(M.cer(gt[k.split("__")[0]], f(k)) * peso[k] for k in claves) / sum(peso.values())
    res = {"eq_vig": round(glob(lambda k: cfgs["eq_vig"][k]["texto"]), 4)}
    for nom, pool in {"eq,maxvig,maxant": ["eq_vig", "max_vig", "max_ant"], "eq,maxvig,maxant,eqant": ["eq_vig", "max_vig", "max_ant", "eq_ant"]}.items():
        for mv in (3, 4):
            if mv > len(pool): continue
            res[f"{nom}|votos{mv}"] = round(glob(lambda k: fusionar_medoide([cfgs[c][k]["lineas"] for c in pool], min_votos=mv)), 4)
    print(json.dumps(res, indent=1)); json.dump(res, open("benchmark/selector/fusion_medoide.json", "w"), indent=1)
