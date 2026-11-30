"""H0 en bancos sin cajas por palabra: ¿cuántas palabras de la verdad salen PEGADAS (u, v -> uv) o PARTIDAS (uv -> u v)?

Sobre bolsa de palabras: un token del OCR que no está en la verdad y es la unión de dos palabras aún sin emparejar
de la verdad cuenta como pegado; dos tokens consecutivos del OCR cuya unión es una palabra aún sin emparejar,
como partido. Uso: pegadas.py gt|xfund TRABAJO.json CORRIDA.jsonl [CORPUS_FASE0]
"""
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

banco, trabajo_p, corrida_p = sys.argv[1:4]
corpus = Path(sys.argv[4]) if len(sys.argv) > 4 else None
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fase0"))
import metricas  # noqa: E402

trabajo = {t["clave"]: t for t in json.load(open(trabajo_p, encoding="utf8"))}
tot_gt = tot_ok = pegadas = partidas = 0
for ln in open(corrida_p, encoding="utf8"):
    r = json.loads(ln)
    t = trabajo.get(r["clave"])
    if t is None or "error" in r:
        continue
    if banco == "gt":
        g = " ".join(metricas.normalizar_lineas((corpus / t["gt"]).read_text(encoding="utf-8")))
        o = " ".join(metricas.normalizar_lineas(r["texto"]))
    else:
        g, o = t["gt"], r["texto"]
    G = Counter(unicodedata.normalize("NFC", g).split())
    otoks = unicodedata.normalize("NFC", o).split()
    O = Counter(otoks)
    sobrante_g = G - O
    sobrante_o = O - G
    tot_gt += sum(G.values())
    tot_ok += sum((G & O).values())
    libres = Counter(sobrante_g)
    for tok, c in sobrante_o.items():
        for _ in range(c):
            for i in range(1, len(tok)):
                u, v = tok[:i], tok[i:]
                if libres[u] > 0 and libres[v] > 0:
                    libres[u] -= 1
                    libres[v] -= 1
                    pegadas += 1
                    break
    seq = [w for w in otoks if w in sobrante_o]
    libres_g = Counter(sobrante_g)
    for a, b in zip(otoks, otoks[1:]):
        if a in sobrante_o and b in sobrante_o and libres_g[a + b] > 0:
            libres_g[a + b] -= 1
            partidas += 1
print(f"{banco}: palabras GT {tot_gt}; exactas {tot_ok} ({100*tot_ok/tot_gt:.1f}%); pegadas {pegadas} ({100*pegadas/tot_gt:.2f}% de GT); partidas {partidas} ({100*partidas/tot_gt:.2f}%)")
