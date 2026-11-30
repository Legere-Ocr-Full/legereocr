"""Qué cambió una variante frente a la base (bancos públicos con bolsa de palabras): tokens ganados/perdidos
que están o no en la verdad. Uso: dif_tokens.py TRABAJO.json BASE.jsonl VARIANTE.jsonl [--ejemplos N]"""
import json, sys, unicodedata
from collections import Counter
t = {x["clave"]: x for x in json.load(open(sys.argv[1], encoding="utf8"))}
def leer(p):
    return {json.loads(l)["clave"]: json.loads(l).get("texto", "") for l in open(p, encoding="utf8")}
A, B = leer(sys.argv[2]), leer(sys.argv[3])
nej = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[4] == "--ejemplos" else 0
tot = Counter(); ej = []
por_lang = {}
for k in t:
    if k not in A or k not in B: continue
    g = Counter(unicodedata.normalize("NFC", t[k]["gt"]).split())
    a = Counter(unicodedata.normalize("NFC", A[k]).split()); b = Counter(unicodedata.normalize("NFC", B[k]).split())
    gan, per = b - a, a - b
    r = por_lang.setdefault(t[k].get("nivel", "?"), Counter())
    for w, c in gan.items():
        ok = min(c, max(g[w] - a[w], 0))
        tot["ganados_en_gt"] += ok; tot["ganados_fuera"] += c - ok; r["g"] += ok; r["m"] += c - ok
    for w, c in per.items():
        ok = min(c, max(a[w] - g[w] if False else min(a[w], g[w]) - min(b[w], g[w]), 0))
        tot["perdidos_eran_gt"] += ok; tot["perdidos_otros"] += c - ok
        if ok and len(ej) < nej: ej.append(w)
print(dict(tot))
print({k: dict(v) for k, v in por_lang.items()})
if ej: print("palabras de la verdad rotas:", ej)
