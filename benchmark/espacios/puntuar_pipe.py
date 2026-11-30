"""Puntúa corridas del pipeline completo (JSONL de correr_legere_trabajo.py) contra la base, con IC95 pareado.

  puntuar_pipe.py gt|xfund|cjk TRABAJO.json BASE.jsonl VARIANTE.jsonl [CORPUS_FASE0]
gt: CER (metricas.normalizar_lineas, como el resto de las mediciones) y CER sin espacios, pareado por imagen base.
xfund/cjk: F1 de palabras estricto (bolsa) y número de palabras; cjk solo cuenta cambios.
Siempre: imágenes cambiadas y espacios netos insertados.
"""
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import nucleo_esp as ne  # noqa: E402

banco, trabajo_p, base_p, var_p = sys.argv[1:5]
corpus = Path(sys.argv[5]) if len(sys.argv) > 5 else None
sys.path.insert(0, str(ne.RAIZ / "benchmark" / "fase0"))
import metricas  # noqa: E402

trabajo = {t["clave"]: t for t in json.load(open(trabajo_p, encoding="utf8"))}


def leer(p):
    out = {}
    for ln in open(p, encoding="utf8"):
        r = json.loads(ln)
        if "error" not in r:
            out[r["clave"]] = r.get("texto", "")
    return out


A, B = leer(base_p), leer(var_p)
claves = [k for k in trabajo if k in A and k in B]
print(f"{banco}: {len(claves)} imágenes comparables")
cambiadas = sum(A[k] != B[k] for k in claves)
esp = sum(B[k].count(" ") - A[k].count(" ") for k in claves)
print(f"imágenes con texto distinto {cambiadas}; espacios netos {esp:+d}")
if banco == "gt":
    filas = []
    for k in claves:
        t = trabajo[k]
        g = " ".join(metricas.normalizar_lineas((corpus / t["gt"]).read_text(encoding="utf-8")))
        a = " ".join(metricas.normalizar_lineas(A[k]))
        b = " ".join(metricas.normalizar_lineas(B[k]))
        filas.append((t["id"], Levenshtein.distance(g, a), Levenshtein.distance(g, b),
                      Levenshtein.distance(g.replace(" ", ""), a.replace(" ", "")),
                      Levenshtein.distance(g.replace(" ", ""), b.replace(" ", "")), len(g), len(g.replace(" ", ""))))
    ids = sorted(set(f[0] for f in filas))
    def agg(col_a, col_b, col_n):
        ea = np.array([sum(f[col_a] for f in filas if f[0] == i) for i in ids], float)
        eb = np.array([sum(f[col_b] for f in filas if f[0] == i) for i in ids], float)
        n = np.array([sum(f[col_n] for f in filas if f[0] == i) for i in ids], float)
        return ne.bootstrap_razon(ea, eb, n), 100 * ea.sum() / n.sum(), 100 * eb.sum() / n.sum()
    for nombre, c in (("CER", (1, 2, 5)), ("CER sin espacios", (3, 4, 6))):
        (d, lo, hi), a, b = agg(*c)
        print(f"{nombre}: base {a:.3f} -> {b:.3f}  d {d:+.4f} pp [{lo:+.4f}, {hi:+.4f}] {'S' if lo > 0 or hi < 0 else 'ns'}")
else:
    def toks(s):
        return unicodedata.normalize("NFC", s).split()
    h = {"a": [], "b": []}
    for k in claves:
        t = trabajo[k]
        gt = Counter(t["palabras"]) if "palabras" in t else Counter(toks(t["gt"]))
        for lab, T in (("a", A[k]), ("b", B[k])):
            p = Counter(toks(T))
            h[lab].append((sum((gt & p).values()), sum(p.values()), sum(gt.values())))
    def f1(rows):
        hit = sum(r[0] for r in rows); n = sum(r[1] for r in rows); g = sum(r[2] for r in rows)
        pr, rc = hit / max(n, 1), hit / max(g, 1)
        return 100 * 2 * pr * rc / max(pr + rc, 1e-9)
    print(f"F1 palabras estricto: base {f1(h['a']):.3f} -> {f1(h['b']):.3f}")
    if banco == "xfund":
        # IC95 pareado por imagen sobre el F1 (bootstrap)
        rng = np.random.default_rng(7)
        a, b = np.array(h["a"], float), np.array(h["b"], float)
        d = []
        for _ in range(3000):
            ix = rng.integers(0, len(a), len(a))
            d.append(f1(b[ix]) - f1(a[ix]))
        print(f"delta F1 {f1(h['b']) - f1(h['a']):+.3f} pp IC95 [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
