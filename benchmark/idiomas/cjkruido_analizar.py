"""Resume cjkruido_e0.jsonl: CER por variante e idioma, pareado contra la base con IC95 (bootstrap), y oráculo por página.

    python benchmark/idiomas/cjkruido_analizar.py SALIDA.jsonl [--cond fuerte] [--ref base]
"""
from __future__ import annotations
import argparse, json
from collections import defaultdict
import numpy as np


def ic_pareado(d, n=4000, semilla=1):
    rng = np.random.default_rng(semilla)
    d = np.asarray(d)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("jsonl"); ap.add_argument("--cond", default="fuerte"); ap.add_argument("--ref", default="base")
    a = ap.parse_args()
    filas = [json.loads(l) for l in open(a.jsonl, encoding="utf-8")]
    t = defaultdict(dict)       # var -> id -> fila
    for f in filas:
        if f["cond"] == a.cond:
            t[f["var"]][f["id"]] = f
    ref = t[a.ref]
    ids = sorted(ref)
    print(f"cond={a.cond} n={len(ids)} ref={a.ref}")
    for iso in ("zh", "zh-tw", "ja", "todo"):
        sel = [i for i in ids if iso == "todo" or ref[i]["iso"] == iso]
        print(f"--- {iso} (n={len(sel)})")
        for v, d in sorted(t.items()):
            if not all(i in d for i in sel):
                continue
            c = np.array([d[i]["cer"] for i in sel]); r = np.array([ref[i]["cer"] for i in sel])
            m, lo, hi = ic_pareado(c - r)
            sig = "**" if (lo > 0 or hi < 0) else ""
            print(f"{v:12s} CER {c.mean():.4f}  dif {m:+.4f} [{lo:+.4f},{hi:+.4f}] {sig} líneas {np.mean([d[i]['n'] for i in sel]):.1f}/{np.mean([d[i]['ngt'] for i in sel]):.1f}")
        # oráculo
        vs = [v for v, d in t.items() if all(i in d for i in sel)]
        orc = np.array([min(t[v][i]["cer"] for v in vs) for i in sel])
        r = np.array([ref[i]["cer"] for i in sel])
        print(f"{'ORÁCULO':12s} CER {orc.mean():.4f}  (sobre {len(vs)} variantes)  dif {orc.mean()-r.mean():+.4f}")
        gana = defaultdict(int)
        for i in sel:
            gana[min(vs, key=lambda v: (t[v][i]['cer'], v != a.ref))] += 1
        print("  mejor receta por página:", dict(sorted(gana.items(), key=lambda x: -x[1])))

if __name__ == "__main__":
    main()
