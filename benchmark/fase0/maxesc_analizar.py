"""Analisis pareado (bootstrap IC95) de las salidas de maxesc_medir.py: sin contra candidata.

Uso: maxesc_analizar.py SIN.json CAND.json [--grupo]   (--grupo: remuestrea por documento = prefijo antes de '__')
Imprime CER micro de cada brazo, delta (cand - sin) con IC95, paginas disparadas, ganadas y las que empeoran.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sin", type=Path)
    ap.add_argument("cand", type=Path)
    ap.add_argument("--grupo", action="store_true")
    a = ap.parse_args()
    S = json.loads(a.sin.read_text(encoding="utf-8"))
    C = json.loads(a.cand.read_text(encoding="utf-8"))
    ids = sorted(set(S) & set(C))
    ds = np.array([S[i]["dist"] for i in ids], float)
    dc = np.array([C[i]["dist"] for i in ids], float)
    n = np.array([S[i]["n"] for i in ids], float)
    grupos = {}
    for k, i in enumerate(ids):
        grupos.setdefault(i.split("__")[0] if a.grupo else i, []).append(k)
    gl = [np.array(v) for v in grupos.values()]
    rng = np.random.default_rng(42)
    obs = (dc.sum() - ds.sum()) / n.sum()
    boot = np.empty(2000)
    for b in range(2000):
        idx = np.concatenate([gl[j] for j in rng.integers(0, len(gl), len(gl))])
        boot[b] = (dc[idx].sum() - ds[idx].sum()) / n[idx].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    esc = [i for i in ids if C[i].get("esc_int")]
    gano = [i for i in ids if C[i].get("esc_gano")]
    peor = [i for i in ids if C[i]["dist"] > S[i]["dist"]]
    mejor = [i for i in ids if C[i]["dist"] < S[i]["dist"]]
    ms_s = sum(S[i]["ms"] for i in ids)
    ms_c = sum(C[i]["ms"] for i in ids)
    print(f"paginas {len(ids)} unidades_bootstrap {len(gl)} CER sin {ds.sum()/n.sum():.4f} cand {dc.sum()/n.sum():.4f}")
    print(f"delta {obs:+.4f} IC95 [{lo:+.4f}, {hi:+.4f}] significativo={not (lo <= 0 <= hi)}")
    print(f"disparan {len(esc)} ({100*len(esc)/len(ids):.1f}%) ganaron {len(gano)} mejoran {len(mejor)} empeoran {len(peor)}")
    print(f"tiempo cand/sin {ms_c/ms_s:.3f} (corridas en serie, con carga: orientativo)")
    if peor:
        print("empeoran (dist sin->cand):", [(i, int(S[i]['dist']), int(C[i]['dist'])) for i in peor][:10])


if __name__ == "__main__":
    main()
