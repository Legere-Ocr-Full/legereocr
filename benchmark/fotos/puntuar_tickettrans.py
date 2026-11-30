r"""Puntua el JSONL de ``medir_tickettrans.py``: media antes/despues y delta pareado con IC95 (bootstrap 2000, semilla 42).

    .venv\Scripts\python.exe -I -X utf8 benchmark\fotos\puntuar_tickettrans.py r.jsonl [--peores 3]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys

METRICAS = ["cer", "area_img", "n_img", "n_chicas", "n_super", "negro", "inventadas", "en_img_ok", "tecl", "esp_omit", "esp_sobr", "seg", "seg_tot", "de_papel", "islitas"]


def boot(d, n=2000, semilla=42):
    rng = random.Random(semilla)
    m = len(d)
    ds = sorted(statistics.fmean(d[rng.randrange(m)] for _ in range(m)) for _ in range(n))
    return ds[int(.025 * n)], ds[int(.975 * n) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--a", default="antes")
    ap.add_argument("--b", default="despues")
    ap.add_argument("--peores", type=int, default=3)
    a = ap.parse_args()
    A, B = a.a, a.b
    filas = []
    for ruta in a.jsonl:
        for linea in open(ruta, encoding="utf-8"):
            if not linea.strip():
                continue
            f = json.loads(linea)
            for _v, _m in f.items():       # costo total: escritor + documento (+ relectura si la variante la usa)
                if isinstance(_m, dict) and "seg" in _m:
                    usa_rel = any(t[:1] == "r" and t[1:].isdigit() for t in _v.split("_")[1:])
                    _m["seg_tot"] = round(_m["seg"] + _m.get("seg_doc", 0.0) + (_m.get("seg_rel", 0.0) if usa_rel else 0.0), 3)
            if A in f and B in f:
                filas.append(f)
    err = sum(1 for ruta in a.jsonl for linea in open(ruta, encoding="utf-8") if '"error"' in linea)
    print(f"imagenes: {len(filas)} (con error: {err})")
    print(f"{'metrica':12} {A[:9]:>9} {B[:9]:>9} {'delta':>9}  IC95 pareado            mejor/peor/igual")
    for k in METRICAS:
        par = [(f[A][k], f[B][k]) for f in filas if f[A].get(k) is not None and f[B].get(k) is not None]
        if not par:
            continue
        d = [b - x for x, b in par]
        lo, hi = boot(d)
        sig = "*" if (lo > 0 or hi < 0) else " "
        mej = sum(1 for v in d if v < -1e-9)
        pee = sum(1 for v in d if v > 1e-9)
        print(f"{k:12} {statistics.fmean(x for x, _ in par):9.4f} {statistics.fmean(b for _, b in par):9.4f} "
              f"{statistics.fmean(d):+9.4f}  [{lo:+.4f},{hi:+.4f}]{sig}   {mej}/{pee}/{len(d) - mej - pee}")
    for k in ("cer", "inventadas", "n_chicas", "n_super", "area_img"):
        orden = sorted(((f[B][k] - f[A][k], f["id"]) for f in filas if k in f[A]))
        print(f"{k}: mejoran {[i for v, i in orden[:a.peores] if v < 0]}  empeoran {[i for v, i in orden[::-1][:a.peores] if v > 0]}")
    print("paginas con imagen incrustada:", A, sum(1 for f in filas if f[A]["n_img"]),
          B, sum(1 for f in filas if f[B]["n_img"]))


if __name__ == "__main__":
    sys.exit(main())
