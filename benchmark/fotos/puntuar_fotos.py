r"""Puntúa CER por banco de Legere y Paddle (JSONL de ``medir_legere_banco.py`` y ``medir_paddle_fotos.py``).

Uso: .venv\Scripts\python.exe -I -X utf8 benchmark\fotos\puntuar_fotos.py --banco b.json --legere l.jsonl \
        --paddle uvdoc=p_uvdoc.jsonl sin=p_sin.jsonl [--plana-paddle p_plana.jsonl] [--salida r.json]
Imprime CER micro/medio por banco y s/pág (mediana y media); IC95 del delta pareado Legere-Paddle por bootstrap de imágenes.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
import metricas  # noqa: E402


def leer(p):
    d = {}
    for l in Path(p).read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            d.setdefault((r["id"], r.get("variante", "")), r)      # primera lectura completa
    return d


def cer_img(gt, txt):
    return metricas.cer(gt, txt)


def boot(a, b, n=2000):
    rng = random.Random(42)
    idx = list(range(len(a)))
    ds = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        ds.append(statistics.fmean(a[i] for i in s) - statistics.fmean(b[i] for i in s))
    ds.sort()
    return ds[int(.025 * n)], ds[int(.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--legere", required=True)
    ap.add_argument("--paddle", nargs="+", required=True)
    ap.add_argument("--plana-paddle")
    ap.add_argument("--salida")
    a = ap.parse_args()
    banco = {i["id"]: i for i in json.loads(Path(a.banco).read_text(encoding="utf-8"))}
    cols = {}
    L = leer(a.legere)
    for var in ("nada", "defecto"):
        cols[f"legere_{var}"] = {i: (cer_img(banco[i]["gt"], r["texto"]), r["seg"]) for (i, v), r in L.items() if v == var}
    for kv in a.paddle:
        nombre, ruta = kv.split("=")
        cols[f"paddle_{nombre}"] = {i: (cer_img(banco[i]["gt"], r["texto"]), r["seg"])
                                    for (i, _), r in leer(ruta).items() if "texto" in r}
    res = {}
    print(f"{'banco':9s} {'sistema':16s} {'n':>3s} {'CER medio':>9s} {'s/pag med':>9s} {'s/pag mediana':>13s}")
    for bk in ("uvdoc", "smartdoc", "cord"):
        ids = [i for i in banco if banco[i]["banco"] == bk]
        comunes = [i for i in ids if all(i in c for c in cols.values())]
        for nom, c in cols.items():
            v = [c[i] for i in comunes]
            if not v:
                continue
            res[(bk, nom)] = [x[0] for x in v]
            print(f"{bk:9s} {nom:16s} {len(v):3d} {statistics.fmean(x[0] for x in v):9.4f} "
                  f"{statistics.fmean(x[1] for x in v):9.2f} {statistics.median(x[1] for x in v):13.2f}")
        for p in [k for k in cols if k.startswith("paddle_")]:
            if (bk, "legere_defecto") in res and (bk, p) in res:
                lo, hi = boot(res[(bk, "legere_defecto")], res[(bk, p)])
                d = statistics.fmean(res[(bk, "legere_defecto")]) - statistics.fmean(res[(bk, p)])
                print(f"   delta legere_defecto - {p}: {d:+.4f} IC95 [{lo:+.4f}, {hi:+.4f}] (n={len(comunes)})")
    if a.plana_paddle:
        P = leer(a.plana_paddle)
        v = [(i, cer_img(r["texto"], L[(i, "defecto")]["texto"])) for (i, _), r in P.items() if (i, "defecto") in L]
        print("uvdoc: acuerdo Legere-plana vs Paddle-plana (CER de una contra la otra) n=", len(v))
    if a.salida:
        Path(a.salida).write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in res.items()}), encoding="utf-8")


if __name__ == "__main__":
    main()
