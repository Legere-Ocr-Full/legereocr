r"""CER por condición de uno o varios JSONL de ``medir_banco.py`` y delta pareado (bootstrap por imagen, 2000x, semilla 42).

Uso: .venv\Scripts\python.exe -I -X utf8 benchmark\restauracion\fotometria\puntuar.py --banco b.json ref=a.jsonl cand=b.jsonl ...
El primero es la referencia. CER micro por condición (suma de distancias / suma de largos GT) y global.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
import metricas  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402


def cargar(ruta, gts):
    d = {}
    for l in Path(ruta).read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r["id"] not in gts:
            continue
        gt = metricas.normalizar(gts[r["id"]])
        txt = metricas.normalizar(r.get(__import__("os").environ.get("PUNTUAR_CAMPO", "texto"), ""))
        if "error" in r:
            r["dist"], r["n"] = len(gt), max(len(gt), 1)
        else:
            r["dist"], r["n"] = Levenshtein.distance(gt, txt), max(len(gt), 1)
        d[r["id"]] = r
    return d


def micro(rs):
    return sum(r["dist"] for r in rs) / max(sum(r["n"] for r in rs), 1)


def boot(a, b, n=2000):
    rng = random.Random(42)
    idx = list(range(len(a)))
    ds = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        ds.append(micro([a[i] for i in s]) - micro([b[i] for i in s]))
    ds.sort()
    return ds[int(.025 * n)], ds[int(.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--conds", default="")
    ap.add_argument("--json", type=Path)
    ap.add_argument("metodos", nargs="+")
    a = ap.parse_args()
    banco = json.loads(a.banco.read_text(encoding="utf-8"))
    gts = {i["id"]: Path(i["gt"]).read_text(encoding="utf-8-sig") for i in banco}
    orden = []
    for i in banco:
        if i["cond"] not in orden:
            orden.append(i["cond"])
    if a.conds:
        orden = a.conds.split(",")
    mets = {m.split("=")[0]: cargar(m.split("=", 1)[1], gts) for m in a.metodos}
    nombres = list(mets)
    comun = set.intersection(*(set(m) for m in mets.values()))          # solo imágenes que todos los métodos leyeron
    mets = {n: {k: v for k, v in m.items() if k in comun} for n, m in mets.items()}
    print(f"imágenes comunes: {len(comun)}")
    print(f"{'cond':6s} " + " ".join(f"{n:>11s}" for n in nombres))
    res = {}
    for c in orden + ["TODO"]:
        fila = []
        for n in nombres:
            rs = [r for r in mets[n].values() if c == "TODO" or r["cond"] == c]
            fila.append(micro(rs) if rs else float("nan"))
        res[c] = dict(zip(nombres, fila))
        print(f"{c:6s} " + " ".join(f"{x:11.4f}" for x in fila))
    ref = nombres[0]
    for n in nombres[1:]:
        comunes = sorted(set(mets[ref]) & set(mets[n]))
        if len(comunes) > 5:
            lo, hi = boot([mets[n][k] for k in comunes], [mets[ref][k] for k in comunes])
            d = micro([mets[n][k] for k in comunes]) - micro([mets[ref][k] for k in comunes])
            seg = sum(mets[n][k].get("seg", 0) for k in comunes) / len(comunes)
            print(f"delta {n}-{ref}: {d:+.4f} IC95 [{lo:+.4f},{hi:+.4f}] n={len(comunes)} s/img={seg:.2f}")
    if a.json:
        a.json.write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
