"""Analiza las salidas de ``cjkdet_medir``: CER medio por variante, diferencia pareada con IC95 (bootstrap por página base) y,
con cajas verdaderas (condición sin giro), recall de cajas, líneas partidas/unidas, altura relativa y CER sin orden.

    python benchmark/idiomas/cjkdet_analizar.py BANCO.json SALIDA.jsonl [--ref tiny] [--parte prueba] [--cajas]
"""
from __future__ import annotations
import argparse, json, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def ic_pareado(dif_por_base: list[float], n=4000, seed=1):
    rng = np.random.default_rng(seed)
    d = np.asarray(dif_por_base)
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def cer_sin_orden(gt: str, hip: str) -> float:
    n = lambda t: "".join(unicodedata.normalize("NFC", t).split())
    g, h = Counter(n(gt)), Counter(n(hip))
    falta = sum((g - h).values()); sobra = sum((h - g).values())
    return max(falta, sobra) / max(1, sum(g.values()))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def cargar(ruta):
    return [json.loads(l) for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banco", type=Path); ap.add_argument("salida", type=Path, nargs="+")
    ap.add_argument("--ref", default="tiny"); ap.add_argument("--parte", default="todo"); ap.add_argument("--cajas", action="store_true")
    ap.add_argument("--conds", default=None)
    a = ap.parse_args()
    banco = {b["id"]: b for b in json.loads(a.banco.read_text(encoding="utf-8"))}
    filas = [r for s in a.salida for r in cargar(s)]
    if a.parte != "todo":
        filas = [r for r in filas if r.get("parte") == a.parte]
    if a.conds:
        filas = [r for r in filas if r["cond"] in a.conds.split(",")]
    por = defaultdict(dict)   # (cond) -> var -> id -> fila
    for r in filas:
        por[r["cond"]].setdefault(r["var"], {})[r["id"]] = r
    for cond, vs in por.items():
        print(f"\n== {cond} (parte={a.parte})")
        ref = vs.get(a.ref, {})
        print(f"{'var':22s} n    CER    zh    zh-tw  ja    dif vs {a.ref} [IC95]            t/pág  líneas/gt")
        for v, d in vs.items():
            ids = [i for i in d if i in ref] if v != a.ref else list(d)
            cs = [d[i]["cer"] for i in d]
            porIso = {iso: np.mean([d[i]["cer"] for i in d if d[i]["iso"] == iso] or [np.nan]) for iso in ("zh", "zh-tw", "ja")}
            if v != a.ref and ids:
                bases = defaultdict(list)
                for i in ids:
                    bases[d[i]["base"]].append(d[i]["cer"] - ref[i]["cer"])
                m, lo, hi = ic_pareado([np.mean(x) for x in bases.values()])
                dif = f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]{'*' if lo > 0 or hi < 0 else ' '}"
            else:
                dif = "ref"
            t = np.mean([d[i]["t"] for i in d]); nl = np.mean([d[i]["n"] / d[i]["ngt"] for i in d])
            print(f"{v:22s} {len(d):3d} {np.mean(cs):.4f} {porIso['zh']:.4f} {porIso['zh-tw']:.4f} {porIso['ja']:.4f}  {dif:34s} {t:5.2f}  {nl:.2f}")
            if a.cajas:
                rec = []; alt = []; part = unidas = 0; so = []
                for i, r in d.items():
                    gt = banco[i]["cajas"]; pr = [c for _, c in r["lin"]]
                    so.append(cer_sin_orden("".join(banco[i]["lineas"]), "".join(t for t, _ in r["lin"])))
                    for g in gt:
                        mejor = max((iou(g, p) for p in pr), default=0)
                        rec.append(mejor >= 0.5)
                        sol = [p for p in pr if iou(g, p) > 0 or min(g[2], p[2]) > max(g[0], p[0]) and min(g[3], p[3]) > max(g[1], p[1])]
                        if len(sol) > 1: part += 1
                        if sol:
                            alt.append(np.mean([(p[3] - p[1]) for p in sol]) / (g[3] - g[1]))
                    for p in pr:
                        sol = [g for g in gt if min(g[2], p[2]) > max(g[0], p[0]) and min(g[3], p[3]) > max(g[1], p[1])]
                        if len(sol) > 1: unidas += 1
                print(f"{'':22s}     recall@.5 {np.mean(rec):.3f}  GT partidas {part}  pred unidas {unidas}  alto pred/GT {np.median(alt):.2f}  CER sin orden {np.mean(so):.4f}")

if __name__ == "__main__":
    main()
