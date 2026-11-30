"""Puntua motores OCR sobre XFUND (verdad por palabra, orden de lectura NO garantizado) -> metricas libres de orden.

  python -I benchmark/publico/puntuar_xfund.py TRABAJO.json motorA=a.jsonl motorB=b.jsonl ... [--base motorA] [--salida X.json]

Por documento, sobre palabras (texto NFC partido por blancos):
  * F1 estricto: coincidencia exacta de palabra, como bolsa (multiconjunto).
  * F1 laxo: igual, tras casefold y recortar signos de puntuacion en los bordes.
  * CER libre de orden: se emparejan primero las palabras exactas; las restantes se emparejan golosamente por
    similitud de Levenshtein (>= 0.5); distancia = edicion de los pares + longitud de las GT sin par
    (borrados) + longitud de las predichas sin par (inserciones); divisor = caracteres del GT.
Agregado micro (suma de conteos) por idioma y global. IC95 pareado por documento (bootstrap 1000x, semilla 42)
del delta (cada motor menos --base). Sin texto de documentos en la salida: solo cifras.
"""
import argparse
import json
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

BORDES = ".,;:!?¿¡()[]{}\"'«»“”‘’-–—_*/|<>"


def toks(t: str) -> list[str]:
    return unicodedata.normalize("NFC", t).split()


def laxa(w: str) -> str:
    return w.casefold().strip(BORDES)


def contar(gt: list[str], pr: list[str]) -> dict:
    out = {"n_gt": len(gt), "n_pred": len(pr), "chars_gt": sum(map(len, gt))}
    for nombre, f in (("estricto", lambda w: w), ("laxo", laxa)):
        g = Counter(x for x in map(f, gt) if x)
        p = Counter(x for x in map(f, pr) if x)
        out["tp_" + nombre] = sum((g & p).values())
        out["ng_" + nombre] = sum(g.values())
        out["np_" + nombre] = sum(p.values())
    g = Counter(gt)
    p = Counter(pr)
    com = g & p
    rg = list((g - com).elements())
    rp = list((p - com).elements())
    dist = 0
    for w in rg:
        if not rp:
            dist += len(w)
            continue
        m = process.extractOne(w, rp, scorer=Levenshtein.normalized_similarity, score_cutoff=0.5)
        if m is None:
            dist += len(w)
        else:
            dist += Levenshtein.distance(w, m[0])
            rp.pop(m[2])
    dist += sum(map(len, rp))
    out["dist"] = dist
    return out


def agregar(filas: list[dict]) -> dict:
    s = lambda k: sum(f[k] for f in filas)  # noqa: E731
    r = {}
    for nm in ("estricto", "laxo"):
        tp, ng, npd = s("tp_" + nm), s("ng_" + nm), s("np_" + nm)
        prec, rec = tp / max(1, npd), tp / max(1, ng)
        r["f1_" + nm] = round(2 * prec * rec / max(1e-9, prec + rec), 4)
        r["recall_" + nm] = round(rec, 4)
        r["precision_" + nm] = round(prec, 4)
    r["cer_libre"] = round(s("dist") / max(1, s("chars_gt")), 4)
    r["n_docs"] = len(filas)
    return r


def metrica(filas: list[dict], m: str) -> float:
    a = agregar(filas)
    return a[m]


def bootstrap(fa: dict, fb: dict, claves: list[str], m: str, n=1000, semilla=42) -> dict:
    rng = np.random.default_rng(semilla)
    obs = metrica([fa[c] for c in claves], m) - metrica([fb[c] for c in claves], m)
    idx = rng.integers(0, len(claves), size=(n, len(claves)))
    d = np.empty(n)
    for i in range(n):
        cs = [claves[j] for j in idx[i]]
        d[i] = metrica([fa[c] for c in cs], m) - metrica([fb[c] for c in cs], m)
    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    return {"delta": round(obs, 4), "ic95": [round(lo, 4), round(hi, 4)], "sig": not (lo <= 0 <= hi)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path)
    ap.add_argument("motores", nargs="+")
    ap.add_argument("--base", default=None, help="motor contra el que se reportan deltas (defecto: el primero)")
    ap.add_argument("--salida", type=Path, default=None)
    a = ap.parse_args()
    trabajo = {t["clave"]: t for t in json.loads(a.trabajo.read_text(encoding="utf-8"))}
    filas: dict[str, dict] = {}
    tiempos: dict[str, list[float]] = {}
    for spec in a.motores:
        nombre, ruta = spec.split("=", 1)
        regs = {}
        for ln in Path(ruta).read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
                regs[r["clave"]] = r
            except (json.JSONDecodeError, KeyError):
                pass
        filas[nombre] = {c: contar(trabajo[c]["palabras"] and [unicodedata.normalize("NFC", w) for w in trabajo[c]["palabras"]],
                                   toks(regs[c].get("texto", ""))) for c in trabajo if c in regs}
        tiempos[nombre] = [r["tiempo_ms"] / 1000 for r in regs.values() if "tiempo_ms" in r]
    comunes = sorted(set.intersection(*[set(f) for f in filas.values()]))
    langs = sorted({trabajo[c]["nivel"] for c in comunes})
    base = a.base or a.motores[0].split("=")[0]
    res = {"n_docs_comunes": len(comunes), "motores": {}, "deltas_vs_base": {}, "base": base}
    for nombre, f in filas.items():
        res["motores"][nombre] = {"global": agregar([f[c] for c in comunes]),
                                  **{lg: agregar([f[c] for c in comunes if trabajo[c]["nivel"] == lg]) for lg in langs},
                                  "s_por_doc_media": round(statistics.fmean(tiempos[nombre]), 2) if tiempos[nombre] else None}
    for nombre in filas:
        if nombre == base:
            continue
        res["deltas_vs_base"][nombre] = {}
        for conj in ["global", *langs]:
            cl = comunes if conj == "global" else [c for c in comunes if trabajo[c]["nivel"] == conj]
            res["deltas_vs_base"][nombre][conj] = {m: bootstrap(filas[nombre], filas[base], cl, m)
                                                   for m in ("f1_estricto", "f1_laxo", "cer_libre")}
    if a.salida:
        a.salida.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"documentos comunes: {len(comunes)}")
    for nombre, r in res["motores"].items():
        print(f"{nombre:28s} F1est {r['global']['f1_estricto']:.4f}  F1lax {r['global']['f1_laxo']:.4f}  "
              f"CERlibre {r['global']['cer_libre']:.4f}  s/doc {r['s_por_doc_media']}")
        print("   " + "  ".join(f"{lg}:{r[lg]['f1_laxo']:.3f}/{r[lg]['cer_libre']:.3f}" for lg in langs))
    for nombre, d in res["deltas_vs_base"].items():
        g = d["global"]
        print(f"delta {nombre} - {base}: F1lax {g['f1_laxo']['delta']:+.4f} {g['f1_laxo']['ic95']} "
              f"{'S' if g['f1_laxo']['sig'] else 'ns'} | CERlibre {g['cer_libre']['delta']:+.4f} {g['cer_libre']['ic95']} "
              f"{'S' if g['cer_libre']['sig'] else 'ns'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
