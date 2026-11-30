"""Variantes de orden de lectura medidas OFFLINE sobre OmniDocBench (ED) y el corpus GT (CER) con las mismas funciones.

Cada variante es ``f(lineas, regiones_v3, ancho, alto) -> lineas ordenadas``; ``regiones_v3`` son las de
PP-DocLayoutV3 de la pagina (la variante decide si las usa; el costo de la red se contabiliza aparte con
``usa_red(variante, lineas)``).

Fases:
  omni   ED y concordancia sobre OmniDocBench (misma verdad que 16a §11.2) por variante.
  gt     CER micro del corpus GT de la compuerta (texto = lineas confiables reordenadas + fusionar) por variante;
         lee la captura de ``orden_captura_gt.py``.

Uso: python -I benchmark/paddle_a_fondo/orden_variantes.py omni|gt [--captura JSONL]"""
import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parents[1]))

from legereocr.post import fusionar  # noqa: E402
from legereocr.post import orden as O  # noqa: E402
from legereocr.post import orden_red as R  # noqa: E402
from legereocr.post.orden_red import Region  # noqa: E402
from legereocr.tipos import Linea  # noqa: E402

VARIANTES: dict = {}
USA_RED: dict = {}


def variante(nombre, usa_red=True):
    def deco(f):
        VARIANTES[nombre] = f
        USA_RED[nombre] = usa_red
        return f
    return deco


@variante("heuristica", usa_red=False)
def _heur(L, regs, w, h):
    return O.ordenar(L, w, h)


@variante("heuristica_previa", usa_red=False)
def _heur_previa(L, regs, w, h):
    """El XY-cut de antes de oct-18 (alineacion de borde 0.7), para el A/B de la tabla."""
    ant = O._FRACCION_BORDE
    O._FRACCION_BORDE = 0.7
    try:
        return O.ordenar(L, w, h)
    finally:
        O._FRACCION_BORDE = ant


@variante("v3")
def _v3(L, regs, w, h):
    return R.ordenar_por_regiones(L, regs, w, h)


@variante("auto")
def _auto(L, regs, w, h):
    """Guarda: la red manda solo si ella misma confirma columnas (corre la red siempre)."""
    return R.ordenar_auto(L, regs, w, h)


@variante("auto_pre")
def _auto_pre(L, regs, w, h):
    """Preselector barato + guarda: la red solo corre donde hay indicios de columnas."""
    if not R.merece_red(L):
        return O.ordenar(L, w, h)
    return R.ordenar_auto(L, regs, w, h)


def corre_red(nombre, L):
    """¿Esta variante habria ejecutado la red en esta pagina?"""
    if nombre == "auto_pre":
        return R.merece_red(L)
    return USA_RED[nombre]


def usa_orden_red(nombre, L, regs):
    if nombre == "v3":
        return True
    if nombre == "auto":
        return R.hay_columnas(L, regs)
    if nombre == "auto_pre":
        return R.merece_red(L) and R.hay_columnas(L, regs)
    return False


# --------------------------------------------------------------- GT
def _cer_micro(pares):
    from rapidfuzz.distance import Levenshtein
    d = sum(Levenshtein.distance(a, b) for a, b in pares)
    n = sum(len(a) for a, _ in pares)
    return d / max(n, 1)


def _plano(texto):
    import unicodedata
    import re
    t = unicodedata.normalize("NFC", texto).replace("\r\n", "\n").replace("\r", "\n")
    return " ".join(re.sub(r"[^\S\n]+", " ", l).strip() for l in t.split("\n") if l.strip())


def medir_gt(captura, nombres, excluir_bases=()):
    corpus = Path(AQUI.parents[1]) / "benchmark" / "fase0" / "corpus"
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    gt = {it["id"]: _plano((corpus / it["gt"]).read_text(encoding="utf-8")) for it in manifest["items"]}
    pares = {n: {} for n in list(nombres) + ["_producto"]}
    for linea in open(captura, encoding="utf-8"):
        r = json.loads(linea)
        if not r["llamadas"]:
            continue
        # la llamada cuyo texto reproduce el del producto (el escalafon puede llamar mas de una vez)
        elegido = None
        for c in r["llamadas"]:
            L = [Linea(t, tuple(cj), cf, []) for t, cf, cj in c["lineas"]]
            regs = [Region(a, b, tuple(cc), d) for a, b, cc, d in c["regiones"]]
            txt = "\n".join(l.texto for l in fusionar(O.ordenar(L, c["ancho"], c["alto"])) if l.texto)
            if _plano(txt) == _plano(r["texto"]):
                elegido = (L, regs, c)
                break
        if elegido is None:
            c = r["llamadas"][-1]
            elegido = ([Linea(t, tuple(cj), cf, []) for t, cf, cj in c["lineas"]],
                       [Region(a, b, tuple(cc), d) for a, b, cc, d in c["regiones"]], c)
        L, regs, c = elegido
        pares["_producto"][(r["id"], r["variante"])] = (gt[r["id"]], _plano(r["texto"]), r["fuente"], len(L), 0, False, False)
        for n in nombres:
            ordenadas = VARIANTES[n](L, regs, c["ancho"], c["alto"])
            txt = "\n".join(l.texto for l in fusionar(ordenadas) if l.texto)
            pares[n][(r["id"], r["variante"])] = (gt[r["id"]], _plano(txt), r["fuente"], len(L), c["t_red_ms"],
                                                  corre_red(n, L), usa_orden_red(n, L, regs))
    return pares


def resumen_gt(pares):
    out = {}
    for n, d in pares.items():
        v = list(d.values())
        fila = {"n": len(v), "cer": _cer_micro([(a, b) for a, b, *_ in v])}
        for fuente in sorted({x[2] for x in v}):
            fila[fuente] = _cer_micro([(a, b) for a, b, f, *_ in v if f == fuente])
        for var in ("limpia", "leve", "media", "fuerte"):
            s = [(a, b) for (i, vv), (a, b, *_) in d.items() if vv == var]
            if s:
                fila[var] = _cer_micro(s)
        if n != "_producto":
            fila["red_corre_%"] = round(100 * sum(1 for x in v if x[5]) / len(v), 1)
            fila["orden_red_%"] = round(100 * sum(1 for x in v if x[6]) / len(v), 1)
            fila["t_red_s_por_pag"] = round(sum(x[4] for x in v if x[5]) / len(v) / 1000, 3)
        out[n] = fila
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fase", choices=["omni", "gt"])
    ap.add_argument("--captura", default=os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "orden_exp", "gt_captura.jsonl"))
    ap.add_argument("--variantes", default="")
    a = ap.parse_args()
    nombres = [n for n in (a.variantes.split(",") if a.variantes else VARIANTES) if n]
    if a.fase == "gt":
        res = resumen_gt(medir_gt(a.captura, nombres))
        for n, f in res.items():
            print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()})
        return
    from orden_base import paginas_omni, ed_pagina
    P = paginas_omni()
    acum = {n: [] for n in nombres}
    for p in P:
        for n in nombres:
            m = ed_pagina(p, VARIANTES[n](p["L"], p["v3r"], p["ancho"], p["alto"]))
            if m:
                acum[n].append((p["origen"], *m))
    rng = np.random.default_rng(42)
    base = {"heuristica_previa": None, "heuristica": None, "v3": None}
    for n, lst in acum.items():
        print(n, "ED %.3f conc %.3f" % (np.mean([x[1] for x in lst]), np.mean([x[2] for x in lst])),
              {o: round(float(np.mean([x[1] for x in lst if x[0] == o])), 3) for o in sorted({x[0] for x in lst})})
    for ref in base:
        if ref not in acum:
            continue
        r = np.array([x[1] for x in acum[ref]])
        for n, lst in acum.items():
            if n == ref:
                continue
            d = np.array([x[1] for x in lst]) - r
            idx = rng.integers(0, len(d), (2000, len(d)))
            ic = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            print("  delta ED %s - %s: %+.3f IC95 [%+.3f, %+.3f]" % (n, ref, d.mean(), ic[0], ic[1]))


if __name__ == "__main__":
    main()
