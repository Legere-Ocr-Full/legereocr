"""Vigilancia en paginas REALES (corpus SOLO LECTURA; solo conteos, nada de contenido ni nombres).

  real_conteos.py grabar --pkl PKL [--semilla 61000] [--paginas 200] [--porpdf 3]   guarda (corregida, lineas) FUERA del repo
  real_conteos.py contar --pkl PKL [--ref REF.json] [--salida J]                      casillas por estado y paginas con casillas;
                                                                                       con --ref, cuantas paginas/casillas cambian
El pickle contiene paginas reales: vive fuera del repo (carpeta temporal), jamas en el repo.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from types import SimpleNamespace as N


def grabar(pkl, semilla, paginas, porpdf):
    os.environ["LEGERE_MODELOS"]  # obligatoria: carpeta de modelos
    import pypdfium2 as pdfium
    from legereocr import Legere
    from legereocr import casillas as cas
    cap = {}
    cas.anotar_pagina = lambda pagina, imagen: cap.update(p=pagina, i=imagen)
    leg = Legere(casillas=True)
    pdfs = sorted(p for c in os.environ["CASILLAS_CORPUS_REAL"].split(os.pathsep) for p in Path(c).rglob("*.pdf"))
    rng = random.Random(semilla)
    rng.shuffle(pdfs)
    out, err = [], 0
    for ruta in pdfs:
        if len(out) >= paginas:
            break
        try:
            n = len(pdfium.PdfDocument(str(ruta)))
            for i in sorted(rng.sample(range(n), min(porpdf, n))):
                cap.clear()
                leg.analizar(ruta, paginas=slice(i, i + 1), relaciones=False)
                if "p" in cap:
                    out.append({"corr": cv2.imencode(".png", cap["i"])[1], "id": len(out), "lineas": [
                        N(caja=tuple(l.caja), texto=l.texto, palabras=[N(texto=w.texto, caja=tuple(w.caja), confianza=w.confianza)
                                                                       for w in (l.palabras or [])]) for l in cap["p"].lineas]})
        except Exception:  # noqa: BLE001
            err += 1
        print(".", end="", flush=True)
    pickle.dump(out, open(pkl, "wb"))
    print("\npaginas", len(out), "errores de lectura", err)


def contar(pkl, ref=None, salida=None, detectar=None, ajustes=None):
    os.environ["LEGERE_MODELOS"]  # obligatoria: carpeta de modelos
    import numpy as np  # noqa: F401  (los --set pueden usarlo)
    from legereocr import casillas as cas
    for k, v in (ajustes or {}).items():
        setattr(cas, k, v)
    pags = pickle.load(open(pkl, "rb"))
    for p in pags:
        if p["corr"].ndim == 1:
            p["corr"] = cv2.imdecode(p["corr"], cv2.IMREAD_UNCHANGED)
    fn = detectar or cas.detectar_casillas
    res = []
    for p in pags:
        cs = fn(p["corr"], lineas=p["lineas"])
        res.append([(tuple(round(v) for v in c.caja), c.estado, c.forma) for c in cs])
    tot = Counter(e for r in res for _, e, _ in r)
    print(f"paginas {len(res)}  con casillas {sum(1 for r in res if r)}  casillas {sum(len(r) for r in res)}  {dict(tot)}")
    if salida:
        Path(salida).write_text(json.dumps(res))
    if ref:
        R = json.loads(Path(ref).read_text())
        cambian = nuevas = perdidas = 0
        for a, b in zip(R, res):
            ka = {tuple(x[0]) for x in a}
            kb = {x[0] for x in b}
            n_, p_ = len(kb - ka), len(ka - kb)
            nuevas += n_
            perdidas += p_
            cambian += int(bool(n_ or p_))
        print(f"frente a la referencia: paginas que cambian {cambian}, casillas nuevas {nuevas}, perdidas {perdidas}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--semilla", type=int, default=61000)
    ap.add_argument("--paginas", type=int, default=200)
    ap.add_argument("--porpdf", type=int, default=3)
    ap.add_argument("--ref")
    ap.add_argument("--salida")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    if a.modo == "grabar":
        grabar(a.pkl, a.semilla, a.paginas, a.porpdf)
    else:
        contar(a.pkl, a.ref, a.salida, ajustes={k: eval(v) for k, v in (x.split('=', 1) for x in a.set)})
