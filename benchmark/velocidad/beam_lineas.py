"""Beam `texto`: por linea, rasgos del greedy y si el beam la cambio (para disenar un prefiltro sin perder correcciones).

    LEGERE_MODELOS=<modelos> LEGERE_DATOS_RAIZ=<raiz con benchmark/fase0/corpus> python benchmark/velocidad/beam_lineas.py SALIDA.pkl [gt|DIR_SINTETICAS ...]

Solo guarda cifras y rasgos (sin texto). Un cambio es «aceptado» si el texto final de la linea difiere del greedy tras la guarda de
sustitucion de ``_beam_lineas``.
"""
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
os.environ["LEGERE_ARENA"] = "0"
os.environ["LEGERE_NIVEL2"] = "0"
os.environ["LEGERE_BEAM"] = "texto"
DATOS = Path(os.environ.get("LEGERE_DATOS_RAIZ") or RAIZ)
import json  # noqa: E402

from legereocr import Legere  # noqa: E402
from legereocr import api  # noqa: E402

MODELOS = os.environ["LEGERE_MODELOS"]
unig = set((Path(MODELOS) / "lm" / "es_legal_unigramas.txt").read_text(encoding="utf-8").split())
_pal = re.compile(r"[^\W\d_]+", re.UNICODE)
registro = []
banco_actual = [""]
orig = api._beam_lineas


def rasgos(linea):
    t = linea.texto or ""
    palabras = _pal.findall(t)
    oov = [p for p in palabras if p.lower() not in unig]
    m = np.asarray(getattr(linea.ctc, "probs", linea.ctc), dtype=np.float32) if linea.ctc is not None else None
    minchar = None
    if m is not None and m.ndim == 2 and m.shape[0]:
        p = m.max(1)
        a = m.argmax(1)
        emit = a != 0
        minchar = float(p[emit].min()) if emit.any() else 1.0
    return {"n_car": len(t), "n_pal": len(palabras), "n_oov": len(oov), "oov_largo": max([len(p) for p in oov], default=0),
            "conf": float(linea.confianza), "minchar": minchar, "digito": any(c.isdigit() for c in t),
            "mayus": sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t))}


def envuelta(lineas, decodificador, hotwords, umbral, *, solo_texto=False):
    pre = [(rasgos(l) if l.ctc is not None else None, l.texto) for l in lineas]
    t = time.perf_counter()
    r = orig(lineas, decodificador, hotwords, umbral, solo_texto=solo_texto)
    dt = time.perf_counter() - t
    for (f, antes), l in zip(pre, lineas):
        if f is not None:
            f["cambio"] = (l.texto != antes)
            f["banco"] = banco_actual[0]
            registro.append(f)
    registro.append({"seg_pagina_beam": dt, "banco": banco_actual[0]})
    return r


api._beam_lineas = envuelta


def imagenes(arg):
    if arg == "gt":
        corpus = DATOS / "benchmark" / "fase0" / "corpus"
        man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
        return [(f"gt_{it['id']}_{nv}", corpus / v["archivo"]) for it in man["items"] for nv, v in it["variantes"].items()]
    return [(f"{Path(arg).name}_{p.stem}", p) for p in sorted(Path(arg).glob("*.png"))]


def main():
    lg = Legere("equilibrado", dominio="es-legal", modelos_dir=MODELOS)
    for arg in sys.argv[2:]:
        for i, (nombre, ruta) in enumerate(imagenes(arg)):
            banco_actual[0] = arg if arg == "gt" else "sint:" + nombre.split("_")[1]
            lg.analizar(ruta, tablas=False)
            if (i + 1) % 25 == 0:
                pickle.dump(registro, open(sys.argv[1], "wb"))
                print(arg, i + 1, flush=True)
    pickle.dump(registro, open(sys.argv[1], "wb"))
    lg.cerrar()
    print("listo", len(registro))


main()
