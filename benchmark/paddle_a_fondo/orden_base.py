"""Base comun de los experimentos de orden de lectura sobre OmniDocBench (carga, verdad de lineas, metricas).

Reusa ``orden_medir`` (misma verdad y mismas metricas que la tabla de 16a §11.2) para que las variantes sean
comparables con ella. Datos fuera del repo: carpeta local de datos (``--dir``)."""
import os
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))
import orden_medir as om  # noqa: E402
from legereocr.post.orden_red import CLASES_V3, Region  # noqa: E402
from legereocr.tipos import Linea  # noqa: E402

OMNI = RAIZ / "benchmark" / "externos" / "datos" / "omnidocbench" / "OmniDocBench.json"
DIR = Path(os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "doclaynet"))


def paginas_omni(dir_datos=DIR, omni=OMNI):
    """Paginas con lineas, regiones V3, y la verdad de lineas (rango por linea) ya calculada."""
    a = SimpleNamespace(dir=str(dir_datos), omni=str(omni))
    paginas = om.cargar(a)
    s = {p["archivo"]: p["dets"] for p in json.load(open(Path(dir_datos) / "pred_s_omni.json"))["paginas"]}
    salida = []
    for p in paginas:
        L = [Linea("", tuple(c), 1.0, []) for c in p["lineas"]]
        rango = {}
        for i, c in enumerate(p["lineas"]):
            mejor, cob = None, 0.5
            for gi, g in enumerate(p["gt"]):
                v = om.cobertura(c, g["bbox"])
                if v >= cob:
                    mejor, cob = gi, v
            if mejor is not None:
                rango[i] = (p["gt"][mejor]["orden"], (c[1] + c[3]) / 2, c[0])
        if len(rango) < 5:
            continue
        p["L"] = L
        p["rango"] = {i: k for k, i in enumerate(sorted(rango, key=lambda i: rango[i]))}
        p["ids"] = {l.caja: i for i, l in enumerate(L)}
        p["v3r"] = sorted([Region(CLASES_V3[int(x[0])], x[1], tuple(x[2:6]), x[6]) for x in p["v3"]
                           if x[1] >= 0.4 and int(x[0]) < len(CLASES_V3)], key=lambda r: r.orden)
        p["sdets"] = s.get(p["archivo"], [])
        salida.append(p)
    return salida


def ed_pagina(p, ordenadas):
    ids = [p["ids"][l.caja] for l in ordenadas if p["ids"][l.caja] in p["rango"]]
    return om.metricas(ids, p["rango"])
