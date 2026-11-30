r"""Rasgos por tabla de verdad para elegir entre el consenso y SLANet puro (sin usar la verdad en los rasgos).

    python benchmark\tablas_pagina\consenso_senales.py ON OFF [salida.json]
``ON`` y ``OFF`` son etiquetas ya evaluadas (``resultados/<et>_<part>.json``). Un registro por tabla de verdad:
TEDS con y sin consenso + rasgos de la pareja (SLANet, líneas) calculados SOLO con las salidas de los modelos.
"""
from __future__ import annotations

import copy
import json
import pickle
import re
import statistics as st
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ))
for r in ("benchmark/markdown", "benchmark/externos"):
    sys.path.insert(0, str(RAIZ / r))
sys.path.insert(0, str(AQUI))
import analizar  # noqa: E402
import banco  # noqa: E402
import consenso_captura as cc  # noqa: E402
import consenso_replay as cr  # noqa: E402
from consenso_rasgos import rasgos  # noqa: E402
import descomponer  # noqa: E402

from legereocr.tablas import consenso as C  # noqa: E402
from legereocr.tablas.aritmetica import anotar_tabla  # noqa: E402


def main() -> None:
    on, off = sys.argv[1], sys.argv[2]
    reg = []
    for part in ("ajuste", "prueba"):
        pt = {e: json.loads((AQUI / "resultados" / f"{e}_{part}.json").read_text(encoding="utf8"))["por_tabla"]
              for e in (on, off)}
        for n, k, caja, info in descomponer.gt_tablas(part):
            with open(cc.ruta_cap(n), "rb") as fh:
                cap = pickle.load(fh)
            with open(banco.ruta_banco(n), "rb") as fh:
                b = pickle.load(fh)
            palabras = [p for li in b["pagina"].lineas for p in li.palabras if p.texto.strip()]
            e = b["pagina"].ancho / info["width"]
            cj = tuple(v * e for v in caja)
            sl = cap["slanet"]
            mejor = max(range(len(sl)), key=lambda i: descomponer.iou(cj, sl[i].region), default=None)
            fila = dict(part=part, n=n[:10], k=k, teds_on=pt[on].get(f"{n}_[{k}]", {}).get("TEDS", 0.0),
                        teds_off=pt[off].get(f"{n}_[{k}]", {}).get("TEDS", 0.0),
                        est_on=pt[on].get(f"{n}_[{k}]", {}).get("TEDS_structure_only", 0.0),
                        est_off=pt[off].get(f"{n}_[{k}]", {}).get("TEDS_structure_only", 0.0), pareja=0)
            if mejor is not None and descomponer.iou(cj, sl[mejor].region) >= 0.1:
                fila["iou_gt"] = descomponer.iou(cj, sl[mejor].region)
                par = dict((i, tv) for tv, i in cr.parejas(sl, cap["visuales"]) if i is not None)
                if mejor in par:
                    fila["pareja"] = 1
                    fila.update(rasgos(sl[mejor], par[mejor], palabras))
            reg.append(fila)
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else AQUI / "resultados" / "consenso_rasgos.json"
    out.write_text(json.dumps(reg, indent=0), encoding="utf8")
    print(len(reg), "tablas;", sum(r["pareja"] for r in reg), "con pareja ->", out.name)


if __name__ == "__main__":
    main()
