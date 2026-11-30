r"""Paso 1: corre Legere (tablas=True) sobre las páginas de OmniDocBench y extrae las tablas con VARIAS variantes.

    .venv\Scripts\python.exe -I -X utf8 benchmark\tablas_pagina\correr.py --particion ajuste ^
        --variante s=s:slanet --variante l=l:slanet --variante sl=s+l:slanet --variante s_xl=s:xl
Cada ``--variante etiqueta=LEGERE_TABLAS_LAYOUT:LEGERE_TABLAS_ESTRUCTURA`` guarda su análisis en
``cache_tp/<etiqueta>/`` (gitignorada). El OCR de cada página se hace UNA vez (la primera variante es la que
queda en la página); las demás repiten solo la extracción de tablas (``s_tablas`` por variante). Las tablas de
cada variante se sustituyen en una copia de la página. Bajo ``benchmark\con_tope.py --gb 8`` y con >= 16 GB libres.
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
import analizar  # noqa: E402

CACHE = Path(os.environ.get("LEGERE_TP_CACHE") or analizar.BASE / "cache_tp")


def carpeta(etiqueta: str) -> Path:
    return CACHE / etiqueta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", action="append", required=True, help="etiqueta=layout:estructura")
    ap.add_argument("--particion", choices=["ajuste", "prueba"], required=True)
    ap.add_argument("--perfil", default="maximo")
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    variantes = []
    for v in a.variante:
        et, resto = v.split("=", 1)
        lay, est = resto.split(":", 1)
        variantes.append((et, lay, est))
    from legereocr import Legere
    from legereocr.tablas import ExtractorTablas

    lg = Legere(a.perfil)
    extractores = {}
    for et, lay, est in variantes:
        os.environ["LEGERE_TABLAS_LAYOUT"] = lay
        extractores[et] = ExtractorTablas(lg._modelos_dir, lg._perfil)
    guardado: dict[str, tuple] = {}

    def adjuntar(self, pagina, imagen):
        for et, lay, est in variantes:
            os.environ["LEGERE_TABLAS_ESTRUCTURA"] = est
            t = time.perf_counter()
            try:
                tablas = extractores[et].extraer(pagina.lineas, imagen)
            except Exception as exc:  # noqa: BLE001
                tablas = []
                print(f"  fallo {et}: {type(exc).__name__}", flush=True)
            guardado[et] = (tablas, time.perf_counter() - t)
        pagina.tablas = guardado[variantes[0][0]][0]

    lg.__class__._adjuntar_tablas = adjuntar
    for et, *_ in variantes:
        carpeta(et).mkdir(parents=True, exist_ok=True)
    tiempos: dict[str, list[float]] = {et: [] for et, *_ in variantes}
    try:
        for n in analizar.paginas_locales(a.particion):
            fs = {et: carpeta(et) / analizar.ruta_cache(n).name for et, *_ in variantes}
            if all(f.exists() for f in fs.values()):
                continue
            t0 = time.perf_counter()
            doc = lg.analizar(analizar.BASE / "images" / n, tablas=True)
            total = time.perf_counter() - t0
            pag = doc.paginas[0]
            for et, *_ in variantes:
                tablas, dt = guardado[et]
                copia = copy.copy(pag)
                copia.tablas = tablas
                with open(fs[et], "wb") as fh:
                    pickle.dump({"imagen": n, "pagina": copia, "segundos_tablas": dt,
                                 "segundos_ocr": total - sum(v[1] for v in guardado.values())}, fh)
                tiempos[et].append(dt)
    finally:
        lg.cerrar()
    for et, v in tiempos.items():
        if v:
            v = sorted(v)
            print(f"{et} {a.particion}: {len(v)} págs, tablas: mediana {v[len(v)//2]:.2f} s/pág, media {sum(v)/len(v):.2f}")


if __name__ == "__main__":
    main()
