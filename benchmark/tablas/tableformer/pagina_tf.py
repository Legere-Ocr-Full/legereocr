r"""H2: tablas DENTRO de la página (OmniDocBench) con la estructura de TableFormer, pareado con el defecto de Legere.

    python -I -X utf8 benchmark\tablas\tableformer\pagina_tf.py --particion prueba ^
        --variante defecto=v3:auto:slanet:1 --variante tf_fast=v3:slanet:tf_fast:1
Cada ``--variante etiqueta=layout:estructura:motor:consenso``; ``motor`` = ``slanet`` (el módulo tal cual) | ``tf_fast`` |
``tf_accurate`` (TableFormer en un proceso aparte con torch, ``TF_PYTHON``) | ``onnx`` | ``onnx_i8`` (la integracion real, sin torch:
``estructura`` = ``tableformer``, ``LEGERE_TF_MODELOS`` = carpeta de los ONNX; ``onnx_i8`` = paso en INT8); ``consenso`` = ``1``/``0`` (``LEGERE_TABLAS_CONSENSO``).
Igual que ``benchmark/tablas_pagina/correr_tp.py``: el OCR de cada página se hace UNA vez y cada variante repite solo la extracción
de tablas, así que la comparación es pareada sobre el mismo OCR. Guarda en ``cache_tp/<etiqueta>/`` (``LEGERE_TP_CACHE``); se
evalúa con ``benchmark/tablas_pagina/evaluar.py --etiqueta X --particion prueba``. Bajo ``benchmark/con_tope.py --gb 8``.
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas_pagina"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analizar  # noqa: E402
import correr_tp as correr  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", action="append", required=True)
    ap.add_argument("--particion", choices=["ajuste", "prueba"], required=True)
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    variantes = []
    for v in a.variante:
        et, resto = v.split("=", 1)
        partes = resto.split(":")
        lay, est, motor, cons = (partes + ["slanet", "1"][max(0, len(partes) - 2):])[:4] if len(partes) < 4 else partes
        variantes.append((et, lay, est, motor, cons))
    from legereocr import Legere
    from legereocr.tablas import ExtractorTablas
    from cliente_tf import EstructuraTableFormer

    lg = Legere(a.perfil)
    clientes = {}
    extractores = {}
    for et, lay, est, motor, cons in variantes:
        os.environ["LEGERE_TABLAS_LAYOUT"] = lay
        extractores[et] = ExtractorTablas(lg._modelos_dir, lg._perfil)
        if motor.startswith("tf_"):
            modo = motor[3:]
            if modo not in clientes:
                clientes[modo] = EstructuraTableFormer(modo)
            extractores[et]._estructura = clientes[modo]
    guardado: dict[str, tuple] = {}

    def adjuntar(self, pagina, imagen):
        for et, lay, est, motor, cons in variantes:
            os.environ["LEGERE_TABLAS_ESTRUCTURA"] = est
            os.environ["LEGERE_TABLAS_CONSENSO"] = cons
            os.environ["LEGERE_TF_INT8"] = "paso" if motor == "onnx_i8" else "0"      # se lee al crear la estructura (1.a vez)
            t = time.perf_counter()
            try:
                tablas = extractores[et].extraer(pagina.lineas, imagen)
            except Exception as exc:  # noqa: BLE001
                tablas = []
                print(f"  fallo {et}: {type(exc).__name__}: {str(exc)[:100]}", flush=True)
            guardado[et] = (tablas, time.perf_counter() - t)
        pagina.tablas = guardado[variantes[0][0]][0]

    lg.__class__._adjuntar_tablas = adjuntar
    for et, *_ in variantes:
        correr.carpeta(et).mkdir(parents=True, exist_ok=True)
    tiempos: dict[str, list[float]] = {et: [] for et, *_ in variantes}
    nombres = analizar.paginas_locales(a.particion)
    if a.max:
        nombres = nombres[: a.max]
    try:
        for n in nombres:
            fs = {et: correr.carpeta(et) / analizar.ruta_cache(n).name for et, *_ in variantes}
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
            print(n[:30], {et: len(guardado[et][0]) for et, *_ in variantes}, flush=True)
    finally:
        lg.cerrar()
        for c in clientes.values():
            c.cerrar()
    for et, v in tiempos.items():
        if v:
            v = sorted(v)
            print(f"{et} {a.particion}: {len(v)} págs, tablas: mediana {v[len(v)//2]:.2f} s/pág, media {sum(v)/len(v):.2f}")
    for modo, c in clientes.items():
        print(f"TF {modo}: {c.llamadas} llamadas, {c.segundos:.1f} s en el modelo")


if __name__ == "__main__":
    main()
