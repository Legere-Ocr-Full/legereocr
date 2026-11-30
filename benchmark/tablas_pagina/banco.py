r"""Banco intermedio para iterar variantes de tablas SIN repetir OCR ni la red de layout.

    # una vez (pesado, bajo con_tope): guarda por página el OCR, la imagen corregida y las regiones de tabla de V3
    python benchmark\tablas_pagina\banco.py preparar --particion ajuste
    # por variante (el código y las variables LEGERE_* del entorno son la variante): re-extrae tablas y guarda
    # el mismo formato que correr_tp.py, para puntuarlo con evaluar.py --etiqueta X
    python benchmark\tablas_pagina\banco.py correr --etiqueta X --particion ajuste

Variables: LEGERE_TP_BANCO (carpeta del banco, defecto cache_tp/../banco_tp), LEGERE_TP_CACHE (salida de ``correr``).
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

BANCO = Path(os.environ.get("LEGERE_TP_BANCO") or analizar.BASE / "banco_tp")


def ruta_banco(n: str) -> Path:
    return BANCO / analizar.ruta_cache(n).name


def preparar(particion: str, perfil: str) -> None:
    os.environ.setdefault("LEGERE_ARENA", "0")
    from legereocr import Legere
    from legereocr.tablas import UMBRAL_PROVISIONAL, UMBRAL_REGION_DEFECTO, ExtractorTablas

    BANCO.mkdir(parents=True, exist_ok=True)
    lg = Legere(perfil)
    ext = ExtractorTablas(lg._modelos_dir, lg._perfil)
    umbral = min(UMBRAL_REGION_DEFECTO, UMBRAL_PROVISIONAL)
    guardado = {}

    def adjuntar(self, pagina, imagen):
        guardado["x"] = (pagina, imagen, ext._detector_tablas.regiones_tabla(imagen, umbral))
        pagina.tablas = []

    lg.__class__._adjuntar_tablas = adjuntar
    try:
        for n in analizar.paginas_locales(particion):
            if ruta_banco(n).exists():
                continue
            lg.analizar(analizar.BASE / "images" / n, tablas=True)
            pagina, imagen, regiones = guardado.pop("x")
            with open(ruta_banco(n), "wb") as fh:
                pickle.dump({"imagen": n, "pagina": pagina, "img": imagen, "regiones": regiones}, fh)
    finally:
        lg.cerrar()


def correr(etiqueta: str, particion: str, perfil: str) -> None:
    os.environ.setdefault("LEGERE_ARENA", "0")
    from legereocr import Legere
    from legereocr.tablas import ExtractorTablas
    import correr_tp

    lg = Legere(perfil)
    ext = ExtractorTablas(lg._modelos_dir, lg._perfil)
    sal = correr_tp.carpeta(etiqueta)
    sal.mkdir(parents=True, exist_ok=True)
    try:
        for n in analizar.paginas_locales(particion):
            with open(ruta_banco(n), "rb") as fh:
                b = pickle.load(fh)
            regiones = b["regiones"]
            ext._detector_tablas = type("R", (), {"regiones_tabla": staticmethod(lambda img, u, r=regiones: [
                copy.copy(x) for x in r])})()
            t = time.perf_counter()
            try:
                tablas = ext.extraer(b["pagina"].lineas, b["img"])
            except Exception as exc:  # noqa: BLE001
                print(f"  fallo {n[:20]}: {type(exc).__name__}: {exc}", flush=True)
                tablas = []
            dt = time.perf_counter() - t
            copia = copy.copy(b["pagina"])
            copia.tablas = tablas
            with open(sal / analizar.ruta_cache(n).name, "wb") as fh:
                pickle.dump({"imagen": n, "pagina": copia, "segundos_tablas": dt, "segundos_ocr": 0.0}, fh)
    finally:
        lg.cerrar()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("accion", choices=["preparar", "correr"])
    ap.add_argument("--particion", choices=["ajuste", "prueba"], required=True)
    ap.add_argument("--etiqueta")
    ap.add_argument("--perfil", default="maximo")
    a = ap.parse_args()
    if a.accion == "preparar":
        preparar(a.particion, a.perfil)
    else:
        correr(a.etiqueta, a.particion, a.perfil)
