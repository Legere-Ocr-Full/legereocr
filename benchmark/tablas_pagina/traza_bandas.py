r"""Traza de la compuerta de bandas sobre el banco intermedio de OmniDocBench (sin OCR): por cada disparo, las
cifras que ve ``bandas.acepta`` (filas, celdas, columnas, confianza, renglones) y si la vigente acepta.

    python benchmark/tablas_pagina/traza_bandas.py --salida traza.json   # variables LEGERE_TP_BANCO / LEGERE_OMNI_BASE
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analizar  # noqa: E402
import banco  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--perfil", default="maximo")
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    os.environ.pop("LEGERE_TABLAS_BANDAS", None)
    os.environ["LEGERE_TABLAS_BANDAS_GANANCIA"] = "0"
    from legereocr import Legere
    from legereocr.tablas import ExtractorTablas, bandas

    registros = []
    actual = {}
    original = bandas.acepta

    def acepta(entera, por_bandas, n_ren=None):
        r = original(entera, por_bandas, n_ren)
        actual.setdefault("t", []).append(dict(
            acepta=bool(r), filas_entera=entera.n_filas, filas_bandas=por_bandas.n_filas, renglones=n_ren,
            celdas_entera=len(entera.celdas), celdas_bandas=len(por_bandas.celdas),
            cols_entera=entera.n_columnas, cols_bandas=por_bandas.n_columnas,
            conf_entera=round(float(entera.confianza), 4), conf_bandas=round(float(por_bandas.confianza), 4)))
        return r

    bandas.acepta = acepta
    lg = Legere(a.perfil)
    ext = ExtractorTablas(lg._modelos_dir, lg._perfil)
    try:
        for part in ("ajuste", "prueba"):
            for n in analizar.paginas_locales(part):
                with open(banco.ruta_banco(n), "rb") as fh:
                    b = pickle.load(fh)
                regiones = b["regiones"]
                ext._detector_tablas = type("R", (), {"regiones_tabla": staticmethod(lambda img, u, r=regiones: [
                    copy.copy(x) for x in r])})()
                actual.clear()
                ext.extraer(b["pagina"].lineas, b["img"])
                for t in actual.get("t", []):
                    registros.append(dict(particion=part, imagen=n, **t))
    finally:
        lg.cerrar()
    a.salida.write_text(json.dumps(registros, indent=1), encoding="utf-8")
    print(len(registros), "disparos")


if __name__ == "__main__":
    main()
