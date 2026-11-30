r"""Captura UNA vez las salidas de los dos motores de estructura (SLANet y líneas) por página, para re-puntuar
compuertas del consenso sin volver a correr los modelos.

    python benchmark\tablas_pagina\consenso_captura.py --particion ajuste   # y prueba
Lee el banco de ``banco.py preparar`` (LEGERE_TP_BANCO); guarda en LEGERE_TP_CAP (una carpeta por partición no hace falta:
el nombre es el de la página). Corre con las bandas y demás defectos vigentes; el consenso se difiere.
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
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analizar  # noqa: E402
import banco  # noqa: E402

CAP = Path(os.environ["LEGERE_TP_CAP"]) if os.environ.get("LEGERE_TP_CAP") else None


def ruta_cap(n: str) -> Path:
    return CAP / analizar.ruta_cache(n).name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--particion", choices=["ajuste", "prueba"], required=True)
    ap.add_argument("--perfil", default="maximo")
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    CAP.mkdir(parents=True, exist_ok=True)
    from legereocr import Legere
    from legereocr.tablas import ExtractorTablas
    from legereocr.salidas.estructura_tabla import construir_tablas

    lg = Legere(a.perfil)
    ext = ExtractorTablas(lg._modelos_dir, lg._perfil)
    cap: dict = {}

    def diferido(tablas, lineas, imagen):
        t = time.perf_counter()
        palabras = [p for li in lineas or [] for p in li.palabras if p.texto.strip()]
        vis = construir_tablas(imagen, palabras)
        cap["x"] = (copy.deepcopy(tablas), vis, time.perf_counter() - t)
        return tablas

    ExtractorTablas._aplicar_consenso = staticmethod(diferido)
    try:
        for n in analizar.paginas_locales(a.particion):
            if ruta_cap(n).exists():
                continue
            with open(banco.ruta_banco(n), "rb") as fh:
                b = pickle.load(fh)
            regs = b["regiones"]
            ext._detector_tablas = type("R", (), {"regiones_tabla": staticmethod(lambda img, u, r=regs: [
                copy.copy(x) for x in r])})()
            cap.clear()
            t0 = time.perf_counter()
            ext.extraer(b["pagina"].lineas, b["img"])
            sl, vis, dt_l = cap.get("x", ([], [], 0.0))
            with open(ruta_cap(n), "wb") as fh:
                pickle.dump({"imagen": n, "slanet": sl, "visuales": vis, "seg_lineas": dt_l,
                             "seg_total": time.perf_counter() - t0}, fh)
    finally:
        lg.cerrar()


if __name__ == "__main__":
    main()
