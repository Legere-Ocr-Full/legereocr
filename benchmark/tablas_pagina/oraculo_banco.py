r"""Oráculo de región SOBRE EL BANCO (sin repetir OCR ni layout): extrae las tablas con la caja de la verdad.

    python benchmark\tablas_pagina\oraculo_banco.py --etiqueta X --particion ajuste
Guarda el mismo formato que ``banco.py correr`` (puntuar con ``evaluar.py --etiqueta X``). Las variables ``LEGERE_*``
del entorno son la variante (p. ej. ``LEGERE_TABLAS_BANDAS``, ``LEGERE_TABLAS_ESTRUCTURA``).
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
for _r in ("benchmark/markdown", "benchmark/externos"):
    sys.path.insert(0, str(RAIZ / _r))
sys.path.insert(0, str(AQUI))
import analizar  # noqa: E402
import banco  # noqa: E402
import correr_tp  # noqa: E402
import descomponer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiqueta", required=True)
    ap.add_argument("--particion", choices=["ajuste", "prueba"], required=True)
    ap.add_argument("--perfil", default="maximo")
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    from legereocr import Legere
    from legereocr.tablas import ExtractorTablas

    por_pagina: dict[str, list] = {}
    for n, k, caja, info in descomponer.gt_tablas(a.particion):
        por_pagina.setdefault(n, []).append((k, caja, info))
    lg = Legere(a.perfil)
    ext = ExtractorTablas(lg._modelos_dir, lg._perfil)
    sal = correr_tp.carpeta(a.etiqueta)
    sal.mkdir(parents=True, exist_ok=True)
    try:
        for n in analizar.paginas_locales(a.particion):
            with open(banco.ruta_banco(n), "rb") as fh:
                b = pickle.load(fh)
            pagina = b["pagina"]
            t0 = time.perf_counter()
            tablas = []
            for k, caja, info in sorted(por_pagina.get(n, [])):
                e = pagina.ancho / info["width"]
                try:
                    t = ext.extraer_en_region(pagina.lineas, b["img"], tuple(v * e for v in caja))
                except Exception as exc:  # noqa: BLE001
                    print(f"  fallo {n[:20]}: {type(exc).__name__}", flush=True)
                    t = None
                if t is not None:
                    tablas.append(t)
            copia = copy.copy(pagina)
            copia.tablas = tablas
            with open(sal / analizar.ruta_cache(n).name, "wb") as fh:
                pickle.dump({"imagen": n, "pagina": copia, "segundos_tablas": time.perf_counter() - t0, "segundos_ocr": 0.0}, fh)
    finally:
        lg.cerrar()


if __name__ == "__main__":
    main()
