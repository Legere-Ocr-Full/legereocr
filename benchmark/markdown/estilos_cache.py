"""Calcula y guarda la tipografía estimada (negrita/cursiva por palabra, familia) de las páginas del banco.

    LEGERE_OMNI_BASE=<banco> LEGERE_MD_CACHE=_v3 python -I -X utf8 benchmark/markdown/estilos_cache.py [--particion ajuste|prueba]

Una pasada por página (``salidas.md_estilos``: solo negrita) sobre la imagen original redimensionada al tamaño de la imagen
corregida del análisis. Guarda ``<BASE>/estilos_md<sufijo>/<hash>.pkl`` con ``{"estilos": {caja: (negrita, cursiva)}, "familia": str, "seg": float}``
y así las variantes de Markdown se iteran sin repetir la imagen.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))
import analizar  # noqa: E402

DIR = analizar.BASE / ("estilos_md" + (analizar.CACHE.name[len("cache_md"):]))


def ruta(imagen: str) -> Path:
    return DIR / analizar.ruta_cache(imagen).name


def cargar(imagen: str) -> dict | None:
    r = ruta(imagen)
    if not r.exists():
        return None
    with open(r, "rb") as f:
        return pickle.load(f)


def imagen_de(nombre: str, pagina):
    import cv2
    import numpy as np
    img = cv2.imdecode(np.fromfile(str(analizar.BASE / "images" / nombre), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is not None and (img.shape[1], img.shape[0]) != (pagina.ancho, pagina.alto):
        img = cv2.resize(img, (pagina.ancho, pagina.alto), interpolation=cv2.INTER_AREA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--particion", choices=["ajuste", "prueba"], default=None)
    a = ap.parse_args()
    from legereocr.salidas.md_estilos import estilos_de_pagina
    DIR.mkdir(parents=True, exist_ok=True)
    nombres = analizar.paginas_locales(a.particion)
    for i, n in enumerate(nombres, 1):
        if ruta(n).exists():
            continue
        pag = analizar.cargar(n)["pagina"]
        img = imagen_de(n, pag)
        t0 = time.perf_counter()
        try:
            estilos, familia = estilos_de_pagina(pag, img), "sans"
        except Exception as e:  # noqa: BLE001
            estilos, familia = {}, "sans"
            print("fallo", i, type(e).__name__, flush=True)
        seg = time.perf_counter() - t0
        with open(ruta(n), "wb") as f:
            pickle.dump({"estilos": estilos, "familia": familia, "seg": seg}, f)
        if i % 20 == 0:
            print(f"  {i}/{len(nombres)}", flush=True)


if __name__ == "__main__":
    main()
