"""Paso 1 del arnés de Markdown: corre Legere UNA vez por página de OmniDocBench y guarda el análisis.

    .venv\Scripts\python.exe -I -X utf8 benchmark\markdown\analizar.py [--particion ajuste|prueba]

Las variantes de Markdown se iteran después sobre este caché (``medir.py``), sin repetir el OCR.
El caché queda en ``benchmark/externos/datos/omnidocbench/cache_md/`` (gitignorada; datos de investigación).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("LEGERE_OMNI_BASE") or RAIZ / "benchmark" / "externos" / "datos" / "omnidocbench")
CACHE = BASE / ("cache_md" + os.environ.get("LEGERE_MD_CACHE", ""))   # sufijo = variante de motor
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))


def paginas_locales(particion: str | None = None) -> list[str]:
    """Nombres de las imágenes en inglés que hay en local, en orden estable."""
    nombres = sorted(p.name for p in (BASE / "images").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if os.environ.get("LEGERE_MD_SOLO_CACHE"):   # el banco local trae las 1651 páginas: solo las que tienen análisis en caché
        nombres = [n for n in nombres if ruta_cache(n).exists()]
    if particion:
        impar = lambda n: bool(hashlib.sha1(n.encode("utf8")).digest()[-1] & 1)  # noqa: E731
        nombres = [n for n in nombres if impar(n) == (particion == "prueba")]
    return nombres


def ruta_cache(imagen: str) -> Path:
    return CACHE / (hashlib.sha1(imagen.encode("utf8")).hexdigest()[:16] + ".pkl")


def cargar(imagen: str):
    with open(ruta_cache(imagen), "rb") as f:
        return pickle.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--particion", choices=["ajuste", "prueba"], default=None)
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--ov", action="append", default=[], metavar="CAMPO=VALOR",
                    help="override del perfil (rec_modelo=rec_zh_server, det_limite_lado=1600, ...); usar con LEGERE_MD_CACHE=_sufijo")
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    from legereocr import Legere
    CACHE.mkdir(parents=True, exist_ok=True)
    nombres = paginas_locales(a.particion)
    ov = {}
    for par in a.ov:
        k, v = par.split("=", 1)
        ov[k] = int(v) if v.lstrip("-").isdigit() else (float(v) if v.replace(".", "", 1).isdigit() else v)
    lg = Legere(a.perfil, **ov)
    try:
        for i, n in enumerate(nombres, 1):
            destino = ruta_cache(n)
            if destino.exists():
                continue
            doc = lg.analizar(BASE / "images" / n, tablas=True)
            with open(destino, "wb") as f:
                pickle.dump({"imagen": n, "pagina": doc.paginas[0]}, f)
            if i % 10 == 0:
                print(f"  {i}/{len(nombres)}", flush=True)
    finally:
        lg.cerrar()


if __name__ == "__main__":
    main()
