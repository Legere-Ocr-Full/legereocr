"""Calcula y guarda en cache el mapa de probabilidad del detector por recibo (original, limite del pipeline).

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/d0_cache.py --raiz CARPETA --cache CARPETA/mapas
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detlab import bancos, leer, limite_pagina, mapa_de  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bancos", default="aj,pr,tr")
    a = ap.parse_args()
    from legereocr import Legere

    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    with Legere() as ocr:
        det, _, _ = ocr._asegurar_motores()
        for b, ident, f, _v in bancos(Path(a.raiz), a.bancos.split(",")):
            d = cache / f"{b}_{ident}.npz"
            if d.exists():
                continue
            img = leer(f)
            lim = limite_pagina(ocr._perfil, *img.shape[:2])
            mapa, rx, ry = mapa_de(det, img, lim)
            np.savez_compressed(d, mapa=mapa.astype(np.float16), rx=rx, ry=ry, lim=lim, forma=np.array(img.shape[:2]))
    print("listo")


if __name__ == "__main__":
    main()
