"""Entrada hostil y degenerada contra la ruta directa de tickets: la lectura nunca debe romperse por la compuerta.

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/verif_hostil.py --carpeta TMP

Genera imágenes sintéticas en ``TMP`` y las lee con la ruta directa ENCENDIDA y APAGADA: debe terminar sin excepción
nueva (si A también falla, es el comportamiento de siempre) y, si A y B leen, las que no disparan salen idénticas.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def _ticket(w=700, h=1100):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (w, h), (245, 245, 240))
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.load_default(size=30)
    except TypeError:
        f = ImageFont.load_default()
    y = 90
    for i, (n, p) in enumerate([("CAFE", "15,000"), ("TE", "8,000"), ("PAN", "4,500"), ("JUGO", "9,000"), ("SOPA", "22,000"),
                                ("ARROZ", "12,500"), ("AGUA", "3,000"), ("FLAN", "7,000"), ("TORTA", "11,000"), ("LECHE", "6,500"),
                                ("SUBTOTAL", "98,500"), ("TOTAL", "98,500")]):
        d.text((190, y), n, fill=(20, 20, 20), font=f)
        d.text((430, y), p, fill=(20, 20, 20), font=f)
        y += 60
    return np.asarray(im)


def casos() -> dict:
    rng = np.random.default_rng(3)
    c = {
        "negra": np.zeros((900, 700, 3), np.uint8),
        "blanca": np.full((900, 700, 3), 255, np.uint8),
        "ruido": rng.integers(0, 256, (1000, 700, 3), dtype=np.uint8),
        "ajedrez": ((np.indices((1200, 800)).sum(0) // 4 % 2) * 255).astype(np.uint8),
        "franja_1px": np.full((2000, 1, 3), 128, np.uint8),
        "franja_ancha": np.full((1, 2000, 3), 128, np.uint8),
        "pequena_601": np.full((601, 3, 3), 200, np.uint8),
        "mitad_negra": np.vstack([np.zeros((600, 700), np.uint8), np.full((600, 700), 255, np.uint8)]),
        "gris_2d": rng.integers(100, 140, (900, 700), dtype=np.uint8),
        "rampa": np.tile(np.linspace(0, 255, 700, dtype=np.uint8), (1000, 1)),
        "ticket": _ticket(),
        "ticket_ruidoso": np.clip(_ticket().astype(np.int16) + rng.normal(0, 40, (1100, 700, 3)), 0, 255).astype(np.uint8),
        "ticket_chico_en_mesa": None,
    }
    mesa = np.full((2400, 1800, 3), (60, 80, 120), np.uint8)
    t = _ticket(420, 660)
    mesa[900:1560, 700:1120] = t
    c["ticket_chico_en_mesa"] = mesa
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", required=True)
    a = ap.parse_args()
    import cv2
    import legereocr
    from legereocr import Legere

    print("legereocr desde", Path(legereocr.__file__).resolve().parents[1].name, flush=True)
    dest = Path(a.carpeta)
    dest.mkdir(parents=True, exist_ok=True)
    os.environ["LEGERE_RECIBO_DIRECTO"] = "0"
    ocr_a = Legere()
    os.environ["LEGERE_RECIBO_DIRECTO"] = "1"
    ocr_b = Legere()
    malos = 0
    try:
        for nombre, im in casos().items():
            ruta = dest / f"{nombre}.png"
            cv2.imwrite(str(ruta), im)
            res = {}
            for k, ocr in (("A", ocr_a), ("B", ocr_b)):
                try:
                    pg = ocr.analizar(ruta).paginas[0]
                    res[k] = ("\n".join(ln.texto for ln in pg.lineas), "recibo_directo" in (pg.diagnostico or {}), pg.diagnostico.get("recibo_directo"))
                except Exception as exc:
                    res[k] = (f"EXC {type(exc).__name__}", False, None)
            ea, eb = res["A"][0].startswith("EXC"), res["B"][0].startswith("EXC")
            estado = "OK"
            if eb and not ea:
                estado, malos = "ROTO POR LA COMPUERTA", malos + 1
            elif not res["B"][1] and not ea and res["A"][0] != res["B"][0]:
                estado, malos = "DIFIERE SIN DISPARAR", malos + 1
            print(f"{nombre:22s} A={'EXC' if ea else len(res['A'][0])} B={'EXC' if eb else len(res['B'][0])} "
                  f"directo={res['B'][1]} {estado}", flush=True)
    finally:
        ocr_a.cerrar()
        ocr_b.cerrar()
    print("problemas:", malos)
    sys.exit(1 if malos else 0)


if __name__ == "__main__":
    main()
