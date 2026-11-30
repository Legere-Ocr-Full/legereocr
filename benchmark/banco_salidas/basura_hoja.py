"""Hoja de contactos de lineas (recorte de la imagen | texto tecleado) para etiquetar a la vista.
Uso: python basura_hoja.py MANIFIESTO.json LINEAS.json SALIDA_PREFIJO  (LINEAS = lista de [id, indice_de_linea_en_ocr]; ver basura_etiquetar.py)"""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

POR_HOJA = 36


def hoja(items, salida):
    """items: [{'n','ruta','caja' (px de la ruta),'texto','conf'}]"""
    fnt = ImageFont.load_default()
    ancho_col, alto_fila = 640, 58
    cols = 2
    filas = (len(items) + cols - 1) // cols
    im = Image.new("RGB", (ancho_col * cols, alto_fila * filas), "white")
    d = ImageDraw.Draw(im)
    cache = {}
    for k, it in enumerate(items):
        col, fila = k // filas, k % filas
        x0, y0 = col * ancho_col, fila * alto_fila
        if it["ruta"] not in cache:
            cache = {it["ruta"]: Image.open(it["ruta"]).convert("RGB")}
        src = cache[it["ruta"]]
        a, b, c, e = it["caja"]
        m = max(3, 0.25 * (e - b))
        rec = src.crop((max(0, int(a - m)), max(0, int(b - m)), min(src.width, int(c + m)), min(src.height, int(e + m))))
        esc = min(36 / max(rec.height, 1), 380 / max(rec.width, 1))
        rec = rec.resize((max(1, int(rec.width * esc)), max(1, int(rec.height * esc))))
        im.paste(rec, (x0 + 40, y0 + 4))
        d.rectangle([x0 + 40, y0 + 4, x0 + 40 + rec.width, y0 + 4 + rec.height], outline=(200, 0, 0))
        d.text((x0 + 2, y0 + 10), str(it["n"]), fill=(0, 0, 255), font=fnt)
        d.text((x0 + 40, y0 + 42), f"{it['conf']:.2f}  {it['texto'][:80]}".encode("ascii", "replace").decode(), fill=(0, 0, 0), font=fnt)
        d.line([x0, y0 + alto_fila - 1, x0 + ancho_col, y0 + alto_fila - 1], fill=(220, 220, 220))
    im.save(salida)
