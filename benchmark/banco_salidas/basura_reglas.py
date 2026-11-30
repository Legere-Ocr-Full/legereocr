"""Reglas candidatas para apartar texto improbable leido sobre dibujos (H1/H2). Sin diccionario ni dominio."""
from __future__ import annotations
import re

CONF_DUDOSA = 0.70


def alfanum_frac(t: str) -> float:
    t = "".join(t.split())
    return sum(ch.isalnum() for ch in t) / max(len(t), 1)


def racha_improbable(t: str) -> bool:
    """H2: texto de letras que no se parece a lenguaje: rachas sin vocal, vocal imposible, alternancias."""
    letras = "".join(ch for ch in t if ch.isalpha())
    n = len(letras)
    if n < 6 or n < 0.8 * len("".join(t.split())):
        return False
    bajas = letras.casefold()
    voc = sum(ch in "aeiouáéíóúüy" for ch in bajas) / n
    if voc < 0.15 or voc > 0.75:
        return True
    if re.search(r"[^aeiouáéíóúüy\W\d_]{6,}", bajas):
        return True
    if re.search(r"(..+?)\1{2,}", bajas):                       # ELELIL, ababab
        return True
    return False


def tinta_de_linea(gris, caja):
    """H3: (fraccion de tinta, componentes) en la caja de la linea; ``gris`` uint8 de la pagina. ``None`` si la caja es vacia."""
    import cv2
    import numpy as np

    x0, y0, x1, y1 = [int(v) for v in caja]
    r = gris[max(0, y0):max(0, y1) + 1, max(0, x0):max(0, x1) + 1]
    if r.size < 4:
        return None
    fondo = float(np.median(r))
    tinta = (np.abs(r.astype(np.float32) - fondo) > 25)
    n, _, st, _ = cv2.connectedComponentsWithStats(tinta.astype(np.uint8), connectivity=8)
    return float(tinta.mean()), int(sum(1 for s in st[1:] if s[4] >= 3))
