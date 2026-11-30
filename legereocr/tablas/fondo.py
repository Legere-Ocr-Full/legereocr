"""Nivel de fondo del papel de un recorte: separa lo nacido digital (blanco puro) de escaneos y fotos.

Selector del modo ``auto`` de ``LEGERE_TABLAS_ESTRUCTURA``: SLANeXt (``xl``) gana en escaneo y foto
(fondo gris, ruido, JPEG) y pierde en tablas renderizadas limpias, que tienen el fondo exactamente blanco.
Medido con los 4 bancos de ``benchmark/tablas/externos`` (ver ``RESULTADOS-EXTERNOS.md``).
"""
from __future__ import annotations

import cv2
import numpy as np

_BLOQUE = 24
# Fondo por debajo del cual el recorte se trata como escaneo o foto (blanco digital = 255).
UMBRAL_FONDO_ESCANEO = 254.0


def fondo_de_papel(img_bgr: np.ndarray) -> float:
    """Mediana, sobre bloques de 24 px, del percentil 90 del gris: el papel sin la tinta (0-255)."""
    if img_bgr is None or img_bgr.size == 0:
        return 255.0
    gris = img_bgr if img_bgr.ndim == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    alto, ancho = gris.shape[:2]
    filas, cols = alto // _BLOQUE, ancho // _BLOQUE
    if filas == 0 or cols == 0:
        return float(np.percentile(gris, 95))
    bloques = (gris[:filas * _BLOQUE, :cols * _BLOQUE]
               .reshape(filas, _BLOQUE, cols, _BLOQUE).transpose(0, 2, 1, 3).reshape(filas * cols, -1))
    return float(np.median(np.percentile(bloques, 90, axis=1)))


def parece_escaneo(img_bgr: np.ndarray) -> bool:
    """¿El fondo no es blanco puro? (escaneo, foto o página degradada)."""
    return fondo_de_papel(img_bgr) < UMBRAL_FONDO_ESCANEO
