"""Percentiles exactos de imágenes uint8 por histograma (mismo resultado, bit a bit, que ``np.percentile``).

``np.percentile`` copia y particiona el arreglo entero en cada llamada: en una imagen de millones de píxeles cuesta
decenas de ms, y en un recorte pequeño es casi todo sobrecarga de Python. Con uint8 basta un histograma de 256 casillas.
La interpolación replica la de numpy (método lineal, ``_lerp`` con el giro a ``b - diff*(1-t)`` desde t >= 0.5).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

_MAX_CONTEO = 1 << 24      # el histograma de cv2 es float32: exacto hasta 2**24 elementos


def _histograma(a: np.ndarray) -> np.ndarray:
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return cv2.calcHist([a], [0], None, [256], [0, 256]).ravel().astype(np.int64)


def percentiles_uint8(a: np.ndarray, qs) -> list[float] | None:
    """``[np.percentile(a, q) for q in qs]`` para ``a`` uint8, o ``None`` si no aplica (otro dtype o muy grande)."""
    if a.dtype != np.uint8 or a.size == 0 or a.size >= _MAX_CONTEO or a.ndim > 2:
        return None
    acum = np.cumsum(_histograma(a))
    n = int(a.size)
    salida = []
    for q in qs:
        virtual = (n - 1) * (q / 100.0)
        previo = math.floor(virtual)
        previo = max(0, min(previo, n - 1))
        siguiente = min(previo + 1, n - 1)
        t = virtual - previo
        va = int(np.searchsorted(acum, previo, side="right"))
        vb = va if siguiente == previo or acum[va] > siguiente else int(np.searchsorted(acum, siguiente, side="right"))
        diff = vb - va
        r = va + diff * t
        if t >= 0.5:
            r = vb - diff * (1.0 - t)
        salida.append(float(r))
    return salida


def percentil(a: np.ndarray, q: float) -> float:
    """``float(np.percentile(a, q))`` con atajo exacto para uint8."""
    r = percentiles_uint8(a, (q,))
    return r[0] if r is not None else float(np.percentile(a, q))
