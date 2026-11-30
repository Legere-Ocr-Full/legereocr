"""Selector del modo auto de estructura: fondo del papel de un recorte (sintético, sin modelos)."""
from __future__ import annotations

import cv2
import numpy as np

from legereocr.tablas.fondo import UMBRAL_FONDO_ESCANEO, fondo_de_papel, parece_escaneo


def _tabla(fondo: int, ruido: float = 0.0) -> np.ndarray:
    img = np.full((240, 480, 3), fondo, np.uint8)
    for y in range(20, 220, 40):
        cv2.line(img, (10, y), (470, y), (0, 0, 0), 1)
        cv2.putText(img, "123  abc", (20, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    if ruido:
        rng = np.random.default_rng(7)
        img = np.clip(img.astype(np.float32) + rng.normal(0, ruido, img.shape), 0, 255).astype(np.uint8)
    return img


def test_blanco_digital_no_es_escaneo():
    assert fondo_de_papel(_tabla(255)) == 255.0
    assert not parece_escaneo(_tabla(255))


def test_papel_gris_o_con_ruido_es_escaneo():
    assert parece_escaneo(_tabla(238))
    assert parece_escaneo(_tabla(250, ruido=6))
    assert fondo_de_papel(_tabla(180)) < UMBRAL_FONDO_ESCANEO


def test_la_tinta_densa_no_baja_el_fondo():
    img = _tabla(255)
    cv2.rectangle(img, (0, 0), (200, 120), (0, 0, 0), -1)      # bloque negro grande
    assert fondo_de_papel(img) == 255.0


def test_recortes_diminutos_y_vacios():
    assert fondo_de_papel(np.zeros((0, 0, 3), np.uint8)) == 255.0
    assert fondo_de_papel(np.full((10, 10), 200, np.uint8)) == 200.0
