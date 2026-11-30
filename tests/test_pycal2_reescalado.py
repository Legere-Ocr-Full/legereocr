"""``_tinta`` de reescalado (pycal2): misma mascara que la formula original con ``bw.mean()`` y ``255 - bw``."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from legereocr.pre import reescalado


def _tinta_ref(img):
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gris = cv2.GaussianBlur(gris, (3, 3), 0)
    _, bw = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if bw.mean() > 127:
        bw = 255 - bw
    return bw


@pytest.mark.parametrize("fondo,tinta", [(240, 20), (20, 240), (128, 126), (255, 0)])
def test_tinta_igual(fondo, tinta):
    rng = np.random.default_rng(4)
    img = np.full((400, 300, 3), fondo, np.uint8)
    for y in range(20, 380, 25):
        img[y:y + 10, 20:280] = tinta
    img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    assert np.array_equal(reescalado._tinta(img), _tinta_ref(img))
    assert np.array_equal(reescalado._tinta(img[:, :, 0]), _tinta_ref(img[:, :, 0]))


def test_tinta_umbral_justo_de_mitad():
    """Mitad exacta (127.5 de media) e imagen casi uniforme: la decision de invertir coincide."""
    for n_blancos in (0, 1, 149, 150, 151, 299, 300):
        img = np.zeros((20, 15), np.uint8)
        img.flat[:n_blancos] = 255
        assert np.array_equal(reescalado._tinta(img), _tinta_ref(img))

