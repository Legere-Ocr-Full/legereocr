"""``giro.detectar_reducido``: la misma entrada detectada dos veces corre el det una sola vez."""
from __future__ import annotations

import numpy as np

from legereocr.motores.giro import detectar_reducido


class _DetFalso:
    def __init__(self):
        self.llamadas = 0

    def detectar(self, img, limite_lado=0):
        self.llamadas += 1
        h, w = img.shape[:2]
        return [np.array([[1, 1], [w - 1, 1], [w - 1, h // 2], [1, h // 2]], np.float32) + self.llamadas * 0]


def _img(semilla, alto=300, ancho=500):
    return np.random.default_rng(semilla).integers(0, 255, (alto, ancho, 3), dtype=np.uint8)


def test_misma_entrada_no_repite_el_det_y_da_lo_mismo():
    d = _DetFalso()
    img = _img(1)
    a = detectar_reducido(d, img)
    b = detectar_reducido(d, img.copy(), 800)
    assert d.llamadas == 1
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
    b[0][0, 0] = 99      # las cajas devueltas son del llamador: no contaminan la memoria
    assert detectar_reducido(d, img)[0][0, 0] != 99


def test_entrada_distinta_o_mutada_corre_el_det():
    d = _DetFalso()
    img = _img(2)
    detectar_reducido(d, img)
    img[5, 5, 0] ^= 1                   # mutada en sitio: ya no es la misma entrada
    detectar_reducido(d, img)
    detectar_reducido(d, _img(3))
    assert d.llamadas == 3


def test_pagina_grande_se_reduce_y_tambien_se_memoriza():
    d = _DetFalso()
    grande = _img(4, 1600, 1200)
    a = detectar_reducido(d, grande)
    b = detectar_reducido(d, grande)
    assert d.llamadas == 1 and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_recuerda_varias_entradas_intercaladas():
    """La decisión de giro prueba rotaciones distintas antes de que la ruta de tickets repita la primera."""
    d = _DetFalso()
    a, b, c = _img(7), _img(8), _img(9)
    for x in (a, b, c):
        detectar_reducido(d, x)
    assert d.llamadas == 3
    detectar_reducido(d, a)
    detectar_reducido(d, c)
    assert d.llamadas == 3
