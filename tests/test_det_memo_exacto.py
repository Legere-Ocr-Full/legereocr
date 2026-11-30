"""``Detector.detectar``: la misma imagen byte a byte con el mismo límite corre la red una sola vez."""
from __future__ import annotations

import numpy as np

from legereocr.motores.deteccion import Detector


class _DetSinRed(Detector):
    def __init__(self):
        self._limite = 960
        self._tiling = False
        self._memo_exacto = ()
        self.llamadas = 0

    def _detectar_region(self, img, limite):
        self.llamadas += 1
        h, w = img.shape[:2]
        return [np.array([[1, 1], [w - 1, 1], [w - 1, h // 2], [1, h // 2]], np.float32)]


def _img(semilla, alto=300, ancho=500):
    return np.random.default_rng(semilla).integers(0, 255, (alto, ancho, 3), dtype=np.uint8)


def test_repetida_exacta_no_corre_la_red_y_da_lo_mismo():
    d = _DetSinRed()
    img = _img(1)
    a = d.detectar(img, 800)
    b = d.detectar(img.copy(), 800)
    assert d.llamadas == 1
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    b[0][0, 0] = 99      # las cajas devueltas son del llamador
    assert d.detectar(img, 800)[0][0, 0] != 99


def test_distinto_limite_o_pixel_corre_la_red():
    d = _DetSinRed()
    img = _img(2)
    d.detectar(img, 800)
    d.detectar(img, 736)
    img[3, 3, 1] ^= 1
    d.detectar(img, 800)
    assert d.llamadas == 3


def test_llamada_grande_no_se_memoriza(monkeypatch):
    d = _DetSinRed()
    img = _img(3)
    d.detectar(img, 1650)
    d.detectar(img, 1650)
    assert d.llamadas == 2 and d._memo_exacto == ()


def test_apagado_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_DET_MEMO", "0")
    d = _DetSinRed()
    img = _img(4)
    d.detectar(img, 800)
    d.detectar(img, 800)
    assert d.llamadas == 2


def test_tope_de_entradas():
    d = _DetSinRed()
    for s in range(10):
        d.detectar(_img(100 + s), 800)
    assert len(d._memo_exacto) <= 6
