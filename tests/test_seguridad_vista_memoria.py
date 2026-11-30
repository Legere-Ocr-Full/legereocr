"""D3-5 (26-oct): ``pre.vista.vista_de`` con una imagen enorme (llamador directo de la API) no hace copias float32 de la página entera.

Por ``analizar`` y ``mejorar`` la imagen llega reducida al tope de
trabajo (``foto.lado_maximo_pre()``) y esta ruta no cambia.
"""

from __future__ import annotations

import time
import tracemalloc

import cv2
import numpy as np
import pytest

from legereocr.pre import foto, vista


def _escena(alto: int, ancho: int):
    """Papel claro sobre una mesa de color; la corregida es el mismo cuadro con una franja más clara."""
    geo = np.full((alto, ancho, 3), (80, 110, 150), np.uint8)
    geo[alto // 10:9 * alto // 10, ancho // 10:9 * ancho // 10] = (215, 225, 230)
    cor = geo.copy()
    cor[:, :ancho // 6] = 200
    valido = np.full((alto, ancho), 255, np.uint8)
    cajas = [(ancho // 3, alto // 3, 2 * ancho // 3, 2 * alto // 3)]
    return cor, {"geo": geo, "valido": valido}, cajas


def test_por_franjas_es_identico_a_la_imagen_entera(monkeypatch):
    """Con el tope bajado, la ruta por franjas da los MISMOS bytes que la de siempre (color y gris)."""
    rng = np.random.default_rng(3)
    cor, datos, cajas = _escena(900, 1300)
    ruido = rng.integers(0, 25, cor.shape, dtype=np.uint8)
    cor = cv2.add(cor, ruido)
    datos["geo"] = cv2.add(datos["geo"], ruido[::-1])
    esperado = vista.vista_de(cor, datos, cajas)
    gris = {"geo": datos["geo"][:, :, 0], "valido": datos["valido"]}
    esperado_gris = vista.vista_de(cor[:, :, 0], gris, cajas)
    monkeypatch.setattr(foto, "lado_maximo_pre", lambda: 400)
    assert vista._es_enorme(cor)
    assert np.array_equal(vista.vista_de(cor, datos, cajas), esperado)
    assert np.array_equal(vista.vista_de(cor[:, :, 0], gris, cajas), esperado_gris)
    assert not np.array_equal(esperado, cor)          # la prueba sí compone algo


@pytest.mark.parametrize("mpx", [75, pytest.param(150, marks=pytest.mark.slow)])
def test_vista_de_enorme_acotada_en_memoria_y_tiempo(mpx):
    alto = int((mpx * 1e6 / 1.4) ** 0.5)
    ancho = int(alto * 1.4)
    cor, datos, cajas = _escena(alto, ancho)
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        salida = vista.vista_de(cor, datos, cajas)
        _, pico = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    t = time.perf_counter() - t0
    assert salida.shape == cor.shape and salida.dtype == np.uint8
    assert pico < 14 * alto * ancho, "pico %.2f GB" % (pico / 1e9)      # antes: ~33 B/px (dos copias float32 de la página)
    assert t < 90, "%.1f s" % t
