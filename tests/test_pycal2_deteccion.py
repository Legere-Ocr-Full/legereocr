"""Atajos de ``postprocesar`` del detector (pycal2): salida bit a bit igual a las versiones de referencia."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from legereocr.motores import deteccion as D


def _ordenar_ref(puntos):
    puntos = puntos[np.argsort(puntos[:, 0])]
    izq = puntos[:2][np.argsort(puntos[:2, 1])]
    der = puntos[2:][np.argsort(puntos[2:, 1])]
    return np.array([izq[0], der[0], der[1], izq[1]], dtype=np.float32)


def _poligono_ref(mapa, puntos):
    h, w = mapa.shape[:2]
    xs, ys = puntos[:, 0], puntos[:, 1]
    x0 = int(np.clip(np.floor(xs.min()), 0, w - 1))
    x1 = int(np.clip(np.ceil(xs.max()), 0, w - 1))
    y0 = int(np.clip(np.floor(ys.min()), 0, h - 1))
    y1 = int(np.clip(np.ceil(ys.max()), 0, h - 1))
    mascara = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    desplazada = (puntos - [x0, y0]).astype(np.int32)
    cv2.fillPoly(mascara, [desplazada.reshape(-1, 1, 2)], 1)
    return float(cv2.mean(mapa[y0:y1 + 1, x0:x1 + 1], mascara)[0])


@pytest.mark.parametrize("entero", [False, True])
def test_ordenar_puntos_igual_a_argsort(entero):
    rng = np.random.default_rng(1)
    for i in range(3000):
        p = rng.integers(0, 6, (4, 2)) if i % 2 else rng.random((4, 2)) * 100  # con empates de x e y
        p = p.astype(np.int32 if entero else np.float32)
        assert np.array_equal(D._ordenar_puntos(p), _ordenar_ref(p))


@pytest.mark.parametrize("dtipo", [np.float32, np.int32])
def test_puntuar_poligono_igual(dtipo):
    rng = np.random.default_rng(2)
    mapa = rng.random((60, 80)).astype(np.float32)
    for _ in range(1500):
        p = (rng.random((rng.integers(3, 9), 2)) * [120, 90] - [20, 15])   # parte cae fuera del mapa
        p = p.astype(dtipo)
        assert D._puntuar_poligono(mapa, p) == _poligono_ref(mapa, p)


def test_postprocesar_rescate_no_cambia():
    """Con rescate activo (muchas lineas), el puntaje cacheado da las mismas cajas que re-puntuar."""
    mapa = np.zeros((200, 300), np.float32)
    for y in range(10, 190, 20):
        mapa[y:y + 8, 20:280] = 0.9
    mapa[5:9, 100:112] = 0.5            # mota tenue, candidata a rescate
    cajas = D.postprocesar(mapa, 1.0, 1.0, 300, 200, score_modo="slow")
    orig = D._puntuar_poligono
    llamadas = []
    D._puntuar_poligono = lambda m, p: (llamadas.append(1), orig(m, p))[1]
    try:
        otra = D.postprocesar(mapa, 1.0, 1.0, 300, 200, score_modo="slow")
    finally:
        D._puntuar_poligono = orig
    assert len(cajas) == len(otra) and all(np.array_equal(a, b) for a, b in zip(cajas, otra))
    assert math.isfinite(len(llamadas))
