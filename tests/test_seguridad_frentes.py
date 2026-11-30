"""Re-ataque de seguridad a salidas y servicio.

F-1: las máscaras de reglas y de tramos lineales de ``figuras_doc`` marcaban cada componente con un
``mascara[etiquetas == i]`` (una pasada por la imagen ENTERA por componente): con una zona de ruido o una foto de grano
fino (miles de componentes) el costo era cuadrático; 7.7 Mpx: 25 s en ``figuras_de_pagina`` (y otro tanto en el Word),
75 Mpx: más de 600 s. Ahora se marca en una sola pasada, con el mismo resultado byte a byte.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from legereocr.salidas import figuras_doc as fd


def _referencia(masa, dim_kernel, limite):
    """La implementación anterior (bucle por componente), para comparar byte a byte."""
    salida = np.zeros_like(masa)
    for dim, kernel in dim_kernel:
        morf = cv2.morphologyEx(masa, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        n, et, stats, _ = cv2.connectedComponentsWithStats(morf, 8)
        for i in range(1, n):
            if stats[i, dim] <= limite:
                salida[et == i] = 255
    return salida


def _ruido_binario(alto, ancho, semilla, p=0.5):
    rng = np.random.default_rng(semilla)
    return ((rng.random((alto, ancho)) < p) * 255).astype(np.uint8)


@pytest.mark.parametrize("semilla", range(6))
def test_por_etiqueta_igual_al_bucle(semilla):
    rng = np.random.default_rng(semilla)
    masa = _ruido_binario(int(rng.integers(40, 300)), int(rng.integers(40, 300)), semilla, float(rng.uniform(0.2, 0.9)))
    for i in range(int(rng.integers(0, 6))):                    # reglas largas, finas y gruesas
        y = int(rng.integers(0, masa.shape[0]))
        masa[y:y + int(rng.integers(1, 6)), :] = 255
    dk = ((3, (fd._LINEAL_LARGO, 1)), (2, (1, fd._LINEAL_LARGO)))
    esperado = _referencia(masa, dk, fd._LINEAL_FINO)
    obtenido = np.zeros_like(masa)
    for dim, kernel in dk:
        morf = cv2.morphologyEx(masa, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        n, et, stats, _ = cv2.connectedComponentsWithStats(morf, 8)
        obtenido[fd._por_etiqueta(et, stats[:, dim] <= fd._LINEAL_FINO)] = 255
    assert np.array_equal(obtenido, esperado)


def test_por_etiqueta_sin_componentes_ni_fondo():
    et = np.zeros((5, 5), np.int32)
    assert not fd._por_etiqueta(et, np.array([True])).any()      # la etiqueta 0 (fondo) nunca se marca


def test_quitar_lineal_y_reglas_en_ruido_no_son_cuadraticos():
    """Ruido de 1200 x 1600 px: antes, 4.6 s ``_quitar_lineal`` y 2 s ``_mascara_reglas``; ahora, décimas."""
    masa = _ruido_binario(1200, 1600, 1, 0.55)
    t = time.perf_counter()
    fd._quitar_lineal(masa)
    fd._mascara_reglas(255 - masa, 1600)
    fd._reglas_hv(255 - masa, 60, 60)
    fd._fraccion_lineal(masa, (0, 0, 1600, 1200))
    assert time.perf_counter() - t < 3.0
