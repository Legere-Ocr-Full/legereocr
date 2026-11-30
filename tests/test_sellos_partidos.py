"""Sellos rectangulares partidos por el texto de la página (verificación independiente, 19-oct-2026). Sintético."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from legereocr import sellos


def _sello_partido_por_texto(angulo):
    """Marco rectangular verde girado, cruzado por barras negras (texto de la página): el croma se apaga bajo ellas."""
    img = np.full((1900, 1400, 3), 245, np.uint8)
    caja = cv2.boxPoints(((700, 950), (480, 320), angulo)).astype(np.int32)
    cv2.polylines(img, [caja], True, (60, 130, 40), 9)
    for y in range(790, 1120, 62):
        cv2.line(img, (380, y), (1020, y), (25, 25, 25), 5)
    return img


@pytest.mark.parametrize("angulo", [8.0, 17.0])
def test_sello_rectangular_partido_por_texto_se_localiza_entero(angulo):
    # el marco no lleva letras en tinta: es «dudoso» (se confirma leyéndolo); aquí se prueba solo la localización
    cands = sellos.localizar_sellos(_sello_partido_por_texto(angulo), dudosos=True)
    assert len(cands) == 1 and cands[0].forma == "rectangular"
    x0, y0, x1, y1 = cands[0].caja
    assert x1 - x0 > 400 and y1 - y0 > 300


def test_pagina_con_barras_de_texto_sin_marco_no_da_sello():
    img = np.full((1900, 1400, 3), 245, np.uint8)
    for y in range(790, 1120, 62):
        cv2.line(img, (380, y), (1020, y), (25, 25, 25), 5)
    assert sellos.localizar_sellos(img) == []
