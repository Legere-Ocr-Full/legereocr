"""Rescate de dígitos sueltos en columna (``deteccion._rescatar_en_columna``).

Mapas de probabilidad sintéticos: una columna de ítems con tres bloques fuertes
y uno débil/delgado en medio (el «1» de ÍTEM que det_mobile apenas marca).
"""
from __future__ import annotations

import numpy as np

from legereocr.motores import deteccion as D


def _mapa(blobs, alto=400, ancho=300):
    m = np.zeros((alto, ancho), np.float32)
    for (x0, y0, x1, y1, p) in blobs:
        m[y0:y1, x0:x1] = p
    return m


FUERTES = [(40, 60, 70, 100, 0.95), (40, 180, 70, 220, 0.95), (40, 260, 70, 300, 0.95)]


def test_digito_debil_alineado_en_columna_se_rescata():
    mapa = _mapa(FUERTES + [(54, 118, 57, 148, 0.45)])     # delgado y flojo
    con = D.postprocesar(mapa, 1.0, 1.0, 300, 400, umbral_caja=0.6, score_modo="slow",
                         umbral_binario=0.3, ratio_unclip=1.5)
    assert len(con) == 4
    ys = sorted(float(c[:, 1].mean()) for c in con)
    assert any(100 < y < 170 for y in ys)


def test_sin_columna_no_hay_rescate():
    # el mismo contorno débil, lejos de cualquier columna de cajas
    mapa = _mapa(FUERTES + [(230, 118, 233, 148, 0.45)])
    cajas = D.postprocesar(mapa, 1.0, 1.0, 300, 400, umbral_caja=0.6, score_modo="slow",
                           umbral_binario=0.3, ratio_unclip=1.5)
    assert len(cajas) == 3


def test_ruido_muy_flojo_no_se_rescata():
    mapa = _mapa(FUERTES + [(54, 118, 57, 148, 0.12)])
    cajas = D.postprocesar(mapa, 1.0, 1.0, 300, 400, umbral_caja=0.6, score_modo="slow",
                           umbral_binario=0.3, ratio_unclip=1.5)
    assert len(cajas) == 3
