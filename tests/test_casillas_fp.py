"""Filtros de falsos por contexto de casillas (LEGERE_CASILLAS_FP): imágenes SINTÉTICAS, sin modelos."""
from __future__ import annotations

from types import SimpleNamespace as N

import cv2
import numpy as np

from legereocr import casillas


def _hoja(alto=500, ancho=700):
    return np.full((alto, ancho), 255, np.uint8)


def _linea(y, h=28):
    return N(caja=(40, y, 400, y + h), texto="texto", palabras=[])


def _centros(cs):
    return [((c.caja[0] + c.caja[2]) / 2, (c.caja[1] + c.caja[3]) / 2) for c in cs]


def test_casilla_limpia_sobrevive(monkeypatch):
    monkeypatch.setattr(casillas, "_FP", True)
    im = _hoja()
    cv2.rectangle(im, (300, 250), (324, 274), 0, 2)
    cs = casillas.detectar_casillas(im, lineas=[_linea(248)])
    assert any(abs(x - 312) < 6 and abs(y - 262) < 6 for x, y in _centros(cs))


def test_membrete_se_descarta_solo_con_el_filtro(monkeypatch):
    im = _hoja()
    cv2.rectangle(im, (300, 5), (324, 29), 0, 2)
    monkeypatch.setattr(casillas, "_FP", False)
    sin = casillas.detectar_casillas(im, lineas=[_linea(200)])
    monkeypatch.setattr(casillas, "_FP", True)
    con = casillas.detectar_casillas(im, lineas=[_linea(200)])
    assert any(y < 40 for _, y in _centros(sin))
    assert not any(y < 40 for _, y in _centros(con))


def test_disco_macizo_mayor_que_el_texto_se_descarta(monkeypatch):
    monkeypatch.setattr(casillas, "_FP", True)
    im = _hoja()
    cv2.circle(im, (350, 250), 30, 0, -1)
    cs = casillas.detectar_casillas(im, lineas=[_linea(100)])
    assert not any(abs(x - 350) < 30 and abs(y - 250) < 30 for x, y in _centros(cs))


def test_mancha_gris_sin_tinta_se_descarta():
    im = _hoja()
    cv2.circle(im, (350, 250), 12, 228, -1)          # gris claro: sobre el umbral bajo, bajo el umbral de tinta
    tinta = (casillas._oscuridad(im) > casillas._UMBRAL_TINTA).astype(np.uint8)
    assert casillas._falso_por_contexto(tinta, (338, 238, 362, 262), 28.0) in (True,)


def test_filtro_apagado_por_defecto():
    import os
    if os.environ.get("LEGERE_CASILLAS_FP") != "1":
        assert casillas._FP is False


def test_letra_apilada_en_columna_se_descarta():
    im = _hoja()
    cv2.rectangle(im, (300, 250), (324, 274), 0, 2)
    cv2.rectangle(im, (298, 230), (326, 247), 0, -1)       # tinta pegada encima
    cv2.rectangle(im, (298, 277), (326, 294), 0, -1)       # y debajo
    tinta = (casillas._oscuridad(im) > casillas._UMBRAL_TINTA).astype(np.uint8)
    assert casillas._falso_por_contexto(tinta, (300, 250, 325, 275), 28.0)
