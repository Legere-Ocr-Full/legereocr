"""Rellenos planos del original en la vista: una barra de color uniforme vuelve con su color; una sombra suave no."""
import cv2
import numpy as np

from legereocr.pre import recetas, rellenos

import pytest


@pytest.fixture(autouse=True)
def _opt_in(monkeypatch):
    """LEGERE_VISTA_RELLENOS es opt-in por omisión (verificación 3): estas pruebas miden su efecto, así que la encienden."""
    monkeypatch.setenv("LEGERE_VISTA_RELLENOS", "1")


def _grafico():
    img = np.full((400, 600, 3), 255, np.uint8)
    cv2.rectangle(img, (60, 100), (220, 360), (200, 100, 30), -1)           # barra azul plana
    cv2.putText(img, "42", (110, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)   # rótulo dentro
    cv2.rectangle(img, (300, 100), (520, 360), (60, 60, 200), -1)
    cv2.line(img, (410, 100), (410, 360), (230, 230, 230), 2)               # línea que parte la barra en dos
    return img


def test_barra_plana_es_relleno_con_su_rotulo():
    m = rellenos.mascara(_grafico())
    assert m is not None
    assert m[250, 100] == 255 and m[250, 450] == 255 and m[250, 350] == 255
    assert m[190, 120] == 255                       # el texto dentro de la barra es parte del relleno
    assert m[20, 20] == 0                           # el papel no


def test_sombra_suave_no_es_relleno():
    x = np.tile(np.linspace(120, 255, 600, dtype=np.float32), (400, 1))
    img = cv2.merge([x, x, x]).astype(np.uint8)
    assert rellenos.mascara(img) is None


def test_pagina_blanca_sin_relleno():
    assert rellenos.mascara(np.full((300, 300, 3), 255, np.uint8)) is None


def test_guarda_devuelve_el_color_original_en_el_relleno(monkeypatch):
    ref = _grafico()
    salida = ref.copy()
    salida[100:360, 60:220] = (255, 255, 0)         # el OCR la «corrigió» a cian
    v = recetas.guarda_vista_color(ref, salida, None, {})
    assert v is not None and tuple(v[250, 100]) == (200, 100, 30)
    monkeypatch.setenv("LEGERE_VISTA_RELLENOS", "0")
    v0 = recetas.guarda_vista_color(ref, salida, None, {})
    assert v0 is None or tuple(v0[250, 100]) != (200, 100, 30)


def test_foto_no_se_toca():
    ref = _grafico()
    salida = ref.copy()
    salida[100:360, 60:220] = (255, 255, 0)
    v = recetas.guarda_vista_color(ref, salida, None, {}, foto=True)
    assert v is None or tuple(v[250, 100]) != (200, 100, 30)
