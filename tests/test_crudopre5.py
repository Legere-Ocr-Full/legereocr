"""Quinta vuelta de crudopre: segmentación de la foto determinista, viñeta decidida también por el perfil radial del fondo, y piso de
borde del aplanado solo en páginas casi neutras. Imágenes sintéticas."""
from __future__ import annotations

import cv2
import numpy as np

from legereocr.pre import foto, recetas

_PAG_FORMA = {"ocupacion": 0.4, "rectitud": 0.8, "borde": 1.0}     # pasa la compuerta de forma/borde de siempre


def _vineta(alto=600, ancho=450, centro=(0.5, 0.5)):
    yy, xx = np.mgrid[:alto, :ancho]
    r2 = ((yy / alto - centro[0]) ** 2 + (xx / ancho - centro[1]) ** 2) / 0.5
    g = 240.0 * np.clip(1.0 - 0.8 * r2, 0.1, 1.0)
    return cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _recibo_sobre_mesa(alto=600, ancho=450):
    img = np.full((alto, ancho, 3), (40, 40, 160), np.uint8)             # mesa roja
    img[150:520, 60:250] = 235                                           # papel, fuera de centro
    return img


def test_segmentacion_de_foto_es_determinista():
    img = _recibo_sobre_mesa()
    cv2.randn(img, (0, 0, 0), (0, 0, 0))   # no-op; el ruido va aparte
    rng = np.random.default_rng(1)
    img = np.clip(_recibo_sobre_mesa().astype(int) + rng.integers(-12, 12, img.shape), 0, 255).astype(np.uint8)
    a = foto.detectar_pagina(img)
    cv2.randu(np.zeros((8, 8), np.uint8), 0, 255)                         # mueve el generador global de OpenCV
    b = foto.detectar_pagina(img)
    assert (a is None) == (b is None)
    if a is not None:
        assert np.array_equal(a["esquinas"], b["esquinas"]) and a["ocupacion"] == b["ocupacion"]


def test_perfil_radial_distingue_vineta_de_escalon():
    assert foto.perfil_radial(_vineta())["r2"] >= 0.95
    assert foto.perfil_radial(_recibo_sobre_mesa())["r2"] < foto.VINETA_R2_MIN


def test_vineta_centrada_es_vineta_y_el_recibo_sobre_mesa_no():
    assert foto._es_vineta(dict(_PAG_FORMA), _vineta()) is True
    assert foto._es_vineta(dict(_PAG_FORMA), _recibo_sobre_mesa()) is False


def test_vineta_descentrada_mucho_no_pasa_el_perfil():
    assert foto._es_vineta(dict(_PAG_FORMA), _vineta(centro=(0.75, 0.75))) is False


def test_perfil_apagable_deja_solo_la_forma(monkeypatch):
    monkeypatch.setenv("LEGERE_FOTO_VINETA_PERFIL", "0")
    assert foto._es_vineta(dict(_PAG_FORMA), _recibo_sobre_mesa()) is True


def test_piso_de_borde_no_actua_en_una_pagina_con_bloque_de_color(monkeypatch):
    g = np.full((400, 400, 3), 235, np.uint8)
    cv2.putText(g, "ABC", (250, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 3)
    g[:, :160] = (200, 90, 40)                                            # bloque azul saturado, borde duro
    monkeypatch.setenv("LEGERE_APLANAR_BORDE", "0")
    sin = recetas.aplanar_fondo(g)
    monkeypatch.delenv("LEGERE_APLANAR_BORDE")
    assert recetas._colorida(g)
    assert np.array_equal(recetas.aplanar_fondo(g), sin)


def test_piso_de_borde_sigue_actuando_en_gris(monkeypatch):
    g = np.full((400, 400), 230, np.uint8)
    cv2.putText(g, "ABC", (250, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 30, 3)
    g[:, :200] = (g[:, :200] * 0.35).astype(np.uint8)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    assert not recetas._colorida(img)
