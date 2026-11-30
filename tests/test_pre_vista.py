"""Vista de una foto de documento (``pre.vista``): la corrección fotométrica solo dentro del papel."""
import cv2
import numpy as np

from legereocr import pre
from legereocr.pre import vista

ALTO, ANCHO = 600, 480
PAPEL = (140, 150, 340, 450)     # x0, y0, x1, y1


def _escena():
    rng = np.random.default_rng(0)
    geo = np.zeros((ALTO, ANCHO, 3), np.uint8)
    geo[:] = (30, 30, 170)                                                    # mesa roja (BGR)
    geo = np.clip(geo.astype(np.int16) + rng.integers(-12, 13, geo.shape), 0, 255).astype(np.uint8)
    x0, y0, x1, y1 = PAPEL
    geo[y0:y1, x0:x1] = (200, 205, 205)                                       # papel
    cv2.putText(geo, "TOTAL", (160, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    corregida = geo.copy()
    corregida[:] = (150, 130, 255)                                            # «halo» rosa de la corrección del OCR
    corregida[y0:y1, x0:x1] = (255, 255, 255)                                 # papel aplanado
    return geo, corregida


def test_componer_conserva_el_papel_corregido_y_la_mesa_original():
    geo, corregida = _escena()
    cajas = [(150, 270, 330, 310)]
    sal = vista.componer(corregida, geo, None, cajas)
    assert sal.shape == corregida.shape
    x0, y0, x1, y1 = PAPEL
    assert np.array_equal(sal[y0 + 10:y1 - 10, x0 + 10:x1 - 10], corregida[y0 + 10:y1 - 10, x0 + 10:x1 - 10])
    mesa = sal[20:100, 20:100].astype(int)
    original = geo[20:100, 20:100].mean(axis=(0, 1))
    media = mesa.mean(axis=(0, 1))
    assert abs(media - original * (255.0 / 200.0)).max() < 6      # la mesa original con los niveles globales, no el halo
    assert media[0] < 60 and media[1] < 60                         # el halo rosa tenía 150/130
    assert mesa.std() > 3                                          # y conserva su textura
    assert not np.array_equal(sal, corregida)


def test_las_cajas_del_ocr_nunca_quedan_fuera_del_papel():
    geo, corregida = _escena()
    caja = (20, 20, 120, 60)             # caja leída sobre la mesa (falso positivo): se trata como papel
    sal = vista.componer(corregida, geo, None, [(150, 270, 330, 310), caja])
    m = 6
    assert np.array_equal(sal[20 + m:60 - m, 20 + m:120 - m], corregida[20 + m:60 - m, 20 + m:120 - m])


def test_el_vacio_del_desabombado_se_deja_como_la_corregida():
    geo, corregida = _escena()
    valido = np.full((ALTO, ANCHO), 255, np.uint8)
    valido[:, :60] = 0
    geo[:, :60] = 0
    sal = vista.componer(corregida, geo, valido, [(150, 270, 330, 310)])
    assert np.array_equal(sal[200:400, 5:40], corregida[200:400, 5:40])


def test_sin_mesa_devuelve_la_corregida():
    geo = np.full((ALTO, ANCHO, 3), 210, np.uint8)               # el papel llena el cuadro (escaneo)
    corregida = np.full_like(geo, 255)
    assert vista.componer(corregida, geo, None, [(100, 100, 300, 140)]) is corregida


def test_vista_de_sin_datos_o_apagada_es_la_misma_referencia(monkeypatch):
    geo, corregida = _escena()
    assert vista.vista_de(corregida, {}) is corregida
    assert vista.vista_de(corregida, None) is corregida
    monkeypatch.setenv("LEGERE_VISTA_FOTO", "0")
    assert vista.vista_de(corregida, {"geo": geo, "valido": None}, [(150, 270, 330, 310)]) is corregida


def test_corregir_con_vista_no_cambia_el_resultado_ni_llena_el_dict_en_una_pagina_normal():
    img = np.full((300, 400, 3), 255, np.uint8)
    cv2.putText(img, "Hola mundo", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    a, _ = pre.corregir(img, pre.diagnosticar(img))
    datos: dict = {}
    b, _ = pre.corregir(img, pre.diagnosticar(img), vista=datos)
    assert np.array_equal(a, b) and datos == {}
