"""Compuerta de blocosidad y desbloqueo de JPEG muy comprimido (``legereocr/pre/jpeg.py``). Imágenes 100 % sintéticas."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from legereocr.pre import jpeg


def _pagina(alto=480, ancho=640):
    """Página sintética de contraste moderado (papel 240, tinta 180: como el banco duro) con ruido de lectura."""
    img = np.full((alto, ancho), 240, np.uint8)
    for y in range(40, alto - 40, 36):
        cv2.putText(img, "Contrato 202600000926 clausula", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 180, 2)
    ruido = np.random.default_rng(7).normal(0, 2.0, img.shape)
    return np.clip(img + ruido, 0, 255).astype(np.uint8)


def _jpeg(img, calidad):
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, calidad])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED if img.ndim == 2 else cv2.IMREAD_COLOR)


def test_pagina_limpia_no_tiene_rejilla():
    assert jpeg.blocosidad(_pagina()) < 1.5


def test_jpeg_normal_no_pasa_el_umbral():
    assert jpeg.blocosidad(_jpeg(_pagina(), 90)) < jpeg.UMBRAL_BLOCOSIDAD


@pytest.mark.parametrize("calidad", [2, 4])
def test_jpeg_muy_comprimido_pasa_el_umbral(calidad):
    assert jpeg.blocosidad(_jpeg(_pagina(), calidad)) > jpeg.UMBRAL_BLOCOSIDAD


def test_calidad_menor_da_mas_blocosidad():
    assert jpeg.blocosidad(_jpeg(_pagina(), 4)) > jpeg.blocosidad(_jpeg(_pagina(), 15))


def test_color_y_gris_coinciden():
    gris = _jpeg(_pagina(), 6)
    color = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    assert abs(jpeg.blocosidad(gris) - jpeg.blocosidad(color)) < 0.3


@pytest.fixture
def encendido(monkeypatch):
    monkeypatch.setenv("LEGERE_JPEG", "1")


def test_imagen_limpia_sale_intacta_mismo_array(encendido):
    img = _pagina()
    salida, info = jpeg.aplicar(img)
    assert salida is img
    assert info["desbloqueada"] is False


def test_imagen_bloqueada_se_suaviza_y_conserva_forma(encendido):
    img = _jpeg(_pagina(), 3)
    salida, info = jpeg.aplicar(img)
    assert info["desbloqueada"] is True and info["blocosidad"] > jpeg.UMBRAL_BLOCOSIDAD
    assert salida.shape == img.shape and salida.dtype == img.dtype
    assert jpeg.blocosidad(salida) < jpeg.blocosidad(img)


def test_apagado_con_cero_no_toca_nada(monkeypatch):
    monkeypatch.setenv("LEGERE_JPEG", "0")
    img = _jpeg(_pagina(), 3)
    salida, info = jpeg.aplicar(img)
    assert salida is img and info == {}


def test_encendido_por_defecto(monkeypatch):
    monkeypatch.delenv("LEGERE_JPEG", raising=False)
    assert jpeg.activo()
    img = _jpeg(_pagina(), 3)
    assert jpeg.aplicar(img)[1]["desbloqueada"] is True


def test_imagen_diminuta_no_se_mide():
    assert jpeg.blocosidad(np.zeros((20, 20), np.uint8)) == 1.0


# --- vuelta 2: desbloqueo de borde y lectura escalonada --------------------------------------------------------------

def _trazo_fino(alto=160, ancho=200):
    """Rayas verticales de 1 px (letra más fina que el bloque) sobre papel claro."""
    img = np.full((alto, ancho), 240, np.uint8)
    img[:, 3::6] = 150
    return img


def test_desbloqueo_borde_no_toca_el_interior_del_bloque():
    img = _trazo_fino()
    salida = jpeg.desbloqueo_borde(img)
    interior = (np.arange(img.shape[1]) % 8 >= 3) & (np.arange(img.shape[1]) % 8 <= 4)
    assert np.array_equal(salida[:, interior], img[:, interior])


def test_desbloqueo_borde_baja_la_blocosidad_y_conserva_forma():
    img = _jpeg(_pagina(), 3)
    salida = jpeg.desbloqueo_borde(img)
    assert salida.shape == img.shape and salida.dtype == img.dtype
    assert jpeg.blocosidad(salida) < jpeg.blocosidad(img)


def test_desbloqueo_borde_color_conserva_forma():
    img = cv2.cvtColor(_jpeg(_pagina(), 5), cv2.COLOR_GRAY2BGR)
    assert jpeg.desbloqueo_borde(img).shape == img.shape


def test_desbloqueo_borde_respeta_el_borde_real_de_tinta():
    """Un salto grande en la frontera de la rejilla es borde de tinta, no bloque: no se suaviza."""
    img = np.full((64, 64), 235, np.uint8)
    img[:, 8:16] = 30
    salida = jpeg.desbloqueo_borde(img)
    assert np.array_equal(salida, img)


def test_alto_letra_distingue_tamanos():
    chica, grande = np.full((300, 600), 240, np.uint8), np.full((300, 600), 240, np.uint8)
    for y in range(40, 280, 40):
        cv2.putText(chica, "Contrato clausula numero", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 40, 1)
        cv2.putText(grande, "Contrato clausula numero", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 40, 2)
    assert 0 < jpeg.alto_letra(chica) < jpeg.alto_letra(grande)


@pytest.mark.parametrize("valor,esperado", [("", None), ("0", None), ("off", None), ("conf", (0.0, 1.01)),
                                            ("conf:0.1:0.9", (0.1, 0.9)), ("medium", (1e9, 1e9))])
def test_rec2_modo(monkeypatch, valor, esperado):
    monkeypatch.setenv("LEGERE_JPEG_REC2", valor)
    assert jpeg.rec2_modo() == esperado


def test_recorte_grafico_no_hereda_la_bandera_del_hilo(monkeypatch):
    from types import SimpleNamespace

    from legereocr import api

    vistas = []
    leg = object.__new__(api.Legere)
    monkeypatch.setattr(leg, "_verificar_abierto", lambda: None, raising=False)
    monkeypatch.setattr(leg, "_ocr_nucleo", lambda img, dpi: (vistas.append(api._JPEG_BLOQUES.get()),
                                                              SimpleNamespace(todas=[]))[1], raising=False)
    ficha = api._JPEG_BLOQUES.set(True)
    try:
        assert leg._ocr_recorte_grafico(np.full((40, 120, 3), 255, np.uint8)) == []
        assert vistas == [False]
        assert api._JPEG_BLOQUES.get() is True
    finally:
        api._JPEG_BLOQUES.reset(ficha)
