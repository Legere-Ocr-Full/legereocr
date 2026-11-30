"""Figura entera (figuras_doc): una región chart/image del layout sale en UN recorte con su texto de dentro."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import legereocr.salidas.figuras_doc as fd
from legereocr.salidas.figuras_doc import figuras_de_pagina
from legereocr.tablas.detector import RegionLayout
from legereocr.tipos import Linea, Palabra

ANCHO, ALTO = 1200, 1600


def _f(tam):
    return ImageFont.load_default(size=tam)


def _pal(draw, palabras, xy, texto, tam=26, conf=0.97):
    draw.text(xy, texto, fill=(20, 20, 20), font=_f(tam))
    b = draw.textbbox(xy, texto, font=_f(tam))
    palabras.append(Palabra(texto, tuple(map(float, b)), conf))
    return b


def _pagina(palabras):
    lineas = [Linea(texto=p.texto, caja=p.caja, confianza=p.confianza, palabras=[p]) for p in palabras]
    return SimpleNamespace(lineas=lineas, ancho=ANCHO, alto=ALTO, indice=0)


def _grafico(draw, palabras):
    """Ejes con marcas numeradas a la izquierda y a la derecha, curva, título vertical ausente y leyenda."""
    draw.rectangle((200, 300, 900, 700), outline=(20, 20, 20), width=3)
    draw.line([(210, 650), (400, 560), (600, 580), (890, 330)], fill=(180, 30, 30), width=5)
    draw.line([(210, 600), (500, 500), (890, 420)], fill=(30, 60, 170), width=5)
    for k, v in enumerate(("0", "500", "1000", "1500", "2000")):
        _pal(draw, palabras, (150, 660 - k * 85), v, tam=22)
        _pal(draw, palabras, (915, 660 - k * 85), v, tam=22)
    _pal(draw, palabras, (230, 725), "Meters", tam=24)
    _pal(draw, palabras, (330, 725), "AGL", tam=24)
    _pal(draw, palabras, (700, 725), "Serie", tam=24)
    return (140, 290, 960, 760)


def _correr(img, palabras, regiones):
    fd._regiones_layout_todas = lambda *a, **k: regiones
    return figuras_de_pagina(_pagina(palabras), np.asarray(img)[:, :, ::-1].copy(), [],
                             modelos_dir="no/existe", perfil=None)


@pytest.fixture(autouse=True)
def _restaurar(monkeypatch):
    orig = fd._regiones_layout_todas
    yield
    fd._regiones_layout_todas = orig


def _lienzo():
    img = Image.new("RGB", (ANCHO, ALTO), (250, 250, 250))
    return img, ImageDraw.Draw(img)


def test_grafico_con_ejes_y_leyenda_sale_en_un_recorte(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = _grafico(draw, palabras)
    figs = _correr(img, palabras, [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))])
    assert len(figs) == 1
    f = figs[0]
    assert f.entera and f.clase == "grafico"
    x0, y0, x1, y1 = f.caja
    assert x0 <= 155 and y0 <= 300 and x1 >= 940 and y1 >= 745                 # eje, números y leyenda dentro
    assert len(f.palabras) == len(palabras)                                     # ninguna se teclea aparte
    assert "AGL" in f.alt and "2000" in f.alt


def test_el_pie_de_figura_se_sigue_tecleando_debajo(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = _grafico(draw, palabras)
    pie = [_pal(draw, palabras, (200 + 120 * k, 820), t, tam=26) for k, t in enumerate(("Figura", "uno", "trayectoria"))]
    caja_pie = (min(b[0] for b in pie) - 4, 810, max(b[2] for b in pie) + 4, 860)
    figs = _correr(img, palabras, [RegionLayout("chart", 18, 0.71, tuple(map(float, region))),
                                   RegionLayout("figure_title", 6, 0.8, tuple(map(float, caja_pie)))])
    assert len(figs) == 1 and figs[0].entera
    assert figs[0].caja[3] < 810
    dentro = {p.texto for p in figs[0].palabras}
    assert not {"Figura", "uno", "trayectoria"} & dentro


def test_parrafo_marcado_image_por_error_sigue_tecleado(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    for r in range(6):
        for k in range(9):
            _pal(draw, palabras, (150 + k * 105, 300 + r * 48), f"palabra{k}", tam=24)
    region = (130, 280, 1130, 600)
    figs = _correr(img, palabras, [RegionLayout("image", 0, 0.9, tuple(map(float, region)))])
    assert not any(f.entera for f in figs)


def test_la_figura_entera_se_apaga_con_la_variable(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "0")
    img, draw = _lienzo()
    palabras: list = []
    region = _grafico(draw, palabras)
    figs = _correr(img, palabras, [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))])
    assert not any(f.entera for f in figs)


def test_region_image_dentro_de_una_tabla_del_layout_no_es_figura_entera(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = tuple(map(float, _grafico(draw, palabras)))
    figs = _correr(img, palabras, [RegionLayout("image", 0, 0.45, region), RegionLayout("table", 8, 0.6, region)])
    assert not any(f.entera for f in figs)


def test_pagina_de_columnas_conserva_el_camino_de_siempre(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = tuple(map(float, _grafico(draw, palabras)))
    columnas = [RegionLayout("text", 2, 0.3, (40 + k * 380, 800, 380 + k * 380, 1500)) for k in range(3)]
    figs = _correr(img, palabras, [RegionLayout("chart", 18, 0.71, region)] + columnas)
    assert not any(f.entera for f in figs)
