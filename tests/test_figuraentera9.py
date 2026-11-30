"""Figura entera, novena vuelta: una tabla no pasa a imagen, la banda con la figura sobrevive a un rotulo del margen, la
guarda de pagina (letra diminuta, figuras perdidas) y firmado que cuenta igual con la variable en 1."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

import legereocr.firmado as fm
import legereocr.salidas.figuras_doc as fd
import legereocr.salidas.word as W
from legereocr.salidas import maqueta as Q
from legereocr.salidas.maqueta import Banda, Columna, Parrafo, Renglon, Tramo
from legereocr.tablas.detector import RegionLayout
from legereocr.tipos import Palabra


def _tabla(filas, cols, x0=100.0, y0=100.0, conf=0.95, num=False):
    """Palabras de una tabla de ``filas`` x ``cols``: columnas separadas por huecos de varias alturas."""
    pals = []
    for i in range(filas):
        for j in range(cols):
            x = x0 + j * 160.0
            y = y0 + i * 40.0
            pals.append(Palabra(str(10 + i * cols + j) if num else f"celda{i}{j}", (x, y, x + 90.0, y + 24.0), conf))
    return pals


def _vacio(n=300):
    return np.full((n, n), 255, np.uint8)


def test_texto_tabular_con_region_table_del_layout_no_es_figura():
    reg = (80.0, 80.0, 600.0, 400.0)
    pals = _tabla(4, 3, num=True)
    todas = [RegionLayout("table", 15, 0.28, reg), RegionLayout("image", 3, 0.5, reg)]
    assert fd._hay_tabla_en_figura(reg, todas, pals, _vacio())            # layout (aun debil) + filas tabulares


def test_racha_de_renglones_tabulares_basta_sin_layout():
    reg = (80.0, 80.0, 600.0, 400.0)
    assert fd._hay_tabla_en_figura(reg, [], _tabla(5, 3), _vacio())
    assert not fd._hay_tabla_en_figura(reg, [], _tabla(2, 3), _vacio())    # dos renglones y sin layout: no alcanza


def test_rotulos_sueltos_de_un_grafico_no_son_tabla():
    reg = (80.0, 80.0, 600.0, 400.0)
    pals = [Palabra(t, (100.0 + 90 * k, 330.0, 150.0 + 90 * k, 354.0), 0.95) for k, t in enumerate(("2019", "2020", "2021", "2022"))]
    pals += [Palabra(t, (40.0, 100.0 + 60 * k, 90.0, 124.0), 0.95) for k, t in enumerate(("bajo", "medio", "alto", "tope", "max"))]
    todas = [RegionLayout("chart", 4, 0.6, reg)]
    assert not fd._hay_tabla_en_figura(reg, todas, pals, _vacio())
    # con una region table de poca confianza pero SIN renglones tabulares tampoco
    assert not fd._hay_tabla_en_figura(reg, todas + [RegionLayout("table", 15, 0.25, reg)], pals, _vacio())


def test_la_compuerta_de_tabla_se_apaga_con_la_variable(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_TABLA", "0")
    assert not fd._tabla_activa()
    monkeypatch.delenv("LEGERE_FIGURA_ENTERA_TABLA")
    assert fd._tabla_activa()


def test_region_de_tabla_con_figura_entera_sale_como_texto(monkeypatch):
    """Extremo a extremo: una region ``image`` con texto en filas y columnas y una ``table`` debil encima no sale entera."""
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img = Image.new("RGB", (1200, 1600), (250, 250, 250))
    d = ImageDraw.Draw(img)
    pals = []
    for p in _tabla(5, 3, x0=200.0, y0=300.0, num=True):
        d.rectangle(tuple(int(v) for v in p.caja), fill=(40, 40, 40))
        pals.append(p)
    d.ellipse((800, 300, 1000, 500), outline=(20, 20, 20), width=6)          # un grafico al lado
    lineas = [SimpleNamespace(texto=p.texto, caja=p.caja, confianza=p.confianza, palabras=[p]) for p in pals]
    pagina = SimpleNamespace(lineas=lineas, ancho=1200, alto=1600, indice=0)
    reg = (150.0, 260.0, 1050.0, 560.0)
    regiones = [RegionLayout("image", 3, 0.6, reg), RegionLayout("table", 15, 0.3, reg)]
    monkeypatch.setattr(fd, "_regiones_layout_todas", lambda *a, **k: regiones)
    figs = fd.figuras_de_pagina(pagina, np.asarray(img)[:, :, ::-1].copy(), [], modelos_dir="no/existe")
    assert not any(f.entera for f in figs)


def test_entera_false_por_llamada_ignora_la_variable(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img = Image.new("RGB", (1200, 1600), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.rectangle((200, 300, 900, 700), outline=(20, 20, 20), width=3)
    d.line([(210, 650), (400, 560), (600, 580), (890, 330)], fill=(180, 30, 30), width=5)
    pagina = SimpleNamespace(lineas=[], ancho=1200, alto=1600, indice=0)
    monkeypatch.setattr(fd, "_regiones_layout_todas", lambda *a, **k: [RegionLayout("chart", 18, 0.7, (150.0, 250.0, 950.0, 750.0))])
    cache: dict = {}
    con = fd.figuras_de_pagina(pagina, np.asarray(img)[:, :, ::-1].copy(), [], modelos_dir="no/existe", cache_layout=cache)
    assert any(f.entera for f in con) and "todas" in cache
    monkeypatch.setattr(fd, "_regiones_layout_todas", lambda *a, **k: pytest.fail("el layout se repitio"))
    sin = fd.figuras_de_pagina(pagina, np.asarray(img)[:, :, ::-1].copy(), [], modelos_dir="no/existe",
                               entera=False, cache_layout=cache)
    assert not any(f.entera for f in sin)


def _it(tipo, x0, x1, y0=0.0, y1=10.0, entera=False):
    return Q._It(tipo, SimpleNamespace(entera=entera), x0, y0, x1, y1)


def test_banda_con_figura_entera_une_el_rotulo_del_margen_a_su_vecino(monkeypatch):
    monkeypatch.setattr(Q, "_region", lambda c, ext, ctx, nivel: list(c))
    ctx = SimpleNamespace(em=10.0, esc=1.0)
    rotulo = [_it("t", 5.0, 20.0)]                          # texto vertical del margen: fuera de ext
    texto = [_it("t", 110.0, 400.0)]
    figura = [_it("f", 450.0, 600.0, entera=True)]
    banda = Q._banda([rotulo, texto, figura], (100.0, 620.0), ctx, 0)
    assert banda is not None and len(banda.columnas) == 2
    sin = [_it("f", 450.0, 600.0, entera=False)]
    assert Q._banda([rotulo, texto, sin], (100.0, 620.0), ctx, 0) is None       # sin figura entera, como siempre


def _par(texto, tam):
    return Parrafo(renglones=[Renglon([Tramo(texto, tam, False)])])


def _fig(clase, caja, entera=False):
    return SimpleNamespace(clase=clase, caja=caja, entera=entera)


def _maqueta(*pars):
    return SimpleNamespace(elementos=list(pars))


def _con_maquetas(monkeypatch, m_sin, m_con):
    monkeypatch.setattr(W, "_casillas_de_pagina", lambda *a, **k: None)
    monkeypatch.setattr(W, "preparar", lambda *a, **k: None)          # decima vuelta: la guarda mide con preparar y reusa lo medido
    monkeypatch.setattr(W, "maquetar", lambda pagina, tablas, figs, **k: m_con if any(getattr(f, "entera", False) for f in figs) else m_sin)


def test_guarda_rechaza_la_entera_que_encoge_el_texto(monkeypatch):
    sin = [_fig("logo", (0, 0, 100, 100))]
    con = [_fig("grafico", (0, 0, 120, 120), entera=True)]
    _con_maquetas(monkeypatch, _maqueta(_par("a" * 400, 8.5)), _maqueta(_par("a" * 400, 4.0)))
    assert not W._entera_aceptable(None, None, 1.0, [], con, sin)
    _con_maquetas(monkeypatch, _maqueta(_par("a" * 400, 8.5)), _maqueta(_par("a" * 400, 8.5)))
    assert W._entera_aceptable(None, None, 1.0, [], con, sin)


def test_guarda_rechaza_la_entera_que_pierde_una_figura_o_una_firma(monkeypatch):
    _con_maquetas(monkeypatch, _maqueta(), _maqueta())
    sin = [_fig("firma", (0, 0, 100, 100)), _fig("logo", (500, 500, 600, 600))]
    con = [_fig("grafico", (400, 400, 700, 700), entera=True)]
    assert not W._entera_aceptable(None, None, 1.0, [], con, sin)           # la firma no esta en la salida entera
    con.append(_fig("firma", (0, 0, 100, 100)))
    assert W._entera_aceptable(None, None, 1.0, [], con, sin)


def test_firmado_cuenta_sin_la_figura_entera(monkeypatch):
    visto = {}

    def falso(pagina, imagen, cajas, **k):
        visto.update(k)
        return []
    monkeypatch.setattr(fd, "figuras_de_pagina", falso)
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    pagina = SimpleNamespace(diagnostico={}, lineas=[], ancho=10, alto=10)
    fm.analizar_figuras(pagina, np.full((10, 10, 3), 255, np.uint8))
    assert visto.get("entera") is False
