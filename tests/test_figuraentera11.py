"""Figura entera, vuelta 11: el texto rodea la figura entera (wrapSquare) solo si hay un bloque de texto a su lado, la regla de un
borde dentro de una figura suelta no se inventa y el nucleo de corte es estricto por todos los lados."""
from __future__ import annotations

import io
from types import SimpleNamespace

import legereocr.salidas.figuras_doc as fd
from legereocr.salidas import maqueta as Q
from legereocr.salidas.maqueta import FiguraM, Parrafo
from legereocr.salidas.maqueta import Renglon


def _ent(x=300.0, y0=100.0, ancho=150.0, alto=120.0):
    return FiguraM(figura=SimpleNamespace(entera=True, png=b"", alt="", caja=(0, 0, 1, 1)), ancho=ancho, alto=alto,
                   x=x, y0=y0, flotante=True)


def _par(y0, n=1, izq=0.0, der=0.0):
    return Parrafo(renglones=[Renglon(tramos=[]) for _ in range(n)], sangria_izq=izq, sangria_der=der, y0=y0, alto=10.0 * n)


def _ln(x0, y0, x1, y1, t="texto"):
    return SimpleNamespace(texto=t, caja=(x0, y0, x1, y1))


def _ent_px(x0=300.0, y0=100.0, x1=450.0, y1=220.0):
    f = _ent(x=x0, y0=y0, ancho=x1 - x0, alto=y1 - y0)
    f.figura.caja = (x0, y0, x1, y1)
    return f


def test_rodeo_con_bloque_de_texto_al_lado_en_el_original():
    # prueba reemplazada (vuelta 12): antes se decidia con los parrafos de la maqueta; ahora con los renglones del original
    f = _ent_px()
    lineas = [_ln(50, 100 + 15 * k, 280, 112 + 15 * k) for k in range(6)]
    Q._marcar_rodeo([f], [_par(100.0, 5)], 50.0, 500.0, lineas, 1.0, 800.0, 0.0)
    assert f.rodea


def test_rodeo_no_con_un_rotulo_suelto():
    f = _ent_px()
    Q._marcar_rodeo([f], [_par(110.0, 1)], 50.0, 500.0, [_ln(50, 110, 280, 122)], 1.0, 800.0, 0.0)
    assert not f.rodea


def test_rodeo_no_si_el_texto_esta_debajo_en_el_original_aunque_la_maqueta_lo_suba():
    f = _ent_px()
    debajo = [_ln(50, 240 + 15 * k, 450, 252 + 15 * k) for k in range(6)]        # debajo de la figura (y1=220)
    Q._marcar_rodeo([f], [_par(100.0, 6)], 50.0, 500.0, debajo, 1.0, 800.0, 0.0)  # la maqueta lo deriva hacia arriba
    assert not f.rodea


def test_rodeo_no_cuenta_texto_dentro_de_la_figura():
    f = _ent_px()
    dentro = [_ln(310, 100 + 15 * k, 440, 112 + 15 * k) for k in range(6)]
    Q._marcar_rodeo([f], [_par(100.0, 6)], 50.0, 500.0, dentro, 1.0, 800.0, 0.0)
    assert not f.rodea


def test_rodeo_cuenta_renglones_sueltos_juntos():
    f = _ent_px()
    lineas = [_ln(50, 100 + 30 * k, 280, 112 + 30 * k) for k in range(4)]
    Q._marcar_rodeo([f], [_par(100.0), _par(112.0), _par(124.0), _par(136.0)], 50.0, 500.0, lineas, 1.0, 800.0, 0.0)
    assert f.rodea


def test_red_de_paginas_quita_el_rodeo_si_la_pagina_no_cabe():
    f = _ent_px()
    lineas = [_ln(50, 100 + 15 * k, 280, 112 + 15 * k) for k in range(6)]
    pars = [_par(100.0, 12)]                                # el parrafo ancho llena la pagina hasta el pie
    Q._marcar_rodeo([f], pars, 50.0, 500.0, lineas, 1.0, 220.0, 0.0)
    assert not f.rodea


def test_anclar_flotante_usa_wrapsquare_solo_si_rodea(monkeypatch):
    from docx import Document
    from PIL import Image
    from legereocr.salidas import word as W

    buf = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(buf, "PNG")
    for rodea, esperado in ((True, "wrapSquare"), (False, "wrapNone")):
        f = _ent()
        f.figura.png = buf.getvalue()
        f.rodea = rodea
        doc = Document()
        W._anclar_flotante(doc.add_paragraph(), f)
        assert esperado in doc.element.xml
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_RODEO", "0")
    f = _ent()
    f.figura.png = buf.getvalue()
    f.rodea = True
    doc = Document()
    W._anclar_flotante(doc.add_paragraph(), f)
    assert "wrapSquare" not in doc.element.xml


def test_nucleo_estricto_es_estricto_por_todos_los_lados():
    palabra = (2062.0, 805.0, 2114.0, 859.0)                       # un digito asoma 5 px por la derecha de una caja que acaba en 2109
    caja = fd._sin_cortes((1167.0, 315.0, 2109.0, 894.0), [palabra], 3200, 3200)
    assert caja is not None and caja[2] >= 2114.0


def test_entera_en_flujo_que_llega_al_pie_se_encoge_para_no_abrir_pagina():
    f = _ent(x=0.0, y0=450.0, ancho=300.0, alto=318.0)
    f.flotante = False
    Q._caber_enteras_en_flujo([f], 768.0, 0.0)
    assert f.y0 + f.alto <= 768.0 - Q._PIE_PAGINA_PT + 1e-6
    assert abs(f.ancho / f.alto - 300.0 / 318.0) < 1e-9          # proporcional


def test_entera_en_flujo_que_cabe_no_se_toca_ni_si_exigiria_encoger_demasiado():
    a = _ent(x=0.0, y0=100.0, ancho=300.0, alto=200.0)
    a.flotante = False
    b = _ent(x=0.0, y0=100.0, ancho=300.0, alto=800.0)              # exigiria < 0.85: se deja como esta
    b.flotante = False
    Q._caber_enteras_en_flujo([a, b], 768.0, 0.0)
    assert (a.ancho, a.alto) == (300.0, 200.0) and (b.ancho, b.alto) == (300.0, 800.0)
