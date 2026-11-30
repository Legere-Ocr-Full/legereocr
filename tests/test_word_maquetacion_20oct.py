"""Arreglos de maquetación de Word (20-oct-2026): columnas de prosa, negrita falsa y logo partido por su palabra."""
from __future__ import annotations

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
cv2 = pytest.importorskip("cv2")

from legereocr.salidas import figuras_doc  # noqa: E402
from statistics import median

from legereocr.salidas.maqueta import (Banda, Parrafo, _columnas_de_texto, _Ctx, _It,  # noqa: E402
                                        maquetar, preparar)  # noqa: E402
from tests.test_maqueta import ESC, _Lienzo, _todos  # noqa: E402

PALABRAS = ("comite obra acta pago meta plazo rubro gasto valor cuenta informe ingreso entrega servicio "
            "contrato proyecto avance control reunion").split()


def _columna(c, x, ancho_px, nlineas, pt, semilla):
    rng = np.random.default_rng(semilla)
    base_y = 400
    for k in range(nlineas):
        pals = []
        while True:
            w = PALABRAS[int(rng.integers(len(PALABRAS)))]
            tent = pals + [w]
            from tests.test_maqueta import _fuente
            if _fuente(pt).getlength(" ".join(tent)) > ancho_px and pals:
                break
            pals = tent
        c.linea(c.texto(x, base_y + k * 44, pals, pt))


def _pagina_columnas(n, medianil_pt):
    c = _Lienzo()
    medianil = medianil_pt / ESC
    ancho = (1654 - 300 - medianil * (n - 1)) / n
    for k in range(n):
        _columna(c, 150 + k * (ancho + medianil), ancho, 12, 10, 70000 + k)
    return c.pagina()


@pytest.mark.parametrize("n,medianil", [(2, 12), (2, 30), (3, 16), (3, 40)])
def test_columnas_de_prosa_con_medianil_estrecho_son_una_banda(n, medianil):
    pag, img = _pagina_columnas(n, medianil)
    m = maquetar(pag, [], [], esc=ESC, imagen=img)
    bandas = [e for e in m.elementos if isinstance(e, Banda)]
    assert len(bandas) == 1 and len(bandas[0].columnas) == n
    assert all(sum(isinstance(e, Parrafo) for e in col.elementos) >= 1 for col in bandas[0].columnas)


def test_tabla_sin_reglas_con_tabuladores_no_se_vuelve_columnas():
    c = _Lienzo()
    for k in range(12):
        fila = c.texto(150, 400 + k * 44, [f"Item{k}"], 10) + c.texto(330, 400 + k * 44, ["120"], 10) \
            + c.texto(480, 400 + k * 44, ["3.500,00"], 10)
        c.linea(fila)
    pag, img = c.pagina()
    prep = preparar(pag, [], [], esc=ESC, imagen=img)
    its = [_It("t", f, f.x0, f.y0, f.x1, f.y1) for f in prep.frags]
    assert _columnas_de_texto(its, _Ctx(esc=ESC, em=median(f.em for f in prep.frags))) is None


def test_lista_de_una_columna_no_se_parte():
    c = _Lienzo()
    _columna(c, 150, 1300, 14, 10, 70100)
    pag, img = c.pagina()
    m = maquetar(pag, [], [], esc=ESC, imagen=img)
    assert not any(isinstance(e, Banda) for e in m.elementos)


def test_renglones_con_pocos_ascendentes_no_salen_en_negrita():
    c = _Lienzo()
    # renglones sin altas y anchos: el tope de la tinta no debe subestimar el tamaño
    for k in range(6):
        c.linea(c.texto(150, 800 + k * 44, ["meso aeuro ruino ocaso mucum amor"] * 3, 10))
    pag, img = c.pagina()
    m = maquetar(pag, [], [], esc=ESC, imagen=img)
    tramos = [t for e in _todos(m.elementos) if isinstance(e, Parrafo) for r in e.renglones for t in r.tramos]
    assert tramos and not any(t.negrita for t in tramos)
    assert len({round(t.tam, 1) for t in tramos}) == 1


def test_logo_partido_por_su_palabra_firme_es_una_figura():
    from PIL import Image, ImageDraw, ImageFont
    from types import SimpleNamespace
    from tests.test_figuras_doc import _linea
    ancho, alto = 1700, 2200
    img = Image.new("RGB", (ancho, alto), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle((600, 160, 1100, 420), fill=(40, 40, 140))
    f = ImageFont.load_default(size=70)
    d.text((560, 250), "CONSTRUCTORA", fill=(255, 255, 255), font=f)
    x0, y0, x1, y1 = d.textbbox((560, 250), "CONSTRUCTORA", font=f)
    lineas = [_linea("CONSTRUCTORA", (x0, y0, x1, y1), 1.0)]
    pag = SimpleNamespace(lineas=lineas, ancho=ancho, alto=alto, indice=0)
    figs = figuras_doc.figuras_de_pagina(pag, cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR), [],
                                         modelos_dir="no/existe", perfil=None)
    logos = [g for g in figs if g.clase == "logo"]
    assert len(logos) == 1 and len(logos[0].palabras) == 1


def test_union_por_palabra_junta_dos_mitades_alineadas():
    from legereocr.salidas.figuras_doc import _Cand, _unir_por_palabra
    from legereocr.tipos import Palabra
    a = _Cand((100.0, 100.0, 500.0, 180.0), "tinta", None, 0.0)
    b = _Cand((100.0, 240.0, 500.0, 330.0), "tinta", None, 0.0)
    firme = Palabra("LOGOTIPO", (90.0, 170.0, 510.0, 250.0), 1.0)
    assert len(_unir_por_palabra([a, b], [firme])) == 1
    a2 = _Cand((100.0, 100.0, 500.0, 180.0), "tinta", None, 0.0)
    b2 = _Cand((100.0, 240.0, 500.0, 330.0), "tinta", None, 0.0)
    lejos = Palabra("x", (900.0, 170.0, 990.0, 250.0), 1.0)
    assert len(_unir_por_palabra([a2, b2], [lejos])) == 2


def test_titulo_en_negrita_de_tamano_unico_conserva_la_negrita():
    """Un título de un renglón (sin palabras de tamaño parecido) en negrita grande no pierde la negrita (verificación)."""
    c = _Lienzo()
    c.linea(c.texto(150, 300, ["Informe", "tecnico", "anual"], 18, bold=True))
    for k in range(10):
        c.linea(c.texto(150, 500 + k * 44, ["meso aeuro ruino ocaso mucum amor"] * 3, 10))
    pag, img = c.pagina()
    m = maquetar(pag, [], [], esc=ESC, imagen=img)
    tramos = [t for e in _todos(m.elementos) if isinstance(e, Parrafo) for r in e.renglones for t in r.tramos]
    grandes = [t for t in tramos if t.tam > 14]
    assert grandes and all(t.negrita for t in grandes)
    assert not any(t.negrita for t in tramos if t.tam <= 14)


def test_titulo_regular_grande_no_sale_en_negrita():
    c = _Lienzo()
    c.linea(c.texto(150, 300, ["Informe", "tecnico", "anual"], 18))
    for k in range(10):
        c.linea(c.texto(150, 500 + k * 44, ["meso aeuro ruino ocaso mucum amor"] * 3, 10))
    pag, img = c.pagina()
    m = maquetar(pag, [], [], esc=ESC, imagen=img)
    tramos = [t for e in _todos(m.elementos) if isinstance(e, Parrafo) for r in e.renglones for t in r.tramos]
    assert tramos and not any(t.negrita for t in tramos)
