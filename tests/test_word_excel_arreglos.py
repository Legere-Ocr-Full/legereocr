"""Arreglos de la verificación independiente de Word/Excel: figuras, papel, monoespaciada, distancias."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from legereocr.salidas import figuras_doc as F
from legereocr.salidas.maqueta import _ancho_arial, _es_monoespaciada
from legereocr.salidas.word import _factor, _papel_por_pixeles
from legereocr.tipos import Linea, Palabra


def _norm_con(dibujar, alto=600, ancho=800):
    norm = np.full((alto, ancho), 255, np.uint8)
    dibujar(norm)
    return norm


def test_ajustar_a_tinta_recupera_el_filete_exterior_de_un_logo():
    cruda = np.zeros((300, 400), np.uint8)
    cruda[100:160, 100:260] = 255            # relleno
    cruda[100:160, 100:260][3:-3, 3:-3] = 0  # hueco blanco de 3 px dentro del filete
    cruda[106:154, 106:254] = 255            # relleno interior
    abierta = (106.0, 106.0, 254.0, 154.0)   # lo que dejó la apertura: sin el filete
    caja = F._ajustar_a_tinta(abierta, cruda)
    assert caja[:2] == (100.0, 100.0) and caja[2:] == (260.0, 160.0)


def test_layout_directo_acepta_la_region_cubierta_por_una_palabra_floja():
    norm = _norm_con(lambda n: n.__setitem__((np.s_[100:240], np.s_[100:240]), 60))
    reglas = np.zeros_like(norm)
    pal = [Palabra("E", (100.0, 100.0, 240.0, 240.0), 0.79)]
    reg = [SimpleNamespace(caja=(90.0, 90.0, 250.0, 250.0), clase="header_image", confianza=0.8)]
    c = F._cands_layout_directas(reg, norm, reglas, pal, [], [], 600, 800)
    assert len(c) == 1 and c[0].caja == (100.0, 100.0, 240.0, 240.0) and c[0].origen == "layout_dir"


def test_layout_directo_ignora_regiones_con_texto_firme():
    norm = _norm_con(lambda n: n.__setitem__((np.s_[100:240], np.s_[100:240]), 60))
    reglas = np.zeros_like(norm)
    pal = [Palabra("uno", (100.0, 100.0, 170.0, 130.0), 1.0), Palabra("dos", (100.0, 140.0, 170.0, 170.0), 1.0)]
    reg = [SimpleNamespace(caja=(90.0, 90.0, 250.0, 250.0), clase="image", confianza=0.9)]
    assert F._cands_layout_directas(reg, norm, reglas, pal, [], [], 600, 800) == []


def test_fusionar_une_las_dos_mitades_de_un_logo_que_se_solapan():
    a = F._Cand((100.0, 100.0, 150.0, 200.0), "layout")
    b = F._Cand((130.0, 100.0, 175.0, 200.0), "layout")
    assert len(F._fusionar([a, b])) == 1


def test_a5_sin_dpi_no_sale_a4():
    assert _papel_por_pixeles((1166, 1654)) == (419.5, 595.3)      # A5 a 200 ppp
    assert _papel_por_pixeles((1654, 2339)) == (595.3, 841.9)      # A4 a 200 ppp
    assert _papel_por_pixeles((1234, 777)) is None
    pag = SimpleNamespace(ancho=1166, alto=1654, diagnostico={})
    assert abs(_factor(pag, False, (1166, 1654)) * 1166 - 419.5) < 0.1


def test_oficio_sin_dpi_conserva_su_papel():
    assert _papel_por_pixeles((1701, 2602)) == (612.3, 935.4)      # oficio 216 x 330 mm a 200 ppp
    assert _papel_por_pixeles((2550, 3900)) == (612.3, 935.4)      # a 300 ppp
    assert _papel_por_pixeles((1700, 2800)) == (612.0, 1008.0)     # legal a 200 ppp
    pag = SimpleNamespace(ancho=1701, alto=2602, diagnostico={})
    assert abs(_factor(pag, False, (1701, 2602)) * 1701 - 612.3) < 0.1
    pag2 = SimpleNamespace(ancho=1500, alto=2293, diagnostico={})                # oficio a un ppp no común: por proporción
    assert abs(_factor(pag2, False, None) * 1500 - 612.3) < 0.1


def test_pdf_enorme_se_acota_a_los_limites_de_word():
    pag = SimpleNamespace(ancho=2261, alto=3200, diagnostico={"dpi_efectivo": 72.0})
    assert max(pag.ancho, pag.alto) * _factor(pag, True) <= 1500.0 + 1e-6


def _linea(texto_palabras, ancho_letra):
    x, ps = 10.0, []
    for t in texto_palabras:
        w = ancho_letra(t)
        ps.append(Palabra(t, (x, 0.0, x + w, 20.0), 1.0))
        x += w + 10.0
    return Linea(texto=" ".join(texto_palabras), caja=(10.0, 0.0, x, 20.0), confianza=1.0, palabras=ps)


def test_detecta_monoespaciada_y_no_proporcional():
    textos = ["contrato", "recibido", "municipio", "documento", "entrega", "plazo"]
    mono = SimpleNamespace(lineas=[_linea(textos[k:] + textos[:k], lambda t: 17.0 * len(t)) for k in range(6)])
    prop = SimpleNamespace(lineas=[_linea(textos[k:] + textos[:k], lambda t: 40.0 * _ancho_arial(t, False)) for k in range(6)])
    assert _es_monoespaciada(mono) is True
    assert _es_monoespaciada(prop) is False
