"""Línea fusionada por guion (``post.fusionar``): los escritores que colocan por geometría emiten sus renglones.

La línea fusionada trae texto des-guionado pero ``caja`` de DOS renglones y palabras en dos filas. Sintético, sin modelos.
"""
from __future__ import annotations

import pypdfium2 as pdfium

from legereocr.salidas import pdf_transcrito
from legereocr.salidas.layout_texto import layout_texto_pagina
from legereocr.salidas._comun import renglones, renglones_de
from legereocr.salidas.maqueta import _fragmentos
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

R1 = ["Aqui", "se", "concentra", "por", "evap-"]
R2 = ["orator", "hasta", "un", "ml", "final"]


def _palabras(textos, y0, alto=40, x0=100, paso=150):
    return [Palabra(texto=t, caja=(x0 + i * paso, y0, x0 + i * paso + 130, y0 + alto), confianza=0.95)
            for i, t in enumerate(textos)]


def _simple(textos, y0):
    pals = _palabras(textos, y0)
    return Linea(texto=" ".join(textos), caja=(100, y0, pals[-1].caja[2], y0 + 40), confianza=0.95, palabras=pals)


def _fusionada(y0=200):
    p1, p2 = _palabras(R1, y0), _palabras(R2, y0 + 45)
    texto = " ".join(R1[:-1]) + " evaporator " + " ".join(R2[1:])       # des-guionado
    return Linea(texto=texto, caja=(100, y0, 100 + 4 * 150 + 130, y0 + 85), confianza=0.9,
                 palabras=p1 + p2, orden=1)


def _pagina() -> Pagina:
    lineas = [_simple(["Primera", "linea", "normal", "aqui", "va"], 100), _fusionada(200),
              _simple(["Ultima", "linea", "normal", "del", "texto"], 340)]
    return Pagina(indice=0, ancho=1000, alto=600, lineas=lineas, transformacion=Transformacion(),
                  diagnostico={"dpi_efectivo": 200.0}, bloques=[])


def test_renglones_parte_la_fusionada_en_orden():
    ln = _fusionada()
    r = renglones(ln)
    assert [x.texto for x in r] == [" ".join(R1), " ".join(R2)]
    assert r[0].caja[3] <= r[1].caja[1] + 1 and r[0].caja[3] - r[0].caja[1] == 40
    assert all(x.orden == 1 and x.confianza == 0.9 for x in r)


def test_renglones_devuelve_el_mismo_objeto_si_no_hay_que_partir():
    simple = _simple(R1, 100)
    assert renglones(simple)[0] is simple and len(renglones(simple)) == 1
    sin_palabras = Linea(texto="x y", caja=(0, 0, 10, 10), confianza=1.0, palabras=[])
    assert renglones(sin_palabras) == [sin_palabras]
    pag = _pagina()
    assert renglones_de([pag.lineas[0], pag.lineas[2]])[0] is pag.lineas[0]


def test_renglones_tolera_inclinacion_suave():
    pals = [Palabra(texto=f"p{i}", caja=(i * 100, i * 4, i * 100 + 90, i * 4 + 40), confianza=0.9) for i in range(12)]
    ln = Linea(texto=" ".join(p.texto for p in pals), caja=(0, 0, 1190, 84), confianza=0.9, palabras=pals)
    assert renglones(ln) == [ln]


def test_layout_texto_no_intercala_los_renglones():
    filas = layout_texto_pagina(_pagina()).splitlines()
    sin_vacias = [f for f in filas if f.strip()]
    assert sin_vacias[1].split() == R1
    assert sin_vacias[2].split() == R2


def test_maqueta_word_emite_un_fragmento_por_renglon():
    frags = _fragmentos(_pagina(), [], None, 0.36)
    textos = [f.texto for f in frags]
    assert " ".join(R1) in textos and " ".join(R2) in textos


def test_pdf_transcrito_no_estira_la_letra_ni_intercala(tmp_path):
    salida = tmp_path / "t.pdf"
    doc = Documento(paginas=[_pagina()], ruta="sintetico", version_pipeline="test")
    pdf_transcrito(doc, salida)
    pdf = pdfium.PdfDocument(str(salida))
    try:
        pag = pdf[0]
        tp = pag.get_textpage()
        texto = " ".join(tp.get_text_range().replace("\ufffe", "").split())
        assert " ".join(R1).replace("- ", "") in texto.replace("- ", "") or "evap" in texto
        i1, i2 = texto.find("orator"), texto.find("hasta")
        assert 0 <= i1 < i2                                    # orden de lectura: sin intercalar
        altos = []
        for k in range(tp.count_rects()):
            x0, y0, x1, y1 = tp.get_rect(k)
            altos.append(y1 - y0)
        esc_pt = 72.0 / 200.0
        assert max(altos) <= 1.3 * 40 * esc_pt * 1.35      # letra ligada al renglón (40 px), no a los 85 px de la unión
    finally:
        pdf.close()
