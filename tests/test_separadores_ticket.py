"""Renglones separadores de ticket (``-----``, ``=====``): regla en Markdown y borde inferior en Word.

Sin modelos; todo sintético. ``LEGERE_SEPARADORES=0`` devuelve el comportamiento anterior."""
from __future__ import annotations

import numpy as np
import pytest

from legereocr.salidas.markdown import markdown_pagina
from legereocr.salidas.separadores import es_separador, reglas_en_texto
from legereocr.tipos import Linea, Pagina, Transformacion


def _l(texto, y):
    return Linea(texto=texto, caja=(100.0, float(y), 600.0, float(y + 30)), confianza=0.98, palabras=[])


def _pagina(textos):
    return Pagina(indice=0, ancho=800, alto=900, lineas=[_l(t, 40 + 45 * i) for i, t in enumerate(textos)],
                  transformacion=Transformacion())


@pytest.mark.parametrize("t", ["-----", "=========", "*****", ".....", "- - - - -", "----.-__", "_______", "-----------"])
def test_son_separadores(t):
    assert es_separador(t)


@pytest.mark.parametrize("t", ["---", "TOTAL 12.50", "a----", "-5.00", "...y luego", "1.000.000", "-- 3 --", "# # # #", "", "****", "**** ****", "**** **** ****"])
def test_no_son_separadores(t):
    assert not es_separador(t)


def test_texto_sin_separadores_es_identidad():
    t = "Cafe 3.50\nPan 1.20"
    assert reglas_en_texto(t) is t


def test_markdown_regla_y_sin_titulo_falso():
    md = markdown_pagina(_pagina(["TIENDA DEMO", "Cafe 3.50", "==========", "TOTAL 3.50"]))
    lineas = md.splitlines()
    assert "---" in lineas
    i = lineas.index("---")
    assert lineas[i - 1] == "" and lineas[i + 1] == ""          # sin renglón de texto pegado: no es título setext
    assert "==========" not in md and "Cafe 3.50" in md and "TOTAL 3.50" in md


def test_markdown_apagado_deja_el_texto(monkeypatch):
    monkeypatch.setenv("LEGERE_SEPARADORES", "0")
    md = markdown_pagina(_pagina(["Cafe 3.50", "----------", "TOTAL 3.50"]))
    assert "----------" in md


def test_word_borde_en_vez_de_texto(tmp_path):
    docx = pytest.importorskip("docx")
    from legereocr.salidas.word import documento_a_word
    from legereocr.tipos import Documento

    img = np.full((900, 800, 3), 255, np.uint8)
    doc = Documento(paginas=[_pagina(["TIENDA DEMO", "-------------", "TOTAL 3.50"])], ruta="x", version_pipeline="t")
    out = tmp_path / "t.docx"
    documento_a_word(doc, out, {0: img})
    d = docx.Document(str(out))
    textos = [p.text for p in d.paragraphs]
    assert not any("-----" in t for t in textos) and any("TOTAL" in t for t in textos)
    n_bordes = sum(1 for p in d.paragraphs if p._p.pPr is not None and p._p.pPr.find(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pBdr") is not None)
    assert n_bordes == 1


def test_markdown_ticket_por_filas_pone_regla_y_no_titulo():
    """La ruta de filas de ticket (recibo_auto) tambien parte la fila: ``---`` pegado a la de arriba seria titulo."""
    pg = _pagina(["TIENDA", "2 x 60.000", "----", "TOTAL 60.000"])
    pg.diagnostico = {"recibo_auto": True}
    md = markdown_pagina(pg)
    lineas = md.split("\n")
    i = lineas.index("---")
    assert lineas[i - 1] == "" and lineas[i + 1] == ""
    assert "----" not in md
