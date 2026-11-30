"""Índice (marcadores) y metadatos del PDF buscable y del transcrito, con documentos SINTÉTICOS.

La verdad es conocida: cada página trae títulos con altura y numeración elegidas, y los marcadores
resultantes deben tener su texto y su nivel. Incluye entrada hostil (controles, paréntesis, XML, tamaños) y
el PDF firmado, que no se toca.
"""
import pikepdf
import pypdfium2 as pdfium
import pytest

from legereocr.salidas import indice_pdf
from legereocr.salidas.indice_pdf import (MAX_LARGO_TITULO, MAX_MARCADORES, aplicar_indice, limpiar_titulo,
                                          titulos_del_documento)
from legereocr.salidas.pdf_buscable import pdf_buscable
from legereocr.salidas.pdf_transcrito import pdf_transcrito
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

ANCHO, ALTO = 1240, 1754
ALTO_CUERPO = 24


def _linea(texto, y0, alto, x0=120, x1=1100):
    caja = (x0, y0, x1, y0 + alto)
    palabras = [Palabra(texto=t, caja=caja, confianza=0.95) for t in texto.split()[:1]]
    return Linea(texto=texto, caja=caja, confianza=0.95, palabras=palabras)


def pagina_sintetica(titulos, indice=0, cuerpo=8):
    """``titulos``: [(texto, alto_px)]. Cada título va corto, centrado y separado del cuerpo por aire."""
    lineas, y = [], 200
    for texto, alto in titulos:
        ancho = min(900, 40 + 22 * len(texto))
        x0 = (ANCHO - ancho) // 2
        lineas.append(_linea(texto, y, alto, x0, x0 + ancho))
        y += alto + 70
        for _ in range(cuerpo // max(1, len(titulos)) + 3):
            lineas.append(_linea("texto de cuerpo sintetico de la pagina " * 2, y, ALTO_CUERPO))
            y += ALTO_CUERPO + 14
        y += 50
    return Pagina(indice=indice, ancho=ANCHO, alto=ALTO, lineas=lineas, transformacion=Transformacion(),
                  diagnostico={"dpi_efectivo": 150, "ancho_pt": 595.0, "alto_pt": 842.0})


def pdf_base(ruta, n):
    pdf = pikepdf.new()
    for _ in range(n):
        pdf.add_blank_page(page_size=(595.0, 842.0))
    pdf.save(ruta)
    pdf.close()
    return ruta


def marcadores(ruta):
    """[(nivel, titulo, pagina)] leído con pikepdf."""
    salida = []
    with pikepdf.open(ruta) as pdf, pdf.open_outline() as esquema:
        def rec(items, nivel):
            for it in items:
                dest = it.destination
                pag = pdf.pages.index(pikepdf.Page(dest[0])) if dest is not None else None
                salida.append((nivel, str(it.title), pag))
                rec(it.children, nivel + 1)
        rec(esquema.root, 1)
    return salida


def documento_de_tres():
    return Documento(paginas=[
        pagina_sintetica([("1. Introduccion general", 54)], 0),
        pagina_sintetica([("1.1 Alcance del documento", 38), ("1.2 Definiciones", 38)], 1),
        pagina_sintetica([("2. Resultados", 54), ("2.1 Analisis detallado", 38)], 2),
    ], ruta="x.pdf", version_pipeline="test")


ESPERADO = [(1, "1. Introduccion general", 0), (2, "1.1 Alcance del documento", 1),
            (2, "1.2 Definiciones", 1), (1, "2. Resultados", 2), (2, "2.1 Analisis detallado", 2)]


def test_niveles_y_paginas_conocidos(tmp_path):
    doc = documento_de_tres()
    pdf_buscable(doc, pdf_base(tmp_path / "b.pdf", 3), tmp_path / "o.pdf")
    assert marcadores(tmp_path / "o.pdf") == ESPERADO
    with pikepdf.open(tmp_path / "o.pdf") as p:
        assert p.check_pdf_syntax() == []                          # estructura valida para qpdf


def test_abre_en_pdfium_con_la_misma_jerarquia(tmp_path):
    doc = documento_de_tres()
    pdf_buscable(doc, pdf_base(tmp_path / "b.pdf", 3), tmp_path / "o.pdf")
    pdfi = pdfium.PdfDocument(str(tmp_path / "o.pdf"))
    try:
        toc = [(e.level + 1, e.get_title(), e.get_dest().get_index()) for e in pdfi.get_toc()]
    finally:
        pdfi.close()
    assert toc == ESPERADO


def test_metadatos_titulo_productor_e_idioma(tmp_path):
    doc = documento_de_tres()
    pdf_buscable(doc, pdf_base(tmp_path / "b.pdf", 3), tmp_path / "o.pdf", idioma="es")
    with pikepdf.open(tmp_path / "o.pdf") as pdf:
        assert str(pdf.docinfo.Title) == "1. Introduccion general"
        assert str(pdf.docinfo.Producer).startswith("LegereOCR ")
        assert str(pdf.Root.Lang) == "es"
        with pdf.open_metadata() as meta:
            assert meta["dc:title"] == "1. Introduccion general"
            assert meta["pdf:Producer"].startswith("LegereOCR ")


def test_no_pisa_lo_que_el_origen_ya_trae(tmp_path):
    base = tmp_path / "b.pdf"
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(595.0, 842.0))
    pdf.docinfo.Title = pikepdf.String("Titulo del autor")
    pdf.docinfo.Producer = pikepdf.String("Otro productor")
    pdf.Root.Lang = pikepdf.String("en")
    pdf.save(base)
    pdf.close()
    doc = Documento(paginas=[pagina_sintetica([("Capitulo unico", 54)])], ruta="x", version_pipeline="t")
    pdf_buscable(doc, base, tmp_path / "o.pdf", idioma="es")
    with pikepdf.open(tmp_path / "o.pdf") as p:
        assert str(p.docinfo.Title) == "Titulo del autor"
        assert str(p.docinfo.Producer) == "Otro productor"
        assert str(p.Root.Lang) == "en"
    assert marcadores(tmp_path / "o.pdf") == [(1, "Capitulo unico", 0)]


def test_apagado_por_parametro_y_por_entorno(tmp_path, monkeypatch):
    doc = documento_de_tres()
    pdf_buscable(doc, pdf_base(tmp_path / "b.pdf", 3), tmp_path / "a.pdf", indice=False)
    assert marcadores(tmp_path / "a.pdf") == []
    monkeypatch.setenv("LEGERE_PDF_INDICE", "0")
    pdf_buscable(doc, tmp_path / "b.pdf", tmp_path / "c.pdf")
    assert marcadores(tmp_path / "c.pdf") == []
    with pikepdf.open(tmp_path / "c.pdf") as p:
        assert "/Title" not in p.docinfo


def test_no_toca_la_capa_de_texto_ni_el_contenido(tmp_path):
    doc = documento_de_tres()
    pdf_buscable(doc, pdf_base(tmp_path / "b.pdf", 3), tmp_path / "con_indice.pdf", indice=True)
    pdf_buscable(doc, tmp_path / "b.pdf", tmp_path / "sin_indice.pdf", indice=False)
    with pikepdf.open(tmp_path / "con_indice.pdf") as a, pikepdf.open(tmp_path / "sin_indice.pdf") as b:
        for pa, pb in zip(a.pages, b.pages):
            assert (pikepdf.unparse_content_stream(pikepdf.parse_content_stream(pa))
                    == pikepdf.unparse_content_stream(pikepdf.parse_content_stream(pb)))
            assert pa.MediaBox == pb.MediaBox


def test_transcrito_lleva_marcadores(tmp_path):
    doc = documento_de_tres()
    pdf_transcrito(doc, tmp_path / "t.pdf")
    assert marcadores(tmp_path / "t.pdf") == ESPERADO


def test_niveles_sin_saltos(tmp_path):
    """Un 1.1.1 sin 1.1 previo no cuelga dos niveles bajo su padre."""
    pdf = pikepdf.new()
    for _ in range(2):
        pdf.add_blank_page(page_size=(595.0, 842.0))
    paginas = [pagina_sintetica([("1. Uno", 54)], 0), pagina_sintetica([("1.1.1 Profundo", 38)], 1)]
    aplicar_indice(pdf, paginas)
    pdf.save(tmp_path / "s.pdf")
    esq = marcadores(tmp_path / "s.pdf")
    assert [n for n, _, _ in esq] == [1, 2]


def test_dominio_aporta_idioma(tmp_path):
    doc = documento_de_tres()
    pdf_buscable(doc, pdf_base(tmp_path / "b.pdf", 3), tmp_path / "o.pdf", dominio="es-legal")
    with pikepdf.open(tmp_path / "o.pdf") as p:
        assert str(p.Root.Lang) == "es"


# ----------------------------- entrada hostil -----------------------------

HOSTILES = [
    "Titulo ) /S /JavaScript /JS (app.alert(1)) (",
    "Titulo \\) \\( \\\\ fin",
    "<script>alert(1)</script> & <![CDATA[ x ]]>",
    "Con\x00nulo\x07campana\x1bescape\u202eRLO linea",
]


@pytest.mark.parametrize("texto", HOSTILES)
def test_titulos_hostiles_se_neutralizan(tmp_path, texto):
    pagina = pagina_sintetica([("Titulo base", 54)])
    pagina.lineas[0].texto = texto
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(595.0, 842.0))
    aplicar_indice(pdf, [pagina])
    pdf.save(tmp_path / "h.pdf")
    esq = marcadores(tmp_path / "h.pdf")
    assert len(esq) == 1
    t = esq[0][1]
    assert len(t) <= MAX_LARGO_TITULO
    assert not any(ord(c) < 32 or c in "\u202e " for c in t)
    with pikepdf.open(tmp_path / "h.pdf") as p:
        assert "/OpenAction" not in p.Root and "/AA" not in p.Root
        primero = p.Root.Outlines.First
        assert "/A" not in primero                       # el marcador es un destino, jamás una acción
        assert b"<script>" not in bytes(p.Root.Metadata.read_bytes())


def test_limpiar_titulo_directo():
    assert limpiar_titulo("a\x00b\tc\n d") == "a b c d"
    largo = limpiar_titulo("x" * 1000)
    assert largo.endswith("…") and len(largo) == MAX_LARGO_TITULO
    assert limpiar_titulo("\ud800sola") == "sola"
    assert limpiar_titulo("") == ""


def test_tope_de_marcadores():
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(595.0, 842.0))
    titulos = [indice_pdf.TituloIndice(0, 1, f"Titulo {i}") for i in range(MAX_MARCADORES + 120)]
    assert indice_pdf._marcadores(pdf, titulos) == MAX_MARCADORES


def test_pdf_firmado_no_se_toca(tmp_path):
    doc = documento_de_tres()
    doc.diagnostico["firmas"] = {"firmado": True, "n_firmas": 1}
    pdf_buscable(doc, pdf_base(tmp_path / "b.pdf", 3), tmp_path / "o.pdf", idioma="es")
    assert marcadores(tmp_path / "o.pdf") == []
    with pikepdf.open(tmp_path / "o.pdf") as p:
        assert "/Title" not in p.docinfo and "/Lang" not in p.Root


def test_pagina_fuera_de_rango_o_con_error_no_rompe(tmp_path):
    doc = Documento(paginas=[pagina_sintetica([("Titulo", 54)], 7),
                             Pagina(indice=-1, ancho=0, alto=0, lineas=[], transformacion=Transformacion())],
                    ruta="x", version_pipeline="t")
    pdf_buscable(doc, pdf_base(tmp_path / "b.pdf", 2), tmp_path / "o.pdf")
    assert marcadores(tmp_path / "o.pdf") == []


def test_sin_titulos_no_deja_nada(tmp_path):
    doc = Documento(paginas=[Pagina(indice=0, ancho=ANCHO, alto=ALTO, lineas=[], transformacion=Transformacion())],
                    ruta="x", version_pipeline="t")
    assert titulos_del_documento(doc.paginas) == []
    pdf_buscable(doc, pdf_base(tmp_path / "b.pdf", 1), tmp_path / "o.pdf")
    assert marcadores(tmp_path / "o.pdf") == []


def test_presentable_lleva_marcadores_y_respeta_la_firma(tmp_path):
    import numpy as np

    from legereocr.salidas.pdf_buscable import pdf_buscable_presentable

    doc = documento_de_tres()
    base = pdf_base(tmp_path / "b.pdf", 3)
    img = np.full((ALTO, ANCHO, 3), 255, np.uint8)
    pdf_buscable_presentable(((p, img) for p in doc.paginas), base, tmp_path / "p.pdf", idioma="es")
    assert marcadores(tmp_path / "p.pdf") == ESPERADO
    pdf_buscable_presentable(((p, img) for p in doc.paginas), base, tmp_path / "q.pdf",
                             diagnostico={"firmas": {"firmado": True}})
    assert marcadores(tmp_path / "q.pdf") == []
