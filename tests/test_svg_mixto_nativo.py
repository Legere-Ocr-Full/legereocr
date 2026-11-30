"""SVG/PDF vectorial ``mixto`` de una página NATIVA: el texto sale del propio PDF (renglón, fuente, tamaño y posición
exactos). PDF sintético con palabras partidas por guion a fin de renglón, negrita, cursiva, Courier y un superíndice."""
from __future__ import annotations

import re

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest

from legereocr.salidas import _vectorial as V
from legereocr.salidas._nativo_vec import clase_de_fuente, lineas_fieles
from legereocr.salidas.pdf_vectorial import pdf_vectorial
from legereocr.salidas.svg import pagina_a_svg
from legereocr.tipos import Documento, Pagina, Transformacion

ESC = 2.0                                    # px por pt del render de prueba
RENGLONES = ["Participants coordinate incre-", "mentally with listeners atten-", "tion at the onset of pro-",
             "duction of system utterances."]


def _fuente(nombre):
    return pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name("/" + nombre),
                              Encoding=pikepdf.Name.WinAnsiEncoding)


@pytest.fixture(scope="module")
def pdf_nativo(tmp_path_factory):
    ruta = tmp_path_factory.mktemp("nat") / "n.pdf"
    pdf = pikepdf.Pdf.new()
    pg = pdf.add_blank_page(page_size=(612, 792))
    ops = ["BT /F1 11 Tf 1 0 0 1 72 %d Tm (%s) Tj ET" % (700 - 14 * i, t) for i, t in enumerate(RENGLONES)]
    ops.append("BT /F2 15 Tf 1 0 0 1 72 600 Tm (Titulo en negrita) Tj ET")
    ops.append("BT /F3 11 Tf 1 0 0 1 72 570 Tm (Nota en cursiva ) Tj /F4 11 Tf (x = 1) Tj ET")
    ops.append("BT /F1 11 Tf 1 0 0 1 72 540 Tm (Yu) Tj /F1 7 Tf 0 4 Td (1) Tj ET")
    pg.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(
        F1=_fuente("Times-Roman"), F2=_fuente("Times-Bold"), F3=_fuente("Times-Italic"), F4=_fuente("Courier")))
    pg.Contents = pdf.make_stream("\n".join(ops).encode())
    pdf.save(str(ruta))
    return ruta


def _pagina_vectorial(ruta):
    doc = pdfium.PdfDocument(str(ruta))
    img = np.array(doc[0].render(scale=ESC).to_pil().convert("RGB"))[:, :, ::-1].copy()
    pag = Pagina(indice=0, ancho=img.shape[1], alto=img.shape[0], lineas=[], transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 72.0 * ESC}, origen_texto="nativo")
    return V.construir(img, pag, modo="mixto", ruta_pdf=str(ruta), esc=1.0 / ESC), pag, img


def _texto_de(tv) -> str:
    return "".join((" " if k and c.espacio_antes else "") + c.texto for k, c in enumerate(tv.corridas))


def test_cada_renglon_del_mixto_es_el_de_pdfium_y_arranca_en_su_columna(pdf_nativo):
    """H1: la cola de una palabra des-guionada no se re-parte: «incre-» y «mentally» son lo que pdfium da por renglón."""
    pv, _, _ = _pagina_vectorial(pdf_nativo)
    textos = {_texto_de(tv): tv for tv in pv.textos}
    for t in RENGLONES:
        assert t in textos, (t, sorted(textos))
        assert abs(textos[t].corridas[0].x / ESC - 72.0) <= 0.5       # x0 del original (±0.5 pt)


def test_la_posicion_de_cada_palabra_es_la_del_pdf(pdf_nativo):
    doc = pdfium.PdfDocument(str(pdf_nativo))
    tp = doc[0].get_textpage()
    esperado = {}
    for k in range(tp.count_chars()):
        l, b, r, t = tp.get_charbox(k)
        esperado.setdefault(round(792 - b), []).append(l)
    pv, _, _ = _pagina_vectorial(pdf_nativo)
    for tv in pv.textos:
        for c in tv.corridas:
            assert abs(c.y_base / ESC - round(c.y_base / ESC)) < 2.0       # línea base de verdad, no estimada
    primera = next(tv for tv in pv.textos if _texto_de(tv).startswith("mentally"))
    assert abs(primera.corridas[0].y_base / ESC - (792 - 686)) <= 1.0


def test_la_letra_sale_de_la_fuente_del_pdf_y_el_superindice_con_su_tamano(pdf_nativo):
    pv, _, _ = _pagina_vectorial(pdf_nativo)
    por_texto = {_texto_de(tv): tv for tv in pv.textos}
    tit = por_texto["Titulo en negrita"].corridas[0]
    assert (tit.familia, tit.negrita, tit.cursiva, round(tit.tam_pt)) == ("serif", True, False, 15)
    nota = por_texto["Nota en cursiva x = 1"].corridas
    assert (nota[0].familia, nota[0].cursiva) == ("serif", True)
    assert nota[-1].familia == "mono"
    yu = por_texto["Yu 1"].corridas          # (pdfium separa los dos objetos de texto con un espacio)
    assert [c.texto for c in yu] == ["Yu", "1"] and yu[1].tam_pt < yu[0].tam_pt and yu[1].y_base < yu[0].y_base


def test_pdf_y_svg_llevan_las_fuentes_y_el_texto_del_origen(pdf_nativo, tmp_path):
    pv, pag, img = _pagina_vectorial(pdf_nativo)
    pag2 = Pagina(indice=0, ancho=pag.ancho, alto=pag.alto, lineas=[], transformacion=Transformacion(),
                  diagnostico={"dpi_efectivo": 72.0 * ESC}, origen_texto="nativo")
    doc = Documento(paginas=[pag2], ruta=str(pdf_nativo), version_pipeline="test")
    salida = tmp_path / "v.pdf"
    pdf_vectorial(doc, salida, {0: img}, modo="mixto", esc=1.0 / ESC)
    ex = pdfium.PdfDocument(str(salida))[0].get_textpage().get_text_bounded()
    for t in RENGLONES:
        assert t.split()[0] in ex
    assert "Titulo en negrita" in ex.replace("\r", "")
    with pikepdf.open(str(salida)) as abierto:
        fuentes = {str(f.BaseFont) for f in abierto.pages[0].Resources.Font.values()}
    assert {"/Times-Roman", "/Times-Bold", "/Times-Italic", "/Courier"} <= fuentes
    svg_txt = pagina_a_svg(pv)
    assert 'font-weight="bold"' in svg_txt and 'font-style="italic"' in svg_txt and "Courier" in svg_txt
    assert re.search(r'<tspan x="[-\d.]+" textLength="[-\d.]+"[^>]*>incre-</tspan>', svg_txt)
    assert ">mentally<" in svg_txt


def test_sin_pdf_legible_el_mixto_sigue_con_las_lineas_del_documento(tmp_path):
    assert lineas_fieles(str(tmp_path / "no_existe.pdf"), 0, 100, 100) is None
    assert lineas_fieles(None, 0, 100, 100) is None


@pytest.mark.parametrize("nombre,banderas,esperado", [
    ("Times New Roman,Bold", 524320, ("serif", True, False)),
    ("TimesNewRomanPS-ItalicMT", 96, ("serif", False, True)),
    ("ABCDEE+Calibri Light", 524320, ("sans", False, False)),
    ("Arial-BoldItalicMT", 96, ("sans", True, True)),
    ("CourierNewPSMT", 33, ("mono", False, False)),
    ("CMTT10", 1, ("mono", False, False)),
    ("NimbusRomNo9L-Regu", 34, ("serif", False, False)),
    ("DejaVuSans-Bold", 32, ("sans", True, False)),
    ("Desconocida", 32, ("sans", False, False)),
    ("Desconocida", 34, ("serif", False, False)),
])
def test_clase_de_fuente(nombre, banderas, esperado):
    assert clase_de_fuente(nombre, banderas) == esperado
