"""Regresiones de salidas PDF (todo sintético, sin modelos)."""

import io

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest
from PIL import Image

from legereocr.salidas.pdf_buscable import _caja_pagina, pdf_buscable
from legereocr.salidas.pdf_transcrito import pdf_transcrito
from legereocr.tipos import Documento

from tests.test_pdf_buscable import hacer_linea, hacer_pagina


def _doc(paginas):
    return Documento(ruta="x.pdf", version_pipeline="t", paginas=paginas)


def _primer_caracter(ruta, pagina=0):
    d = pdfium.PdfDocument(str(ruta))
    try:
        tp = d[pagina].get_textpage()
        return tp.get_charbox(0)
    finally:
        d.close()


@pytest.mark.parametrize("rotate", [0, 90])
def test_cropbox_que_se_sale_del_mediabox_se_recorta(tmp_path, rotate):
    """pdfium usa CropBox ∩ MediaBox: la capa de texto debe caer donde cae la palabra."""
    origen = tmp_path / "o.pdf"
    pdf = pikepdf.new()
    pagina = pdf.add_blank_page(page_size=(612, 792))
    pagina.obj.CropBox = [-50, -50, 662, 842]
    if rotate:
        pagina.obj.Rotate = rotate
    pdf.save(origen)
    pdf.close()
    d = pdfium.PdfDocument(str(origen))
    ancho_pt, alto_pt = d[0].get_size()
    d.close()
    assert (ancho_pt, alto_pt) == ((792, 612) if rotate else (612, 792))
    dpi = 144
    pag = hacer_pagina([hacer_linea([("Hola", 100, 300)], 200, 260)], round(ancho_pt * 2),
                       round(alto_pt * 2), dpi=dpi, ancho_pt=ancho_pt, alto_pt=alto_pt)
    salida = tmp_path / "s.pdf"
    pdf_buscable(_doc([pag]), origen, salida, indice=False)
    l, b, r, t = _primer_caracter(salida)
    if rotate == 0:        # sin recorte indebido el origen del espacio de usuario es (0, 0)
        assert l == pytest.approx(50.0, abs=0.6)
        assert b == pytest.approx(alto_pt - 130.0, abs=0.6)
    else:                  # /Rotate 90: x visual = y de usuario; y visual desde arriba = x de usuario
        assert b == pytest.approx(50.0, abs=0.6)
        assert l == pytest.approx(100.0, abs=0.6)


def test_caja_pagina_sin_interseccion_cae_al_mediabox():
    pdf = pikepdf.new()
    pagina = pdf.add_blank_page(page_size=(100, 200))
    pagina.obj.CropBox = [500, 500, 600, 600]
    assert _caja_pagina(pagina) == (0.0, 0.0, 100.0, 200.0)


def _imagen_pequena(lado):
    return np.full((lado, lado, 3), 255, np.uint8)


@pytest.mark.parametrize("mrc", [False, True])
def test_presentable_con_imagen_diminuta_no_revienta(tmp_path, mrc):
    """Una imagen de 8 px a 300 dpi (1.9 pt) tumbaba el PDF con 'Page size must be between 3 and 14400'."""
    lado = 8
    pag = hacer_pagina([hacer_linea([("a", 0, lado)], 0, lado)], lado, lado, dpi=300,
                       ancho_pt=lado * 72 / 300, alto_pt=lado * 72 / 300)
    origen = tmp_path / "o.pdf"
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(10, 10))
    pdf.save(origen)
    pdf.close()
    salida = tmp_path / "s.pdf"
    pdf_buscable(_doc([pag]), origen, salida, modo="presentable", mrc_lite=mrc,
                 imagenes={0: _imagen_pequena(lado)}, indice=False)
    d = pdfium.PdfDocument(str(salida))
    try:
        ancho, alto = d[0].get_size()
    finally:
        d.close()
    assert ancho == pytest.approx(lado * 72 / 300, abs=1e-3)
    assert alto == pytest.approx(lado * 72 / 300, abs=1e-3)


def test_fiel_desde_jpeg_diminuto_no_revienta(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="JPEG", dpi=(300, 300))
    origen = tmp_path / "i.jpg"
    origen.write_bytes(buf.getvalue())
    pag = hacer_pagina([], 8, 8, dpi=300, ancho_pt=1.92, alto_pt=1.92)
    salida = tmp_path / "s.pdf"
    pdf_buscable(_doc([pag]), origen, salida, indice=False)
    with pikepdf.open(salida) as pdf:
        assert float(pdf.pages[0].mediabox[2]) == pytest.approx(1.92, abs=1e-3)


def test_transcrito_con_pagina_diminuta_no_revienta(tmp_path):
    lado = 8
    pag = hacer_pagina([hacer_linea([("a", 0, lado)], 0, lado)], lado, lado, dpi=300,
                       ancho_pt=lado * 72 / 300, alto_pt=lado * 72 / 300)
    salida = tmp_path / "t.pdf"
    pdf_transcrito(_doc([pag]), salida, indice=False)
    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 1
        assert float(pdf.pages[0].mediabox[2]) == pytest.approx(lado * 72 / 300, abs=1e-3)


@pytest.mark.parametrize("caja", [(float("nan"), 0, 10, 10), (0, 0, float("inf"), 10)])
def test_transcrito_con_cajas_no_finitas_no_aborta(tmp_path, caja):
    """Un JSON ajeno con NaN/inf tumbaba pdf_transcrito (int(nan)); pdf_vectorial ya lo saneaba."""
    from legereocr.tipos import Linea, Palabra

    mala = Linea(texto="Hola mundo", caja=caja, confianza=0.9,
                 palabras=[Palabra(texto="Hola", caja=caja, confianza=0.9)])
    buena = hacer_linea([("normal", 50, 300)], 100, 140)
    pag = hacer_pagina([mala, buena], 600, 400, dpi=144, ancho_pt=300, alto_pt=200)
    imagen = np.full((400, 600, 3), 255, np.uint8)
    salida = tmp_path / "t.pdf"
    pdf_transcrito(_doc([pag]), salida, imagenes={0: imagen}, indice=False)
    d = pdfium.PdfDocument(str(salida))
    try:
        assert "normal" in d[0].get_textpage().get_text_range()
    finally:
        d.close()


@pytest.mark.parametrize("dpi", [float("nan"), float("inf")])
def test_dpi_no_finito_usa_el_respaldo(tmp_path, dpi):
    """dpi_efectivo NaN/inf daba un factor NaN y un ValueError opaco de pikepdf ('Page size ...')."""
    pag = hacer_pagina([hacer_linea([("Hola", 50, 150)], 100, 140)], 600, 400, dpi=dpi,
                       ancho_pt=300, alto_pt=200)
    imagen = np.full((400, 600, 3), 255, np.uint8)
    for modo in ("presentable",):
        pdf_buscable(_doc([pag]), _origen(tmp_path), tmp_path / "p.pdf", modo=modo,
                     imagenes={0: imagen}, indice=False)
    pdf_transcrito(_doc([pag]), tmp_path / "t.pdf", indice=False)
    for nombre in ("p.pdf", "t.pdf"):
        with pikepdf.open(tmp_path / nombre) as pdf:
            assert float(pdf.pages[0].mediabox[2]) == pytest.approx(300, abs=1e-3)


def _origen(tmp_path):
    ruta = tmp_path / "o.pdf"
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(300, 200))
    pdf.save(ruta)
    pdf.close()
    return ruta
