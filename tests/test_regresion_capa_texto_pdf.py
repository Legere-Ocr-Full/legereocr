"""Capa de texto: lo que se copia y se busca en los PDF de salida."""
from __future__ import annotations

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest

from legereocr.salidas.pdf_buscable import pdf_buscable
from legereocr.salidas.pdf_transcrito import pdf_transcrito
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

CONTRATO = "202600000926"


def _origen(ruta, rotate=0, tamano=(612.0, 792.0)):
    pdf = pikepdf.new()
    pag = pdf.add_blank_page(page_size=tamano)
    pag.contents_add(pikepdf.Stream(pdf, b"q 0 0 0 rg 100 500 20 20 re f Q"))
    if rotate:
        pag.obj.Rotate = rotate
    pdf.save(ruta)
    pdf.close()


def _linea(texto, y, cw=14, h=28, hueco=14.0):
    x, palabras = 100.0, []
    for w in texto.split(" "):
        palabras.append(Palabra(texto=w, caja=(x, y, x + cw * len(w), y + h), confianza=0.9))
        x += cw * len(w) + hueco
    return Linea(texto=texto, caja=(100.0, y, palabras[-1].caja[2], y + h), confianza=0.9, palabras=palabras)


def _doc(textos, rotate=0, hueco=14.0):
    vw, vh = (612.0, 792.0) if rotate in (0, 180) else (792.0, 612.0)
    lineas = [_linea(t, 120 + 40 * i, hueco=hueco) for i, t in enumerate(textos)]
    pag = Pagina(indice=0, ancho=int(vw * 2), alto=int(vh * 2), lineas=lineas,
                 transformacion=Transformacion(rotacion=0, deskew_grados=0.0),
                 origen_texto="ocr",
                 diagnostico={"dpi_efectivo": 144, "ancho_pt": vw, "alto_pt": vh})
    return Documento(paginas=[pag], ruta="doc.pdf", version_pipeline="test")


def _texto(ruta):
    d = pdfium.PdfDocument(ruta.read_bytes())
    try:
        return d[0].get_textpage().get_text_range().replace("\r\n", "|")
    finally:
        d.close()


def _encuentra(ruta, consulta):
    d = pdfium.PdfDocument(ruta.read_bytes())
    try:
        return d[0].get_textpage().search(consulta).get_next() is not None
    finally:
        d.close()


@pytest.mark.parametrize("hueco", [0.0, -6.0, -30.0, 0.05])
def test_palabras_contiguas_o_solapadas_conservan_el_espacio(tmp_path, hueco):
    _origen(tmp_path / "o.pdf")
    doc = _doc([f"No. 2026 Contrato {CONTRATO}"], hueco=hueco)
    pdf_buscable(doc, tmp_path / "o.pdf", tmp_path / "b.pdf")
    assert _texto(tmp_path / "b.pdf") == f"No. 2026 Contrato {CONTRATO}"


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
@pytest.mark.parametrize("hueco", [14.0, 0.0])
def test_rotate_no_parte_las_lineas_ni_pierde_espacios(tmp_path, rotate, hueco):
    _origen(tmp_path / "o.pdf", rotate=rotate)
    doc = _doc(["Hola mundo 2026 abc", "Segunda linea xyz"], rotate=rotate, hueco=hueco)
    pdf_buscable(doc, tmp_path / "o.pdf", tmp_path / "b.pdf")
    assert _texto(tmp_path / "b.pdf") == "Hola mundo 2026 abc|Segunda linea xyz"


@pytest.mark.parametrize("rotate", [0, 270])
def test_busqueda_encuentra_contrato_monto_y_tilde(tmp_path, rotate):
    _origen(tmp_path / "o.pdf", rotate=rotate)
    doc = _doc([f"Contrato {CONTRATO} valor $1.234.567,89", "Señor Peña función económico"], rotate=rotate)
    pdf_buscable(doc, tmp_path / "o.pdf", tmp_path / "b.pdf")
    pdf_transcrito(doc, tmp_path / "t.pdf")
    for ruta in (tmp_path / "b.pdf", tmp_path / "t.pdf"):
        for q in (CONTRATO, "$1.234.567,89", "económico", "Señor Peña"):
            assert _encuentra(ruta, q), (ruta.name, q)


def test_capa_con_palabras_contiguas_sigue_invisible(tmp_path):
    _origen(tmp_path / "o.pdf")
    doc = _doc(["No. 2026 Contrato abc"], hueco=0.0)
    pdf_buscable(doc, tmp_path / "o.pdf", tmp_path / "b.pdf")

    def render(ruta):
        d = pdfium.PdfDocument(ruta.read_bytes())
        try:
            return np.asarray(d[0].render(scale=1.0).to_pil())
        finally:
            d.close()
    assert np.array_equal(render(tmp_path / "o.pdf"), render(tmp_path / "b.pdf"))


def test_transcrito_no_dibuja_guion_blando_medial(tmp_path):
    doc = _doc(["auto­mático inter­nacional"])
    pdf_transcrito(doc, tmp_path / "t.pdf")
    assert _texto(tmp_path / "t.pdf") == "automático internacional"
