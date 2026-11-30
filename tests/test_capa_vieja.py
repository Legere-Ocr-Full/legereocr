"""Capa OCR vieja (modo de render 3) que un PDF escaneado ya trae: ``pdf_buscable`` fiel la quita.

Para cada fixture sintético: (a) el render de pdfium de la salida es IDÉNTICO píxel a píxel al de la
entrada; (b) el texto extraído es solo nuestra capa (más el visible, si lo había); (c) el
kill-switch ``LEGERE_CAPA_VIEJA=1`` devuelve el comportamiento anterior.
"""
from __future__ import annotations

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest
from pikepdf import Dictionary, Name, Stream

from legereocr.salidas import capa_vieja
from legereocr.salidas.capa_vieja import quitar_capa_vieja
from legereocr.salidas.pdf_buscable import pdf_buscable
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

NUESTRO = "NUESTROTEXTO"


def pdf_base(ruta, contenido: bytes, formas: dict | None = None):
    """Página con imagen de fondo /Im0 y ``contenido`` detrás; ``formas`` {nombre: cuerpo}."""
    pdf = pikepdf.new()
    pagina = pdf.add_blank_page(page_size=(612, 792))
    imagen = Stream(pdf, bytes((x * 3) % 256 for x in range(64 * 64)))
    imagen.Type, imagen.Subtype = Name.XObject, Name.Image
    imagen.Width, imagen.Height, imagen.BitsPerComponent = 64, 64, 8
    imagen.ColorSpace = Name.DeviceGray
    fuente = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1,
                                          BaseFont=Name.Helvetica))
    xobj = Dictionary(Im0=imagen)
    for nombre, cuerpo in (formas or {}).items():
        form = Stream(pdf, cuerpo)
        form.Type, form.Subtype = Name.XObject, Name.Form
        form.BBox = [0, 0, 612, 792]
        form.Resources = Dictionary(Font=Dictionary(F1=fuente))
        xobj["/" + nombre] = form
    pagina.Resources = Dictionary(XObject=xobj, Font=Dictionary(F1=fuente))
    pagina.Contents = Stream(pdf, b"q 612 0 0 792 0 0 cm /Im0 Do Q\n" + contenido)
    pdf.save(ruta)
    pdf.close()


def doc_ocr():
    palabra = Palabra(texto=NUESTRO, caja=(100, 100, 300, 130), confianza=0.9)
    linea = Linea(texto=NUESTRO, caja=palabra.caja, confianza=0.9, palabras=[palabra])
    pag = Pagina(indice=0, ancho=612, alto=792, lineas=[linea],
                 transformacion=Transformacion(rotacion=0, deskew_grados=0.0),
                 origen_texto="ocr",
                 diagnostico={"dpi_efectivo": 72, "ancho_pt": 612.0, "alto_pt": 792.0})
    return Documento(paginas=[pag], ruta="doc.pdf", version_pipeline="test")


def texto_de(ruta) -> str:
    doc = pdfium.PdfDocument(str(ruta))
    try:
        return doc[0].get_textpage().get_text_range()
    finally:
        doc.close()


def render_de(ruta):
    doc = pdfium.PdfDocument(str(ruta))
    try:
        return doc[0].render(scale=1.0).to_numpy().copy()
    finally:
        doc.close()


def correr(tmp_path, contenido: bytes, formas=None):
    origen, salida = tmp_path / "o.pdf", tmp_path / "s.pdf"
    pdf_base(origen, contenido, formas=formas)
    pdf_buscable(doc_ocr(), origen, salida, modo="fiel", indice=False)
    return origen, salida


CASOS = {
    "bt_tr3": (b"BT /F1 12 Tf 3 Tr 100 600 Td (VIEJOUNO) Tj ET\n"
               b"BT /F1 12 Tf 3 Tr 100 580 Td (VIEJODOS) Tj ET\n", None),
    "tr_fuera_de_bt": (b"q 3 Tr BT /F1 12 Tf 100 600 Td (VIEJOUNO) Tj ET Q\n"
                       b"q 3 Tr BT /F1 12 Tf 100 580 Td (VIEJODOS) Tj ET Q\n", None),
    "form": (b"/Capa Do\n", {"Capa": b"BT /F1 12 Tf 3 Tr 100 600 Td (VIEJOUNO) Tj ET"}),
    "form_hereda_tr": (b"q 3 Tr /Capa Do Q\n",
                       {"Capa": b"BT /F1 12 Tf 100 600 Td (VIEJOUNO) Tj ET"}),
    # máscara 1x1 en línea sin filtro (como pdf3 p3): antes dejaba la capa vieja
    "mascara_en_linea": (b"q 146.88 0 0 78.72 246.73 684.24 cm BI\n/W 1\n/H 1\n/IM true\n/BPC 1\n"
                         b"ID\n\x00\nEI Q\nBT /F1 12 Tf 3 Tr 100 600 Td (VIEJOUNO) Tj ET\n", None),
}


@pytest.mark.parametrize("nombre", sorted(CASOS))
def test_capa_vieja_se_quita_y_el_render_no_cambia(tmp_path, nombre):
    contenido, formas = CASOS[nombre]
    origen, salida = correr(tmp_path, contenido, formas)
    assert "VIEJO" in texto_de(origen)
    texto = texto_de(salida)
    assert "VIEJO" not in texto
    assert texto.count(NUESTRO) == 1
    assert np.array_equal(render_de(origen), render_de(salida))


@pytest.mark.parametrize("nombre", sorted(CASOS))
def test_kill_switch_conserva_la_capa_vieja(tmp_path, monkeypatch, nombre):
    monkeypatch.setenv("LEGERE_CAPA_VIEJA", "1")
    contenido, formas = CASOS[nombre]
    origen, salida = correr(tmp_path, contenido, formas)
    texto = texto_de(salida)
    assert "VIEJOUNO" in texto and texto.count(NUESTRO) == 1
    assert np.array_equal(render_de(origen), render_de(salida))


def test_texto_visible_nativo_se_conserva(tmp_path):
    contenido = (b"BT /F1 12 Tf 0 Tr 100 700 Td (VISIBLEUNO) Tj ET\n"
                 b"BT /F1 12 Tf 3 Tr 100 600 Td (VIEJOUNO) Tj ET\n")
    origen, salida = correr(tmp_path, contenido)
    texto = texto_de(salida)
    assert "VISIBLEUNO" in texto and "VIEJO" not in texto and NUESTRO in texto
    assert np.array_equal(render_de(origen), render_de(salida))


def test_bloque_mixto_se_deja_entero(tmp_path):
    contenido = b"BT /F1 12 Tf 100 700 Td 3 Tr (VIEJOUNO) Tj 0 Tr (VISIBLEDOS) Tj ET\n"
    origen, salida = correr(tmp_path, contenido)
    texto = texto_de(salida)
    assert "VIEJOUNO" in texto and "VISIBLEDOS" in texto and NUESTRO in texto
    assert np.array_equal(render_de(origen), render_de(salida))


def test_tr7_no_se_toca(tmp_path):
    contenido = b"BT /F1 12 Tf 7 Tr 100 600 Td (RECORTADO) Tj ET\n"
    origen, salida = correr(tmp_path, contenido)
    assert "RECORTADO" in texto_de(salida)
    assert np.array_equal(render_de(origen), render_de(salida))


def test_estado_de_texto_del_bloque_quitado_persiste(tmp_path):
    """El Tr/Tf fijado en un bloque invisible quitado sigue valiendo para el texto posterior."""
    contenido = (b"BT /F1 12 Tf 3 Tr 100 600 Td (VIEJOUNO) Tj ET\n"
                 b"BT 100 500 Td (HEREDADO) Tj ET\n")
    origen, salida = correr(tmp_path, contenido)
    assert np.array_equal(render_de(origen), render_de(salida))
    assert "VIEJOUNO" not in texto_de(salida)


def test_form_visible_no_se_quita(tmp_path):
    formas = {"Capa": b"BT /F1 12 Tf 0 Tr 100 600 Td (FORMVISIBLE) Tj ET"}
    origen, salida = correr(tmp_path, b"/Capa Do\n", formas)
    assert "FORMVISIBLE" in texto_de(salida)
    assert np.array_equal(render_de(origen), render_de(salida))


def test_contenido_ilegible_queda_como_estaba(tmp_path):
    origen, salida = correr(tmp_path, b"BT /F1 12 Tf 3 Tr 100 600 Td (sin cerrar Tj ET\n")
    with pikepdf.open(salida) as pdf:
        datos = b"".join(c.read_bytes() for c in pdf.pages[0].Contents)             if isinstance(pdf.pages[0].Contents, pikepdf.Array) else pdf.pages[0].Contents.read_bytes()
    assert b"(sin cerrar Tj ET" in datos


def test_resultado_cuenta_bloques(tmp_path):
    ruta = tmp_path / "o.pdf"
    pdf_base(ruta, CASOS["bt_tr3"][0])
    with pikepdf.open(ruta) as pdf:
        res = quitar_capa_vieja(pdf, pdf.pages[0])
        assert (res.bloques_quitados, res.forms_quitados, res.bloques_mixtos) == (2, 0, 0)
    assert capa_vieja.capa_vieja_conservada() is False
