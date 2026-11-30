"""PDF transcrito: rótulo vertical firme escrito girado, y lectura OCR de una firma no tecleada (H2/H3 sdfoto2)."""
from __future__ import annotations

import importlib

import pypdfium2 as pdfium

from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

pt = importlib.import_module("legereocr.salidas.pdf_transcrito")


def _ln(texto, caja, conf):
    return Linea(texto=texto, caja=caja, confianza=conf, palabras=[Palabra(texto=texto, caja=caja, confianza=conf)])


def _pdf(tmp_path, lineas):
    pag = Pagina(indice=0, ancho=1700, alto=2200, lineas=lineas, transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 200.0}, bloques=[])
    ruta = tmp_path / "t.pdf"
    pt.pdf_transcrito(Documento(paginas=[pag], ruta="sintetico", version_pipeline="test"), ruta)
    doc = pdfium.PdfDocument(str(ruta))
    try:
        return doc[0].get_textpage().get_text_range()
    finally:
        doc.close()


def test_vertical_firme_se_escribe_y_el_dudoso_sigue_omitido(tmp_path):
    firme = _ln("80193084", (1500.0, 1200.0, 1560.0, 1450.0), 0.99)
    dudoso = _ln("xqzvwk", (1600.0, 1200.0, 1650.0, 1450.0), 0.40)
    texto = _pdf(tmp_path, [_ln("Hola mundo", (200.0, 200.0, 800.0, 260.0), 0.99), firme, dudoso])
    assert "80193084" in texto.replace(" ", "").replace("\r\n", "").replace("\n", "")
    assert "xqzvwk" not in texto


def test_lectura_de_baja_confianza_sobre_firma_no_se_teclea():
    firma = type("_T", (), {"caja": (987.0, 1459.0, 1130.0, 1629.0), "clase": "firma"})()
    # el centro de la línea cae FUERA del trazo, pero cubre mucho de él
    assert pt._es_lectura_de_firma(_ln("Thomos A", (476.0, 1484.0, 1058.0, 1656.0), 0.58), [firma])
    assert not pt._es_lectura_de_firma(_ln("Thomas A. Vollmuth", (476.0, 1484.0, 1058.0, 1656.0), 0.97), [firma])
    assert not pt._es_lectura_de_firma(_ln("otra", (100.0, 100.0, 300.0, 140.0), 0.30), [firma])
    logo = type("_T", (), {"caja": (987.0, 1459.0, 1130.0, 1629.0), "clase": "logo"})()
    assert not pt._es_lectura_de_firma(_ln("x", (990.0, 1460.0, 1100.0, 1600.0), 0.30), [logo])


def test_caja_vacia_no_acota_la_fuente_de_la_linea_vecina():
    pie = _ln("PIE DE PAGINA LARGO", (487.0, 2618.0, 1474.0, 2659.0), 0.95)
    fantasma = Linea(texto="", caja=(1469.0, 2625.0, 1513.0, 2650.0), confianza=0.0, palabras=[])
    assert pt._topes_de_fuente([pie, fantasma], 1.3)[id(pie)] == float("inf")
    otra = _ln("otra linea", (487.0, 2700.0, 1400.0, 2740.0), 0.95)
    assert pt._topes_de_fuente([pie, otra], 1.3)[id(pie)] < 200.0
