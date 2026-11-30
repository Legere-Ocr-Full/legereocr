"""Regresión H2 de la auditoría del 18-oct-2026: caracteres que XML 1.0 no admite.

Un PDF nativo con una ``/ToUnicode`` que mapea glifos a U+0001/U+000B dejaba esos
controles en el texto: el hOCR y el ALTO salían mal formados y openpyxl abortaba el
libro entero. Las salidas los retiran (``salidas/_xml.py``). Todo sintético.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from legereocr.salidas._xml import escapar_xml, texto_xml
from legereocr.salidas.alto import alto
from legereocr.salidas.hocr import hocr
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

# Lo que una /ToUnicode hostil puede dejar en el texto nativo (poc_control.py).
HOSTIL = "monto\x01 total\x0b 1.000\x0c\x1f fin\ud800￾"


def _doc_hostil() -> Documento:
    palabras = [Palabra(texto=t, caja=(10.0 + 60 * i, 10.0, 60.0 + 60 * i, 40.0),
                        confianza=0.9)
                for i, t in enumerate(HOSTIL.split(" "))]
    lineas = [Linea(texto=HOSTIL, caja=(10.0, 10.0, 400.0, 40.0), confianza=0.9,
                    palabras=palabras)]
    pagina = Pagina(indice=0, ancho=1000, alto=1400, lineas=lineas,
                    transformacion=Transformacion(), origen_texto="nativo")
    return Documento(paginas=[pagina], ruta="doc\x01_sintetico.pdf",
                     version_pipeline="0.0-test")


def test_texto_xml_quita_solo_lo_ilegal():
    assert texto_xml(HOSTIL) == "monto total 1.000 fin"
    legitimo = "Tab\tLF\nCR\r ñ € 中 😀 <&>"
    assert texto_xml(legitimo) == legitimo
    assert escapar_xml("a\x01<b>", {'"': "&quot;"}) == "a&lt;b&gt;"


@pytest.mark.parametrize("salida", [hocr, alto], ids=["hocr", "alto"])
def test_hocr_y_alto_bien_formados_con_controles_en_el_texto(salida):
    xml = salida(_doc_hostil())
    raiz = ET.fromstring(xml.encode("utf-8"))      # antes: «not well-formed (invalid token)»
    texto = "".join(raiz.itertext()) + " ".join(
        el.get("CONTENT", "") for el in raiz.iter())
    assert "monto" in texto and "1.000" in texto
    assert "\x01" not in xml and "\x0b" not in xml


def test_hocr_y_alto_sin_geometria_bien_formados():
    doc = _doc_hostil()
    doc.paginas[0].lineas[0].palabras = []
    doc.paginas[0].lineas[0].caja = (0.0, 0.0, 0.0, 0.0)
    for salida in (hocr, alto):
        ET.fromstring(salida(doc).encode("utf-8"))


def test_excel_no_aborta_el_libro_por_un_control(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from legereocr.salidas.excel import _escribir_celda, _nombre_hoja

    wb = openpyxl.Workbook()
    ws = wb.active
    _escribir_celda(ws, 1, 1, "monto\x0b 1.000")       # antes: IllegalCharacterError
    _escribir_celda(ws, 2, 1, "\x01=1+1")              # el disparador queda primero
    ws.title = _nombre_hoja("P1\x01-T1", set())
    destino = tmp_path / "libro.xlsx"
    wb.save(destino)
    leido = openpyxl.load_workbook(destino).active
    assert leido["A1"].value == "monto 1.000"
    assert leido["A2"].value == "=1+1" and leido["A2"].data_type == "s"
    assert leido["A2"].quotePrefix
    assert leido.title == "P1-T1"
