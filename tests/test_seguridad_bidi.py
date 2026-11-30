"""Controles bidi en la capa nativa y en las salidas (Trojan Source; batería vs Paddle del 20-oct-2026, brecha 1).

Un PDF con ``/ToUnicode`` que mapea glifos a U+202E/U+2066/U+2069 dejaba esos controles crudos en el
markdown y el hOCR: «RLO fdp.exe PDI» se ve «exe.pdf». Se quitan en la ingesta y otra vez en cada
salida de texto; las marcas LRM/RLM/ALM y ZWJ/ZWNJ (texto RTL y escrituras índicas legítimos) pasan
intactas. Todo sintético.
"""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
import zipfile

import pikepdf
import pytest
from pikepdf import Dictionary, Name

from legereocr import Legere, ingesta
from legereocr._bidi import CONTROLES_BIDI, contar_bidi, quitar_bidi
from legereocr.ingesta import pdf
from legereocr.salidas._xml import texto_xml
from legereocr.salidas.alto import alto
from legereocr.salidas.estructura import estructura
from legereocr.salidas.hocr import hocr
from legereocr.salidas.layout_texto import layout_texto
from legereocr.salidas.markdown import markdown
from legereocr.tipos import Campo, Documento, Linea, Pagina, Palabra, Transformacion

RLO, PDF_, LRI, PDI = "\u202e", "\u202c", "\u2066", "\u2069"
TROYANO = f"factura{RLO}fdp.exe{PDI}"
# Lo legítimo que NO se toca: marcas de dirección (texto RTL con cifras), ZWJ/ZWNJ y ancho cero.
RTL_LEGITIMO = "שלום 123‏ مرحبا؜ 45 ‎(x)"
LIGADURAS = "می‌خواهم क्‍ष a​b"


def _cmap_bidi() -> bytes:
    return (b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
            b"/CMapName /Canario def /CMapType 2 def\n"
            b"1 begincodespacerange <00> <FF> endcodespacerange\n"
            b"3 beginbfchar <01> <202E> <02> <2066> <03> <2069> endbfchar\n"
            b"1 beginbfrange <20> <7E> <0020> endbfrange\n"
            b"endcmap CMapName currentdict /CMap defineresource pop end end\n")


def _pdf_bidi(ruta):
    """PDF nativo con 10 líneas de texto y 3 controles bidi en las dos primeras (como la batería)."""
    lineas = [b"Factura 202600000926 total \x01fdp.exe\x03", b"Nombre \x02Usuario\x03 listo"]
    lineas += [b"Clausula %d del documento de prueba 202600000926" % i for i in range(8)]
    contenido = b"BT /F1 12 Tf 16 TL 60 720 Td " + b" ".join(
        b"(" + ln + b") Tj T*" for ln in lineas) + b" ET\n"
    with pikepdf.new() as doc:
        doc.add_blank_page(page_size=(612, 792))
        pagina = doc.pages[0]
        fuente = doc.make_indirect(Dictionary(
            Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica,
            Encoding=Name.WinAnsiEncoding, ToUnicode=doc.make_stream(_cmap_bidi())))
        pagina.Resources = Dictionary(Font=Dictionary(F1=fuente))
        pagina.Contents = doc.make_stream(contenido)
        doc.save(ruta)
    return ruta


def _sin_bidi(texto: str) -> bool:
    return not any(c in CONTROLES_BIDI for c in texto)


# ------------------------------------------------------------------ primitivas

def test_quitar_bidi_quita_los_nueve_controles_y_nada_mas():
    assert len(CONTROLES_BIDI) == 9
    todos = "".join(sorted(CONTROLES_BIDI))
    assert quitar_bidi(f"a{todos}b") == "ab"
    assert contar_bidi(f"a{todos}b{RLO}") == 10
    for legitimo in (RTL_LEGITIMO, LIGADURAS, "Señor ñoño 😀 👨‍👩‍👧 🇨🇴", ""):
        assert quitar_bidi(legitimo) == legitimo
        assert pdf._sanear_texto(legitimo) == legitimo
        assert texto_xml(legitimo) == legitimo


def test_sanear_texto_nativo_quita_los_controles_bidi():
    assert pdf._sanear_texto(TROYANO) == "facturafdp.exe"
    assert pdf._sanear_texto(f"{LRI}Usuario{PDI} y {PDF_}x") == "Usuario y x"


# ------------------------------------------------------------------ ingesta

def test_ingesta_quita_y_cuenta_los_controles_bidi(tmp_path):
    ruta = _pdf_bidi(tmp_path / "bidi.pdf")
    cruda = next(iter(ingesta.iterar_paginas(ruta)))
    assert cruda.texto_nativo is not None and cruda.lineas_nativas
    assert _sin_bidi(cruda.texto_nativo)
    assert all(_sin_bidi(ln.texto) and all(_sin_bidi(p.texto) for p in ln.palabras)
               for ln in cruda.lineas_nativas)
    assert "fdp.exe" in cruda.texto_nativo and "Usuario" in cruda.texto_nativo
    assert cruda.bidi_descartados == 4                 # RLO + PDI, LRI + PDI
    with Legere(modelos_dir=tmp_path) as ocr:
        doc = ocr.analizar(ruta)
    pagina = doc.paginas[0]
    assert pagina.diagnostico["bidi_descartados"] == 4
    assert all(_sin_bidi(ln.texto) for ln in pagina.lineas)
    assert _sin_bidi(markdown(doc)) and _sin_bidi(hocr(doc))


def test_pagina_sin_bidi_no_anota_el_diagnostico(tmp_path):
    ruta = tmp_path / "limpio.pdf"
    with pikepdf.new() as doc:
        doc.add_blank_page(page_size=(612, 792))
        doc.pages[0].Resources = Dictionary(Font=Dictionary(F1=Dictionary(
            Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)))
        doc.pages[0].Contents = doc.make_stream(b"\n".join(
            b"BT /F1 11 Tf 50 %d Td (Clausula %d del documento 202600000926) Tj ET" % (760 - 20 * i, i)
            for i in range(10)))
        doc.save(ruta)
    cruda = next(iter(ingesta.iterar_paginas(ruta)))
    assert cruda.bidi_descartados == 0
    with Legere(modelos_dir=tmp_path) as ocr:
        assert "bidi_descartados" not in ocr.analizar(ruta).paginas[0].diagnostico


# ------------------------------------------------------------------ salidas (defensa en profundidad)

def _tabla(texto: str):
    from legereocr.tablas import Celda, Tabla
    celdas = [Celda(fila=0, columna=0, rowspan=1, colspan=1, caja=(0, 0, 50, 20), texto="Nombre",
                    confianza=0.9, conf_estructura=0.9, conf_ocr=0.9, es_encabezado=True),
              Celda(fila=1, columna=0, rowspan=1, colspan=1, caja=(0, 20, 50, 40), texto=texto,
                    confianza=0.9, conf_estructura=0.9, conf_ocr=0.9)]
    return Tabla(region=(0.0, 0.0, 400.0, 40.0), confianza_region=0.9, n_filas=2, n_columnas=1,
                 celdas=celdas, encabezados=["Nombre"], registros=[{"Nombre": texto}])


def _doc(texto: str) -> Documento:
    """Documento de OTRA fuente (VLM, armado a mano): la ingesta no lo saneó."""
    palabras = [Palabra(texto=t, caja=(10.0 + 120 * i, 10.0, 120.0 + 120 * i, 40.0), confianza=0.99)
                for i, t in enumerate(texto.split(" "))]
    lineas = [Linea(texto=texto, caja=(10.0, 10.0, 600.0, 40.0), confianza=0.99, palabras=palabras),
              Linea(texto="Titular: " + texto, caja=(10.0, 60.0, 600.0, 90.0), confianza=0.99,
                    palabras=[Palabra(texto="Titular:", caja=(10.0, 60.0, 100.0, 90.0), confianza=0.99),
                              Palabra(texto=texto, caja=(110.0, 60.0, 600.0, 90.0), confianza=0.99)],
                    orden=1)]
    pagina = Pagina(indice=0, ancho=1000, alto=1400, lineas=lineas, transformacion=Transformacion())
    pagina.campos = [Campo(etiqueta="Titular", valor=texto, caja_etiqueta=(10.0, 60.0, 100.0, 90.0),
                           caja_valor=(110.0, 60.0, 600.0, 90.0), confianza=0.99)]
    pagina.tablas = [_tabla(texto)]
    return Documento(paginas=[pagina], ruta=f"doc{RLO}fdp.exe", version_pipeline="0.0-test")


@pytest.mark.parametrize("salida", [markdown, hocr, alto, layout_texto,
                                    lambda d: json.dumps(estructura(d), ensure_ascii=False)],
                         ids=["markdown", "hocr", "alto", "layout_texto", "estructura"])
def test_salidas_de_texto_sin_controles_bidi(salida):
    texto = salida(_doc(f"{TROYANO} {LRI}Usuario{PDI}"))
    assert _sin_bidi(texto)
    assert "fdp.exe" in texto and "Usuario" in texto


def test_tabla_csv_markdown_html_sin_controles_bidi():
    tabla = _tabla(f"=1+1{RLO}fdp.exe{PDI}")
    for texto in (tabla.csv(), tabla.csv(sanear_formulas=False), tabla.markdown(), tabla.html()):
        assert _sin_bidi(texto) and "fdp.exe" in texto
    assert tabla.registros[0]["Nombre"] == f"=1+1{RLO}fdp.exe{PDI}"    # el dato no se altera


def test_pdf_buscable_capa_de_texto_sin_bidi():
    from legereocr.salidas.pdf_buscable import _palabras_utiles
    linea = Linea(texto=TROYANO, caja=(0.0, 0.0, 100.0, 20.0), confianza=0.9,
                  palabras=[Palabra(texto=TROYANO, caja=(0.0, 0.0, 80.0, 20.0), confianza=0.9),
                            Palabra(texto=RLO + PDI, caja=(80.0, 0.0, 100.0, 20.0), confianza=0.9)])
    assert [p.texto for p in _palabras_utiles(linea, 0)] == ["facturafdp.exe"]


def test_excel_y_word_sin_controles_bidi(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    pytest.importorskip("docx")
    from legereocr.salidas.excel import _escribir_celda, _nombre_hoja
    from legereocr.salidas.word import documento_a_word

    wb = openpyxl.Workbook()
    ws = wb.active
    _escribir_celda(ws, 1, 1, TROYANO)
    ws.title = _nombre_hoja(f"P1{RLO}-T1", set())
    wb.save(tmp_path / "libro.xlsx")
    leido = openpyxl.load_workbook(tmp_path / "libro.xlsx").active
    assert leido["A1"].value == "facturafdp.exe" and leido.title == "P1-T1"

    doc = _doc(TROYANO)
    doc.paginas[0].tablas = []
    documento_a_word(doc, tmp_path / "d.docx", {}, modelos_dir=tmp_path)
    with zipfile.ZipFile(tmp_path / "d.docx") as z:
        cuerpo = z.read("word/document.xml").decode("utf-8")
    assert _sin_bidi(cuerpo) and "fdp.exe" in cuerpo


def test_salidas_conservan_el_texto_rtl_legitimo():
    """Las marcas LRM/RLM/ALM, ZWJ/ZWNJ y el ancho cero salen tal cual en todas las salidas."""
    doc = _doc(f"{RTL_LEGITIMO} {LIGADURAS}")
    for texto in (markdown(doc), layout_texto(doc), json.dumps(estructura(doc), ensure_ascii=False)):
        assert RTL_LEGITIMO in texto and LIGADURAS in texto
    for xml in (hocr(doc), alto(doc)):
        raiz = ET.fromstring(xml.encode("utf-8"))
        contenido = "".join(raiz.itertext()) + " ".join(el.get("CONTENT", "") for el in raiz.iter())
        for palabra in (RTL_LEGITIMO + " " + LIGADURAS).split(" "):
            assert palabra in contenido
    tabla = _tabla(RTL_LEGITIMO)
    assert RTL_LEGITIMO in tabla.markdown() and RTL_LEGITIMO in tabla.html()
    assert RTL_LEGITIMO in next(iter(__import__("csv").reader(io.StringIO(tabla.csv().splitlines()[1]))))
