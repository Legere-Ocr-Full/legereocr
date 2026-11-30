"""Regresiones de salidas de texto. Todo sintético."""
from __future__ import annotations

import pytest

from legereocr.tablas import Celda, Tabla
from legereocr.tipos import Documento, Linea, Pagina, Transformacion


def _celda(f, c, rs=1, cs=1, t="x"):
    return Celda(fila=f, columna=c, rowspan=rs, colspan=cs, caja=(0, 0, 1, 1), texto=t,
                 confianza=1.0, conf_estructura=1.0, conf_ocr=1.0)


def _tabla(celdas, **k):
    return Tabla(region=(0, 0, 1, 1), confianza_region=1.0, n_filas=4, n_columnas=4, celdas=celdas,
                 encabezados=k.get("encabezados", []), registros=k.get("registros", []))


def test_tabla_markdown_no_abre_estructura_con_cr_ni_controles():
    t = _tabla([], encabezados=["A", "B\r# T"], registros=[{"A": "x\r- item", "B": "y\x0bz\r\nw"}])
    md = t.markdown()
    assert "\r" not in md and "\x0b" not in md
    assert md.count("\n") == 2                      # encabezado, separador y una fila: nada partido
    assert md.splitlines()[2].startswith("| x - item |")


def test_tabla_markdown_conserva_el_texto_normal():
    t = _tabla([], encabezados=["A|B"], registros=[{"A|B": "ñ\tz"}])
    assert t.markdown().splitlines()[0] == "| A" + chr(92) + "|B |"


@pytest.mark.parametrize("celdas", [
    [_celda(0, 0, 2, 2, "a"), _celda(1, 1, 2, 2, "b")],     # dos spans que se pisan
    [_celda(0, 0, 2, 2, "a"), _celda(1, 1, 1, 1, "b")],     # una celda dentro de un span
])
def test_excel_span_que_se_pisa_no_aborta_el_libro(tmp_path, celdas):
    openpyxl = pytest.importorskip("openpyxl")
    from legereocr.salidas.excel import escribir_libro
    destino = tmp_path / "a.xlsx"
    assert escribir_libro([("t", _tabla(celdas))], destino) == 1
    ws = openpyxl.load_workbook(destino).active
    assert ws["A1"].value == "a"
    rangos = list(ws.merged_cells.ranges)
    assert len(rangos) == 1                          # ningún rango solapado (Excel pediría reparar el archivo)


def test_excel_nombre_de_hoja_valido_para_excel():
    from legereocr.salidas.excel import _nombre_hoja
    usados: set[str] = set()
    assert _nombre_hoja("'x'", usados) == "x"        # Excel rechaza el apóstrofo al inicio o al final
    assert _nombre_hoja("'''", usados) == "Tabla"
    assert _nombre_hoja("History", usados).casefold() != "history"   # nombre reservado


@pytest.mark.parametrize("texto", ["--5", "-$-5", "−-5"])
def test_excel_dos_signos_no_son_numero(texto):
    from legereocr.salidas.excel import tipar_valor
    assert tipar_valor(texto) == (texto, None)
    assert tipar_valor("-5")[0] == -5


def test_layout_texto_caja_con_nan_no_aborta_la_pagina():
    from legereocr.salidas.layout_texto import layout_texto
    nan, inf = float("nan"), float("inf")
    lineas = [Linea(texto="hola", caja=(nan, 0.0, 100.0, 20.0), confianza=0.9, palabras=[]),
              Linea(texto="mundo", caja=(inf, 30.0, 100.0, 50.0), confianza=0.9, palabras=[]),
              Linea(texto="ok", caja=(10.0, 60.0, 100.0, 80.0), confianza=0.9, palabras=[])]
    doc = Documento(paginas=[Pagina(indice=0, ancho=200, alto=200, lineas=lineas, transformacion=Transformacion())],
                    ruta="a.png", version_pipeline="t")
    salida = layout_texto(doc)
    assert "hola" in salida and "mundo" in salida and "ok" in salida


def _td(celdas, filas=3, cols=2):
    from legereocr.salidas.tablas_doc import TablaDoc
    return TablaDoc(caja=(0, 0, 100, 100), n_filas=filas, n_columnas=cols, celdas=celdas)


def _doc_excel():
    return Documento(paginas=[Pagina(indice=0, ancho=500, alto=500, lineas=[], transformacion=Transformacion())],
                     ruta="a.png", version_pipeline="t")


def test_excel_tabla_con_primera_fila_sin_celdas_no_aborta(tmp_path):
    pytest.importorskip("openpyxl")
    from legereocr.salidas.excel import documento_a_excel
    from legereocr.salidas.tablas_doc import CeldaDoc
    celdas = [CeldaDoc(fila=f, columna=c, texto=f"{f}{c}") for f in (1, 2) for c in (0, 1)]   # la fila 0 no trae celdas
    assert documento_a_excel(_doc_excel(), tmp_path / "a.xlsx", {0: [_td(celdas)]}) == 1


def test_excel_vista_fiel_con_posiciones_invalidas_no_aborta(tmp_path):
    pytest.importorskip("openpyxl")
    from legereocr.salidas.excel import documento_a_excel
    from legereocr.salidas.tablas_doc import CeldaDoc
    celdas = [CeldaDoc(fila=0, columna=0, texto="A", encabezado=True), CeldaDoc(fila=1, columna=0, texto="B", encabezado=True),
              CeldaDoc(fila=-1, columna=0, texto="fuera"), CeldaDoc(fila=2, columna=1, rowspan=0, colspan=0, texto="c")]
    assert documento_a_excel(_doc_excel(), tmp_path / "a.xlsx", {0: [_td(celdas)]}) == 1
