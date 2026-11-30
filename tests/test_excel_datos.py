"""Excel para datos: tipado por columna, hojas Índice/Texto/Campos y seguridad. Todo sintético."""
from __future__ import annotations

import datetime as dt

import pytest

openpyxl = pytest.importorskip("openpyxl")

from legereocr.salidas.excel import documento_a_excel, tipar_columna, tipar_valor
from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc
from legereocr.tipos import Campo, Documento, Linea, Pagina, Transformacion


def test_moneda_es_co():
    v, f = tipar_valor("$ 1.234.567")
    assert v == 1234567 and "$" in f and "#,##0" in f


def test_porcentaje_y_negativos():
    assert tipar_valor("12,5 %")[0] == pytest.approx(0.125)
    assert tipar_valor("12,5 %")[1].endswith("%")
    assert tipar_valor("(1.500)")[0] == -1500
    assert tipar_valor("-3,25")[0] == pytest.approx(-3.25)


def test_fechas_dia_mes_anio_y_orden_por_columna():
    assert tipar_valor("31/12/2026")[0] == dt.date(2026, 12, 31)
    assert tipar_valor("2026-03-05")[0] == dt.date(2026, 3, 5)
    col = tipar_columna(["05/13/2026", "01/02/2026"])        # 13 solo puede ser mes -> mm/dd
    assert col[0][0] == dt.date(2026, 5, 13) and col[1][0] == dt.date(2026, 1, 2)
    assert tipar_valor("31/02/2026")[1] is None                # fecha imposible: texto


def test_ceros_a_la_izquierda_y_largos_quedan_texto():
    assert tipar_valor("007")[1] is None
    assert tipar_valor("0123456")[1] is None
    assert tipar_valor("1234567890123456")[1] is None          # 16 cifras
    assert tipar_valor("0,5")[0] == 0.5
    assert tipar_valor("hola")[1] is None and tipar_valor("")[1] is None


def test_columna_en_us_se_detecta():
    col = tipar_columna(["1,234.50", "12.5", "3,000"])
    assert [c[0] for c in col] == [1234.5, 12.5, 3000]
    assert tipar_columna(["1.234,50", "12,5", "3.000"])[2][0] == 3000   # es: punto = miles


def test_miles_mal_agrupados_quedan_texto():
    assert tipar_valor("1.23.456")[1] is None


def _celda(f, c, t, enc=False, rs=1, cs=1):
    return CeldaDoc(fila=f, columna=c, rowspan=rs, colspan=cs, texto=t, encabezado=enc,
                    caja=(c * 100, f * 30, c * 100 + 100 * cs, f * 30 + 30 * rs))


def _doc():
    celdas = [_celda(0, 0, "Resumen", True, cs=3),
              _celda(1, 0, "Grupo", True, cs=2), _celda(1, 2, "Otro", True, rs=2),
              _celda(2, 0, "Item", True), _celda(2, 1, "Valor", True),
              _celda(3, 0, "007"), _celda(3, 1, "$ 1.234.567"), _celda(3, 2, "5"),
              _celda(4, 0, "=SUMA(A1)"), _celda(4, 1, "$ 2.000"), _celda(4, 2, "")]
    t = TablaDoc(caja=(0, 0, 300, 150), n_filas=5, n_columnas=3, celdas=celdas)
    ln_tabla = Linea(texto="dentro", caja=(10, 10, 50, 20), confianza=0.9, palabras=None)
    ln1 = Linea(texto="Segundo", caja=(10, 300, 90, 320), confianza=0.9, palabras=None)
    ln2 = Linea(texto="Primero", caja=(10, 200, 90, 220), confianza=0.9, palabras=None)
    ln1.orden, ln2.orden, ln_tabla.orden = 1, 0, 2
    p = Pagina(indice=0, ancho=800, alto=1000, lineas=[ln1, ln2, ln_tabla],
               transformacion=Transformacion())
    p.campos = [Campo(etiqueta="Fecha", valor="01/02/2026", caja_etiqueta=(0, 0, 1, 1),
                      caja_valor=(0, 0, 1, 1), confianza=0.9)]
    return Documento(paginas=[p], ruta="x", version_pipeline="t"), {0: [t]}


def test_libro_hojas_y_valores(tmp_path):
    doc, tablas = _doc()
    salida = tmp_path / "d.xlsx"
    assert documento_a_excel(doc, salida, tablas) == 1
    wb = openpyxl.load_workbook(str(salida))
    assert wb.sheetnames == ["Índice", "P1-T1", "Texto", "Campos", "P1-T1 vista"]
    ws = wb["P1-T1"]
    # UNA fila de encabezado con nombres compuestos únicos; el rowspan no duplica
    assert [c.value for c in ws[1]] == ["Grupo — Item", "Grupo — Valor", "Otro"]
    assert ws["A1"].font.bold and ws.freeze_panes == "A2" and ws.auto_filter.ref == "A1:C3"
    assert ws["A2"].value == "007" and ws["B2"].value == 1234567 and ws["C2"].value == 5
    assert ws["B3"].value == 2000 and "$" in ws["B3"].number_format
    assert ws["A3"].value == "=SUMA(A1)" and ws["A3"].data_type == "s"      # jamás fórmula
    vista = wb["P1-T1 vista"]
    assert vista["A2"].value == "Grupo" and any("A2" in str(r) for r in vista.merged_cells.ranges)
    assert wb["Índice"]["H2"].value == "Resumen"            # fila de todo el ancho = título
    assert ws.page_setup.fitToWidth == 1 and ws.sheet_properties.pageSetUpPr.fitToPage
    texto = [r[1].value for r in wb["Texto"].iter_rows(min_row=2)]
    assert texto == ["Primero", "Segundo"]                  # orden de lectura, sin lo de la tabla
    campos = list(wb["Campos"].iter_rows(min_row=2, values_only=True))
    assert campos[0][1] == "Fecha" and campos[0][2] == dt.datetime(2026, 2, 1)
    assert wb["Índice"]["A2"].hyperlink is not None and wb["Índice"]["B2"].value == 1


def test_sin_tablas_no_todo_en_a1(tmp_path):
    doc, _ = _doc()
    salida = tmp_path / "s.xlsx"
    assert documento_a_excel(doc, salida, {}) == 0
    wb = openpyxl.load_workbook(str(salida))
    assert wb.sheetnames == ["Índice", "Texto", "Campos"]
    assert wb["Texto"].max_row == 4


def test_api_excel_con_stub(tmp_path, monkeypatch):
    from legereocr import Legere
    from legereocr.almacen_imagenes import AlmacenImagenes

    doc, _ = _doc()
    ocr = Legere.__new__(Legere)
    monkeypatch.setattr(Legere, "_doc_e_imagenes",
                        lambda self, ruta, pw, hw, con_figuras, imagen_nativas=False:
                        (doc, AlmacenImagenes()))
    import legereocr.salidas.tablas_doc as td
    monkeypatch.setattr(td, "tablas_de_pagina", lambda p, im, **k: [])
    salida = tmp_path / "api.xlsx"
    assert Legere.excel(ocr, "x.png", salida) is doc
    assert openpyxl.load_workbook(str(salida)).sheetnames == ["Índice", "Texto", "Campos"]


def test_componer_encabezado_unico():
    from legereocr.salidas.excel import _componer_encabezado
    assert _componer_encabezado([["Item", "Resp", "Resp", "Estado"], ["Item", "Area", "Persona", "Estado"]])         == ["Item", "Resp — Area", "Resp — Persona", "Estado"]
    assert _componer_encabezado([["G", "G", ""], ["Valor", "Valor", ""]]) == ["G — Valor", "G — Valor (2)", "Columna 3"]
