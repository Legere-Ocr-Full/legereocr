"""Exportación de tablas a Excel (.xlsx): fidelidad de la rejilla y seguridad.

Todo sintético: se construyen ``Tabla``/``Celda`` a mano (sin modelos ONNX) y
se relee el ``.xlsx`` con openpyxl, igual que haría Excel.
"""
from __future__ import annotations

import pytest

openpyxl = pytest.importorskip("openpyxl")

from legereocr.salidas.excel import escribir_libro, tablas_a_excel
from legereocr.tablas import Celda, Tabla
from legereocr.tipos import Documento, Pagina, Transformacion


def _celda(fila, columna, texto, *, rowspan=1, colspan=1, encabezado=False):
    x0 = 100 + columna * 300
    y0 = 200 + fila * 80
    return Celda(fila=fila, columna=columna, rowspan=rowspan, colspan=colspan,
                 caja=(x0, y0, x0 + 300 * colspan, y0 + 80 * rowspan),
                 texto=texto, confianza=0.9, conf_estructura=0.9, conf_ocr=0.9,
                 es_encabezado=encabezado)


def _tabla(celdas, n_filas, n_columnas, *, dudosa=False, motivo="",
           encabezados=None):
    return Tabla(region=(100, 200, 100 + 300 * n_columnas, 200 + 80 * n_filas),
                 confianza_region=0.95, n_filas=n_filas, n_columnas=n_columnas,
                 celdas=celdas, encabezados=encabezados or [], registros=[],
                 dudosa=dudosa, motivo_dudosa=motivo)


def _tabla_simple():
    celdas = [_celda(0, 0, "ITEM", encabezado=True),
              _celda(0, 1, "VALOR", encabezado=True),
              _celda(1, 0, "Servicio"), _celda(1, 1, "$5.000")]
    return _tabla(celdas, 2, 2, encabezados=["ITEM", "VALOR"])


def test_una_hoja_por_tabla_valores_y_encabezado_negrita(tmp_path):
    salida = tmp_path / "t.xlsx"
    n = escribir_libro([("P1-T1", _tabla_simple())], salida)
    assert n == 1
    wb = openpyxl.load_workbook(str(salida))
    assert wb.sheetnames == ["P1-T1"]
    ws = wb["P1-T1"]
    assert ws.cell(row=1, column=1).value == "ITEM"
    assert ws.cell(row=2, column=2).value == "$5.000"
    assert ws.cell(row=1, column=1).font.bold is True      # encabezado
    assert not ws.cell(row=2, column=1).font.bold          # dato normal
    assert ws.freeze_panes == "A2"                         # encabezado congelado


def test_spans_se_materializan_como_celdas_combinadas(tmp_path):
    """Una celda con colspan/rowspan > 1 sale como rango combinado real."""
    celdas = [_celda(0, 0, "TÍTULO ANCHO", colspan=2, encabezado=True),
              _celda(1, 0, "a"), _celda(1, 1, "b"),
              _celda(2, 0, "alto", rowspan=2), _celda(2, 1, "x"),
              _celda(3, 1, "y")]
    salida = tmp_path / "t.xlsx"
    escribir_libro([("T", _tabla(celdas, 4, 2))], salida)
    wb = openpyxl.load_workbook(str(salida))
    rangos = {str(r) for r in wb["T"].merged_cells.ranges}
    assert "A1:B1" in rangos       # colspan=2 en la fila 0
    assert "A3:A4" in rangos       # rowspan=2 en la columna 0


def test_inyeccion_de_formula_neutralizada(tmp_path):
    """Una celda hostil que empieza con '=' se guarda como TEXTO, no como fórmula."""
    celdas = [_celda(0, 0, "=cmd|' /C calc'!A0"), _celda(0, 1, "+1+1"),
              _celda(1, 0, "@SUM(A1)"), _celda(1, 1, "-2-2")]
    salida = tmp_path / "t.xlsx"
    escribir_libro([("T", _tabla(celdas, 2, 2))], salida)
    wb = openpyxl.load_workbook(str(salida))
    ws = wb["T"]
    for fila, col, esperado in [(1, 1, "=cmd|' /C calc'!A0"), (1, 2, "+1+1"),
                                (2, 1, "@SUM(A1)"), (2, 2, "-2-2")]:
        celda = ws.cell(row=fila, column=col)
        assert celda.value == esperado          # valor intacto
        assert celda.data_type != "f"           # JAMÁS una fórmula ejecutable


def test_nombres_de_hoja_saneados_y_unicos(tmp_path):
    """Caracteres prohibidos y colisiones se resuelven sin reventar Excel."""
    salida = tmp_path / "t.xlsx"
    escribir_libro([("P1:T[1]", _tabla_simple()),
                    ("P1:T[1]", _tabla_simple()),
                    ("x" * 40, _tabla_simple())], salida)
    wb = openpyxl.load_workbook(str(salida))
    for nombre in wb.sheetnames:
        assert len(nombre) <= 31
        assert not (set(nombre) & set(":\\/?*[]"))
    assert len(set(wb.sheetnames)) == 3         # todos únicos


def test_tabla_dudosa_marca_pestana_y_nota(tmp_path):
    salida = tmp_path / "t.xlsx"
    escribir_libro([("D", _tabla(_tabla_simple().celdas, 2, 2,
                                 dudosa=True, motivo="filas no cuadran"))], salida)
    wb = openpyxl.load_workbook(str(salida))
    ws = wb["D"]
    assert ws.sheet_properties.tabColor is not None
    assert ws["A1"].comment is not None and "DUDOSA" in ws["A1"].comment.text


def test_sin_tablas_escribe_hoja_informativa(tmp_path):
    salida = tmp_path / "vacio.xlsx"
    n = escribir_libro([], salida)
    assert n == 0
    wb = openpyxl.load_workbook(str(salida))
    assert wb.sheetnames == ["sin_tablas"]


def test_tablas_a_excel_desde_documento(tmp_path):
    """Conveniencia: consume pagina.tablas y nombra las hojas por página."""
    pagina = Pagina(indice=0, ancho=1700, alto=2200, lineas=[],
                    transformacion=Transformacion(), diagnostico={})
    pagina.tablas = [_tabla_simple(), _tabla_simple()]
    doc = Documento(paginas=[pagina], ruta="x", version_pipeline="test")
    salida = tmp_path / "doc.xlsx"
    n = tablas_a_excel(doc, salida)
    assert n == 2
    wb = openpyxl.load_workbook(str(salida))
    assert wb.sheetnames == ["P1-T1", "P1-T2"]
