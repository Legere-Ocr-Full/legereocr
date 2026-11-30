"""Decisiones tomadas con números medidos."""

from __future__ import annotations

from types import SimpleNamespace as NS

from legereocr.tablas import aritmetica


def _tabla(valores: list[str]):
    celdas = [NS(fila=0, columna=0, es_encabezado=True, texto="Valor")]
    celdas += [NS(fila=f + 1, columna=0, es_encabezado=False, texto=v) for f, v in enumerate(valores)]
    return NS(celdas=celdas, encabezados=["Valor"])


def test_total_grande_con_diferencia_de_cientos_no_se_verifica():
    """Con la tolerancia relativa 1e-6, 8.500.000.000 «cuadraba» con sumandos que dan 8.499.999.497 (503 de diferencia)."""
    t = _tabla(["4.000.000.000", "4.499.999.497", "8.500.000.000"])
    assert aritmetica.relaciones_de_tabla(t) == []


def test_numeros_pegados_por_el_ocr_no_se_verifican_por_su_cola():
    t = _tabla(["123456789012345678", "100000000000000000", "223456789012345000"])
    assert aritmetica.relaciones_de_tabla(t) == []


def test_total_exacto_y_redondeo_de_centavo_siguen_verificados():
    exacto = _tabla(["4.000.000.000", "4.500.000.000", "8.500.000.000"])
    assert [r["fila"] for r in aritmetica.relaciones_de_tabla(exacto)] == [3]
    centavo = _tabla(["1.250.000,33", "2.300.000,33", "3.550.000,67"])
    assert [r["fila"] for r in aritmetica.relaciones_de_tabla(centavo)] == [3]
