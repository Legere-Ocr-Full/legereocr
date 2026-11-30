"""Regresiones: arreglos anteriores que rompían o dejaban a medias otra cosa."""
from __future__ import annotations

import importlib
from decimal import Decimal

import pytest

from legereocr import anclaje
from legereocr.servicio import mcp_stdio

NAN = float("nan")


@pytest.mark.parametrize("cuerpo, esperado", [
    ("1'234'567.50", Decimal("1234567.50")),     # miles suizos con apóstrofo y decimal con punto
    ("1'234'567,50", Decimal("1234567.50")),
    ("1'234'567", Decimal("1234567")),
    ("1'234", Decimal("1234")),
    ("1'500.000", Decimal("1500000")),           # millones colombianos (lo que arregló f4af494f)
    ("1'500,000", Decimal("1500000")),
])
def test_apostrofo_en_cuerpo_numerico(cuerpo, esperado):
    cands = anclaje._parse_cuerpo(cuerpo, "")
    assert cands and cands[0][0] == esperado


@pytest.mark.parametrize("id_rpc", [[NAN], {"a": NAN}])
def test_serializar_no_recursa_con_id_invalido_y_no_finito(id_rpc):
    out = mcp_stdio._serializar({"jsonrpc": "2.0", "id": id_rpc, "result": {"x": NAN}})
    assert b'"id": null' in out and b"NaN" not in out


def test_serializar_conserva_el_id_valido():
    out = mcp_stdio._serializar({"jsonrpc": "2.0", "id": "abc", "result": {"x": NAN}})
    assert b'"id": "abc"' in out


@pytest.mark.parametrize("modulo, var, funcion", [
    ("legereocr.motores.giro", "LEGERE_GIRO_PISO_ESCASAS", "piso_confianza_escasa"),
    ("legereocr.motores.recorte", "LEGERE_FACTOR_UNION", "_factor_union"),
    ("legereocr.motores.recorte", "LEGERE_FACTOR_HUECO", "_factor_hueco"),
    ("legereocr.pre.diagnostico", "LEGERE_CJK_RUIDO_FONDO", "_umbral_fondo_fuerte_cjk"),
    ("legereocr.pre.recetas", "LEGERE_NIVELES_CT_MAX", "_niveles_contraste_max"),
    ("legereocr.pre.recetas", "LEGERE_CJK_CLAHE_CT", "_clahe_cjk_max"),
    ("legereocr.tablas.bandas", "LEGERE_TABLAS_BANDAS_RAZON", "razon"),
    ("legereocr.tablas.bandas", "LEGERE_TABLAS_BANDAS_DENSIDAD", "densidad_minima"),
    ("legereocr.tablas.seleccion", "LEGERE_TABLAS_TF_MARGEN", "margen"),
    ("legereocr.tablas.tableformer", "LEGERE_TF_MAX_SEGUNDOS", "max_segundos"),
    ("legereocr.pre.reescalado", "LEGERE_REESCALA_MAX", "escala_max"),
    ("legereocr.motores.espacios", "LEGERE_ESPACIOS", "umbral_espacios"),
])
@pytest.mark.parametrize("valor", ["nan", "inf"])
def test_variables_numericas_no_finitas_rigen_el_default(monkeypatch, modulo, var, funcion, valor):
    f = getattr(importlib.import_module(modulo), funcion)
    monkeypatch.delenv(var, raising=False)
    defecto = f()
    monkeypatch.setenv(var, valor)
    assert f() == defecto


@pytest.mark.parametrize("texto, valor", [
    ("1'500.000", "1500000"), ("1'500.000,50", "1500000.50"), ("12'345.678", "12345678"),
    ("1'234'567.50", "1234567.50"), ("1'500", "1500"), ("2'000.000.000", "2000000000"),
])
def test_apostrofo_de_millones_con_y_sin_decimales(texto, valor):
    from decimal import Decimal
    from legereocr.anclaje import _parse_cuerpo
    assert _parse_cuerpo(texto, "es")[0][0] == Decimal(valor)
