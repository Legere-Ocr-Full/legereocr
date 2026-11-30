"""Números: un mismo texto debe dar el mismo valor en todos los analizadores, y ninguno inventa uno."""
from __future__ import annotations

import random
import re
from decimal import Decimal

import pytest

from legereocr.dominios.es_legal import monto_cop
from legereocr.graficos.chart2table import parsear_numero
from legereocr.salidas.excel import tipar_columna, tipar_valor
from legereocr.tablas.aritmetica import numero_de


# ---------------------------------------------------------------- aritmetica
@pytest.mark.parametrize("texto,esperado", [
    ("-0,500", Decimal("-0.5")), ("-0.500", Decimal("-0.5")), ("+0,500", Decimal("0.5")),
    ("$-0,500", Decimal("-0.5")), ("-$0,500", Decimal("-0.5")), ("-1.234", Decimal("-1234")),
    ("−5", Decimal("-5")), ("$−1.234,5", Decimal("-1234.5")),
])
def test_aritmetica_signo_no_cambia_la_lectura(texto, esperado):
    assert numero_de(texto) == (esperado, False)


@pytest.mark.parametrize("texto", ["(-5)", "(+5)", "($-5)", "(-1.234,5)"])
def test_aritmetica_parentesis_con_signo_no_es_numero(texto):
    assert numero_de(texto) is None            # antes «(-5)» salia +5


# --------------------------------------------------------------------- excel
@pytest.mark.parametrize("texto", ["0.500", "-0.500", "0.250", "(-5)", "01/01/1850", "31/12/1899", "1899-12-31"])
def test_excel_no_inventa_valor(texto):
    assert tipar_valor(texto) == (texto, None)


def test_excel_cero_coma_en_columna_en_no_es_500():
    assert tipar_columna(["1,234.5", "0,500"])[1][0] == "0,500"
    assert tipar_columna(["1.234,5", "0,500"])[1][0] == 0.5


def test_excel_fechas_validas_y_codigos_siguen_igual():
    assert tipar_valor("03/04/2026")[0].month == 4          # dd/mm por defecto
    assert tipar_valor("1900-01-01")[0].year == 1900
    assert tipar_valor("000123") == ("000123", None)
    assert tipar_valor("202600000926") == (202600000926, "0")


# ------------------------------------------------------------------ es_legal
@pytest.mark.parametrize("texto", ["0,500", "0.500", "$0.500", "(0,500)", ".5", ",5", "$ .500"])
def test_monto_cop_no_inventa_quinientos(texto):
    assert monto_cop(texto) is None


def test_monto_cop_sigue_leyendo_lo_valido():
    assert monto_cop("0,50") == 0.5 and monto_cop("$45.000.000,") == 45000000 and monto_cop("1,234,567.89") == 1234567.89


# ----------------------------------------------------------------- chart2table
@pytest.mark.parametrize("texto", ["1,2,3", "1.2.3,4", "1.23.456", "12.5.3", "1..2", "1,23,456"])
def test_grafico_miles_mal_formados_no_son_numero(texto):
    assert parsear_numero(texto) is None


def test_grafico_lo_valido_sigue_igual():
    assert parsear_numero("1.234.5") == 1234.5 and parsear_numero("1,234,567") == 1234567.0
    assert parsear_numero("12.345.678,9") == 12345678.9 and parsear_numero("-1.234,56") == -1234.56


# --------------------------------------------------------------------- sellos
def test_fecha_de_dos_cifras_no_es_futura():
    from legereocr.sellos import fecha_de
    assert fecha_de("15/03/98") == "1998-03-15"
    assert fecha_de("15/03/26") == "2026-03-15"


# ------------------------------------------------------- propiedad: coherencia
def _formato(v: Decimal, loc: str, miles: str | None, dec: int) -> str:
    ent, _, fr = f"{v:.{dec}f}".partition(".")
    if miles:
        grupos = []
        while ent:
            grupos.insert(0, ent[-3:])
            ent = ent[:-3]
        ent = {"es": ".", "en": ","}[miles].join(grupos)
    return ent + (("," if loc == "es" else ".") + fr if fr else "")


def test_propiedad_los_analizadores_coinciden_con_el_valor_original():
    rnd = random.Random(2026)
    for _ in range(4000):
        n = rnd.randint(1, 11)
        dec = rnd.choice([0, 1, 2, 2])
        v = Decimal(rnd.randint(10 ** (n - 1), 10 ** n - 1))
        if dec:
            v += Decimal(rnd.randint(0, 10 ** dec - 1)) / 10 ** dec
        loc = rnd.choice(["es", "en"])
        cuerpo = _formato(v, loc, rnd.choice([None, loc, loc]), dec)
        solo = re.sub(r"[^\d.,]", "", cuerpo)
        seps = [c for c in solo if c in ".,"]
        if len(seps) == 1 and len(solo.split(seps[0])[1]) == 3:
            continue                              # ambiguo y documentado (1.234 es mil doscientos treinta y cuatro)
        t = rnd.choice(["", "$", "$ "]) + cuerpo
        assert numero_de(t) == (v, False), t
        assert abs(Decimal(str(monto_cop(t))) - v) < Decimal("0.001"), t
        x = tipar_valor(t)
        assert x[1] is None or abs(Decimal(str(x[0])) - v) < Decimal("0.001"), (t, x)
        c = parsear_numero(t.replace("$", ""))
        assert c is None or abs(c - float(v)) <= 1e-9 * max(1.0, float(v)), (t, c)


# --------------------------------------------------------------- letras / anclaje
@pytest.mark.parametrize("texto", ["cinco mil quinientos mil", "dos mil trescientos mil pesos", "mil mil"])
def test_monto_en_letras_dos_mil_en_un_grupo_no_se_suma(texto):
    from legereocr.dominios.es_legal import monto_en_letras
    assert monto_en_letras(texto) is None            # antes «dos mil trescientos mil» daba 302000


def test_monto_en_letras_lo_valido_sigue_igual():
    from legereocr.dominios.es_legal import monto_en_letras
    assert monto_en_letras("mil millones") == 10 ** 9 and monto_en_letras("un millon mil") == 1_001_000
    assert monto_en_letras("tres millones doscientos mil cuatrocientos") == 3_200_400
    assert monto_en_letras("dos mil quinientos") == 2500


def test_anclaje_apostrofo_de_millones_es_mil_veces_mas():
    from legereocr.anclaje import _parse_cuerpo
    assert _parse_cuerpo("1'500.000", "es")[0][0] == Decimal("1500000")      # antes 1500
    assert _parse_cuerpo("1.500.000", "es")[0][0] == _parse_cuerpo("1'500.000", "es")[0][0]
    assert monto_cop("$1'500.000") == 1500000


def test_nit_valido_no_lanza_con_digitos_no_ascii():
    from legereocr.dominios.es_legal import corregir_campo, nit_valido
    assert nit_valido("٨٠٠١٩٧٢٦٨-٤") is False      # antes ValueError
    assert corregir_campo("nit", "٨٠٠١٩٧٢٦٨-٤").valido is False
    assert nit_valido("901.234.567-7") is True


def _tabla_sintetica(cols, encabezados):
    from types import SimpleNamespace as NS
    celdas = [NS(texto=t, fila=f + 1, columna=c, es_encabezado=False) for c, v in enumerate(cols) for f, t in enumerate(v)]
    return NS(celdas=celdas, encabezados=encabezados, verificacion={})


def test_aritmetica_encabezados_repetidos_no_comparten_el_total():
    from legereocr.tablas.aritmetica import anotar_tabla, relacionar_documento
    a = _tabla_sintetica([["1.000.000", "2.000.000", "3.000.000"], ["5.000.000", "7.000.000"]], ["Valor", "Valor"])
    anotar_tabla(a)
    b = _tabla_sintetica([["12.000.000"]], ["Total"])
    rel = relacionar_documento([(0, [a]), (1, [b])])
    assert len(rel) == 1 and rel[0]["suma_de"]["sumandos"] == 2        # antes: [] (la 2.ª columna "Valor" se descartaba)
