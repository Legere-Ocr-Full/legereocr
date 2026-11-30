"""Verificación aritmética de tablas (``tablas.aritmetica``) — pura, sin modelos.

Parseo numérico es-CO (licitaciones) + anglosajón, totales por columna probados con
suma, y la relación multi-lote ENTRE tablas (total CDP = suma de los grupos
de otra página) que motivó la pieza.
"""

from decimal import Decimal

import pytest

from legereocr.tablas import Celda, Tabla
from legereocr.tablas.aritmetica import (anotar_tabla, numero_de,
                                         relacionar_documento,
                                         relaciones_de_tabla)


@pytest.mark.parametrize("texto,esperado", [
    ("$600.901.200", Decimal("600901200")),
    ("$ 200.300.400,00", Decimal("200300400.00")),
    ("1,234,567.89", Decimal("1234567.89")),
    ("0,21", Decimal("0.21")),
    ("0.21", Decimal("0.21")),
    ("123.456", Decimal("123456")),      # sesgo es-CO documentado: 3 dígitos = miles
    ("1.5", Decimal("1.5")),
    ("(123)", Decimal("-123")),          # negativo contable
    ("-45,7", Decimal("-45.7")),
])
def test_numero_de_parsea(texto, esperado):
    parseo = numero_de(texto)
    assert parseo is not None and not parseo[1]
    assert parseo[0] == esperado


@pytest.mark.parametrize("texto", [
    "CUATRO (04) MESES", "", "GRUPO 1", "15 de Marzo de 2026",
    "N/A", "1.2.3.4 numeral", "$", "12-34",
])
def test_numero_de_rechaza_no_numeros(texto):
    assert numero_de(texto) is None


def test_porcentaje_se_marca_y_queda_fuera_de_sumas():
    parseo = numero_de("21%")
    assert parseo == (Decimal("21"), True)


def _tabla(valores_por_columna, encabezados=None, filas_encabezado=1):
    """Tabla mínima: ``valores_por_columna[col] = [texto_fila0, ...]`` (datos)."""
    n_cols = len(valores_por_columna)
    n_filas = filas_encabezado + max(len(v) for v in valores_por_columna)
    celdas = []
    for c in range(n_cols):
        if filas_encabezado:
            celdas.append(Celda(fila=0, columna=c, rowspan=1, colspan=1,
                                caja=(0, 0, 1, 1), texto=f"H{c}",
                                confianza=1.0, conf_estructura=1.0,
                                conf_ocr=None, es_encabezado=True))
        for f, texto in enumerate(valores_por_columna[c]):
            celdas.append(Celda(fila=filas_encabezado + f, columna=c,
                                rowspan=1, colspan=1, caja=(0, 0, 1, 1),
                                texto=texto, confianza=1.0,
                                conf_estructura=1.0, conf_ocr=None,
                                es_encabezado=False))
    return Tabla(region=(0, 0, 100, 100), confianza_region=1.0,
                 n_filas=n_filas, n_columnas=n_cols, celdas=celdas,
                 encabezados=encabezados or [f"H{c}" for c in range(n_cols)],
                 registros=[], dudosa=False, motivo_dudosa="",
                 verificacion={})


def test_total_de_columna_se_prueba_con_suma():
    tabla = _tabla([["a", "b", "c", "d"],
                    ["$100,00", "$250,50", "$49,50", "$400,00"]],
                   encabezados=["DETALLE", "VALOR"])
    relaciones = relaciones_de_tabla(tabla)
    assert len(relaciones) == 1
    r = relaciones[0]
    assert r["tipo"] == "total_columna" and r["columna"] == "VALOR"
    assert r["valor"] == "400.00"
    assert len(r["sumandos_filas"]) == 3


def test_columna_sin_total_no_inventa_relacion():
    tabla = _tabla([["$100", "$200", "$999"]])
    assert relaciones_de_tabla(tabla) == []


def test_anotar_tabla_solo_escribe_si_hay_relaciones():
    con_total = _tabla([["$1.000", "$2.000", "$3.000"]])
    anotar_tabla(con_total)
    assert "aritmetica" in con_total.verificacion
    sin_total = _tabla([["$1.000", "$2.000", "$7.000"]])
    anotar_tabla(sin_total)
    assert "aritmetica" not in sin_total.verificacion


def test_guarda_de_significancia_mata_azar_de_enteros_chicos():
    """Puntajes/rangos chicos (0/3/6/10) no fabrican relaciones: 2 sumandos de
    un dígito son azar (medido en tablas reales); 3+ sumandos o magnitud sí valen."""
    puntajes = _tabla([["2", "4", "6"]])          # 2+4=6 pero trivial
    assert relaciones_de_tabla(puntajes) == []
    con_magnitud = _tabla([["$2.000", "$4.000", "$6.000"]])
    assert len(relaciones_de_tabla(con_magnitud)) == 1
    tres_decimales = _tabla([["0,5", "0,25", "0,25", "1"]])  # 3 sumandos con decimales
    assert len(relaciones_de_tabla(tres_decimales)) == 1


def test_multilote_total_entre_tablas():
    """Multi-lote sintético: el total (otra página) = suma de los grupos."""
    grupos = _tabla([["GRUPO 1", "GRUPO 2", "GRUPO 3"],
                     ["$100.200.300,00", "$ 200.300.400,00",
                      "$300.400.500,00"]],
                    encabezados=["col_1", "col_2"], filas_encabezado=0)
    cdp = _tabla([["1234"], ["15 de Marzo de 2026"], ["$600.901.200"]],
                 encabezados=["Numero", "Fecha", "Valor"])
    anotar_tabla(grupos)
    relaciones = relacionar_documento([(4, [grupos]), (6, [cdp])])
    assert len(relaciones) == 1
    r = relaciones[0]
    assert r["tipo"] == "total_entre_tablas"
    assert r["valor"] == "600901200"
    assert r["suma_de"] == {"pagina": 4, "tabla": 0, "columna": "col_2",
                            "sumandos": 3}
    assert cdp.verificacion["aritmetica_doc"] == [r]


def test_relacionar_documento_sin_coincidencias_no_anota():
    a = _tabla([["$10", "$20"]])
    b = _tabla([["$999"]])
    assert relacionar_documento([(0, [a]), (1, [b])]) == []
    assert "aritmetica_doc" not in a.verificacion
    assert "aritmetica_doc" not in b.verificacion


def test_negativo_indices_consecutivos_no_son_verificacion():
    """Una columna 1,2,3,6 (índices + un entero) no verifica nada."""
    assert relaciones_de_tabla(_tabla([["1", "2", "3", "6"]])) == []
    assert relaciones_de_tabla(_tabla([["1", "2", "3", "4", "10"]])) == []


def test_negativo_enteros_chicos_con_tres_sumandos():
    for col in (["2", "3", "5", "10"],            # puntajes
                ["150", "200", "250", "600"]):    # gramajes de un menú
        assert relaciones_de_tabla(_tabla([col])) == []


def test_negativo_entre_tablas_indices_y_plazos():
    """6 = 1+2+3 de una columna 'Grupo' no verifica un 'Plazo en meses = 6'."""
    grupos = _tabla([["1", "2", "3"]], encabezados=["Grupo"])
    plazo = _tabla([["6"]], encabezados=["Plazo en meses"])
    assert relacionar_documento([(0, [grupos]), (1, [plazo])]) == []
    puntajes = _tabla([["2", "4", "9"]])
    otro = _tabla([["15"]])
    assert relacionar_documento([(0, [puntajes]), (1, [otro])]) == []
    assert "aritmetica_doc" not in otro.verificacion
