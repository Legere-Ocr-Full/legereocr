"""Regresiones de estructura (tablas, relaciones, post)."""
from __future__ import annotations

from decimal import Decimal

import pytest

from legereocr.tablas.aritmetica import numero_de
from legereocr.tablas.estructura import CeldaEstructura
from legereocr.tablas.registros import construir_registros, nombres_de_columnas


@pytest.mark.parametrize("texto, esperado", [
    ("0,500", Decimal("0.500")),
    ("0.500", Decimal("0.500")),
    ("0,125", Decimal("0.125")),
    ("00.500", Decimal("0.500")),
    ("1.500", Decimal("1500")),       # es-CO: un solo punto con 3 dígitos detrás son miles
    ("12.345", Decimal("12345")),
    ("1,234,567.89", Decimal("1234567.89")),
])
def test_numero_de_cero_inicial_no_es_miles(texto, esperado):
    valor, porcentaje = numero_de(texto)
    assert valor == esperado and not porcentaje


def _celda(fila, columna):
    return CeldaEstructura(fila, columna, 1, 1, (0, 0, 1, 1), 1.0, False)


def test_encabezados_repetidos_no_chocan_con_sufijo_literal():
    # «A», «A», «A_2»: el sufijo automático de la segunda no puede pisar el nombre literal de la tercera
    celdas = [_celda(0, 0), _celda(0, 1), _celda(0, 2), _celda(1, 0), _celda(1, 1), _celda(1, 2)]
    textos = ["A", "A", "A_2", "1", "2", "3"]
    encabezados, filas_enc = nombres_de_columnas(celdas, textos, 3)
    assert len(set(encabezados)) == 3
    registros = construir_registros(celdas, textos, [1.0] * 6, encabezados, filas_enc, 2)
    valores = [v for k, v in registros[0].items() if k != "_celdas"]
    assert sorted(valores) == ["1", "2", "3"]          # ningún dato se pierde


def test_union_paginas_celda_fuera_de_la_rejilla_no_lanza():
    from legereocr.post.union_paginas import analizar
    from legereocr.tablas import Celda, Tabla
    from legereocr.tipos import Documento, Linea, Pagina, Transformacion

    def tabla():
        celdas = [Celda(fila=0, columna=c, rowspan=1, colspan=1, caja=(10 * c, 0, 10 * c + 9, 9),
                        texto="x", confianza=.9, conf_estructura=.9, conf_ocr=.9) for c in (1, 2)]
        return Tabla(region=(0, 0, 100, 100), confianza_region=.9, n_filas=1, n_columnas=2,
                     celdas=celdas, encabezados=[], registros=[])

    paginas = []
    for i in range(2):
        pagina = Pagina(indice=i, ancho=600, alto=800, lineas=[], transformacion=Transformacion())
        pagina.tablas = [tabla()]
        paginas.append(pagina)
    analizar(Documento(paginas=paginas, ruta="x", version_pipeline="v"))
