"""T06: fila de título combinada y celdas vacías que deben seguir vacías.

Sintético y sin modelos: rejillas armadas a mano.
"""
from __future__ import annotations

from legereocr.salidas.estructura_tabla import (CeldaVisual, TablaVisual,
                                                _repartir_palabras)
from legereocr.tablas.consenso import tabla_desde_visual
from legereocr.tablas.cruce import PalabraEnTabla, es_trazo_espurio, palabras_en_region
from legereocr.tablas.estructura import CeldaEstructura
from legereocr.tablas.registros import (filas_de_titulo, nombres_de_columnas,
                                        titulo_de_tabla)
from legereocr.tipos import Linea, Palabra


def _palabra(texto, caja, conf=0.98):
    return Palabra(texto=texto, caja=caja, confianza=conf)


def _visual_con_titulo(filas_texto, titulo="PRESUPUESTO"):
    """Fila 0 = título combinado de ancho completo; el resto, rejilla regular."""
    cols = len(filas_texto[0])
    celdas = [CeldaVisual(caja=(100, 100, 100 + 100 * cols, 130), fila=0, columna=0,
                          colspan=cols, palabras=[_palabra(titulo, (110, 105, 300, 125))])]
    for f, fila in enumerate(filas_texto, start=1):
        for c, texto in enumerate(fila):
            caja = (100 + 100 * c, 100 + 30 * f, 200 + 100 * c, 130 + 30 * f)
            palabras = [_palabra(texto, (caja[0] + 4, caja[1] + 4, caja[2] - 4, caja[3] - 4))] \
                if texto else []
            celdas.append(CeldaVisual(caja=caja, fila=f, columna=c, palabras=palabras))
    n_filas = len(filas_texto) + 1
    return TablaVisual(caja=(100, 100, 100 + 100 * cols, 100 + 30 * n_filas),
                       n_filas=n_filas, n_columnas=cols, celdas=celdas,
                       fronteras_x=[100 + 100 * i for i in range(cols + 1)],
                       fronteras_y=[100 + 30 * i for i in range(n_filas + 1)])


def test_fila_de_titulo_no_es_el_encabezado():
    tv = _visual_con_titulo([["ITEM", "NOMBRE", "VALOR"],
                             ["uno", "Resmas", "120"],
                             ["dos", "Toner", "30"]])
    tabla = tabla_desde_visual(tv, 0.9, "ambos")
    assert tabla.encabezados == ["ITEM", "NOMBRE", "VALOR"]
    assert tabla.verificacion["titulo"] == "PRESUPUESTO"
    assert len(tabla.registros) == 2
    assert tabla.registros[0]["NOMBRE"] == "Resmas"
    assert [c.es_encabezado for c in tabla.celdas if c.fila <= 1] == [True] * 4
    assert not any(c.es_encabezado for c in tabla.celdas if c.fila >= 2)


def test_titulo_no_aplica_si_la_fila_siguiente_es_de_datos():
    # sin fila de encabezado: la segunda fila trae un número → no hay título
    tv = _visual_con_titulo([["alfa", "beta", "1.500"], ["gamma", "delta", "2.500"]])
    celdas = [CeldaEstructura(fila=c.fila, columna=c.columna, rowspan=c.rowspan,
                              colspan=c.colspan) for c in tv.celdas]
    textos = [c.texto() for c in tv.celdas]
    assert filas_de_titulo(celdas, textos, 3, 3) == 0
    assert titulo_de_tabla(celdas, textos, 3, 3) == ""


def test_titulo_con_thead_de_slanet_solo_sobre_el_titulo():
    # SLANet marca como thead SOLO la fila de título: el encabezado real es la siguiente
    celdas = [CeldaEstructura(fila=0, columna=0, colspan=3, es_encabezado=True)]
    textos = ["PRESUPUESTO"]
    for f, fila in enumerate([["A", "B", "C"], ["x", "y", "z"], ["u", "v", "w"]], start=1):
        for c, t in enumerate(fila):
            celdas.append(CeldaEstructura(fila=f, columna=c))
            textos.append(t)
    encabezados, filas_enc = nombres_de_columnas(celdas, textos, 3)
    assert encabezados == ["A", "B", "C"]
    assert filas_enc == 2


def test_tabla_sin_titulo_conserva_el_comportamiento():
    celdas = [CeldaEstructura(fila=f, columna=c) for f in range(3) for c in range(2)]
    textos = ["H1", "H2", "a", "b", "c", "d"]
    assert nombres_de_columnas(celdas, textos, 2) == (["H1", "H2"], 1)


def test_trazo_suelto_de_baja_confianza_es_espurio():
    assert es_trazo_espurio("-", 0.55)
    assert es_trazo_espurio(" — ", 0.4)
    assert not es_trazo_espurio("-", 0.95)          # un cero impreso de verdad
    assert not es_trazo_espurio("-5", 0.5)
    assert not es_trazo_espurio("a", 0.3)


def test_celda_vacia_no_se_rellena_con_un_trazo_de_regla():
    celdas = [CeldaVisual(caja=(0, 0, 100, 30), fila=0, columna=0),
              CeldaVisual(caja=(100, 0, 200, 30), fila=0, columna=1)]
    palabras = [_palabra("abc", (10, 5, 60, 25)), _palabra("-", (130, 14, 150, 18), 0.55)]
    _repartir_palabras(celdas, palabras)
    assert celdas[0].texto() == "abc"
    assert celdas[1].texto() == ""


def test_palabras_en_region_descarta_el_trazo_espurio():
    linea = Linea(texto="a -", caja=(0, 0, 80, 20), confianza=0.9,
                  palabras=[_palabra("a", (0, 0, 20, 20)), _palabra("-", (40, 8, 60, 12), 0.5)])
    resultado = palabras_en_region([linea], (0, 0, 100, 30))
    assert [p.texto for p in resultado] == ["a"]
    assert isinstance(resultado[0], PalabraEnTabla)
