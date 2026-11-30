"""Figura entera, vuelta 14: la figura se cuelga del flujo (no de la pagina) y una tabla repetida por el layout sale una vez."""
from __future__ import annotations

from types import SimpleNamespace

from legereocr.salidas import tablas_doc as TD
from legereocr.salidas import word as W
from legereocr.salidas.maqueta import FiguraM, Maqueta, Parrafo, Renglon


def _fig(y0, entera=True):
    return FiguraM(figura=SimpleNamespace(entera=entera, png=b"", alt="", caja=(0, 0, 1, 1)), ancho=100, alto=50,
                   x=10, y0=y0, flotante=True)


def _par(y0, antes):
    return Parrafo(renglones=[Renglon(tramos=[])], y0=y0, alto=10.0, antes=antes)


def _maq(elementos, flot):
    return Maqueta(ancho=600, alto=800, margen_izq=50, margen_der=50, margen_sup=40, margen_inf=40,
                   elementos=elementos, flotantes=flot)


def test_la_figura_entera_se_cuelga_del_primer_elemento_a_su_altura():
    a, b, c = _par(40, 0), _par(200, 20), _par(400, 30)
    f = _fig(190)
    anclas, resto = W._anclas_de_flujo(_maq([a, b, c], [f]))
    assert anclas == {id(b): [f]} and resto == []


def test_la_figura_no_entera_sigue_en_la_pagina():
    f = _fig(190, entera=False)
    anclas, resto = W._anclas_de_flujo(_maq([_par(200, 20)], [f]))
    assert anclas == {} and resto == [f]


def test_apagada_con_la_variable(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_FLUJO", "0")
    f = _fig(190)
    anclas, resto = W._anclas_de_flujo(_maq([_par(200, 20)], [f]))
    assert anclas == {} and resto == [f]


def _t(region, n_f, n_c, textos):
    celdas = [SimpleNamespace(texto=x, fila=1, columna=0, colspan=1) for x in textos]
    return SimpleNamespace(region=region, n_filas=n_f, n_columnas=n_c, celdas=celdas)


def test_tabla_con_otra_rejilla_y_mismo_contenido_no_se_repite():
    textos = ["2004", "2003", "202.30", "140.00", "65.03", "34.05", "12.70", "219.54"]
    grande = _t((0, 0, 1000, 400), 9, 6, ["Rotulo A", "Rotulo B"] + textos)
    chica = _t((400, 0, 990, 400), 9, 5, textos)
    assert TD._sin_repetidas([chica, grande]) == [grande]


def test_dos_tablas_distintas_dentro_de_otra_con_texto_distinto_se_conservan():
    a = _t((0, 0, 1000, 100), 3, 3, ["uno", "dos", "tres", "cuatro", "cinco", "seis", "siete"])
    b = _t((0, 200, 1000, 300), 3, 3, ["ocho", "nueve", "diez", "once", "doce", "trece", "catorce"])
    assert len(TD._sin_repetidas([a, b])) == 2


def test_region_fundida_de_dos_tablas_se_quita():
    a = _t((0, 0, 1000, 400), 3, 3, ["a1", "a2", "a3"])
    b = _t((0, 500, 1000, 900), 3, 3, ["b1", "b2", "b3"])
    gigante = _t((0, 0, 1000, 900), 20, 4, ["revuelto"])
    assert TD._sin_repetidas([gigante, a, b]) == [a, b]


def test_figura_pegada_al_pie_no_se_cuelga_del_flujo():
    f = _fig(700)                                    # alto 50: acaba en 750 de 800, 50 pt libres (< holgura)
    anclas, resto = W._anclas_de_flujo(_maq([_par(710, 5)], [f]))
    assert anclas == {} and resto == [f]
