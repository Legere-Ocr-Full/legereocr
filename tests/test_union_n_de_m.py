"""Verificacion: «N de M» pelado y marcas con numero sin parentesis no borran la diferencia entre
lotes, tablas, contratos o habitaciones distintos (veto de digitos); las paginas peladas siguen siendo paginas."""
import pytest

from legereocr.post import union_paginas as up
from tests.test_union_paginas import CAB, filas, par_tablas


def _cab(extra):
    return CAB[:-1] + [extra]


def _une(a, b, monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "marcas,cabfuera")
    d, t = par_tablas([_cab(a)] + filas(1, 12, cab=False), [_cab(b)] + filas(13, 20, cab=False))
    return len(up.analizar(d, t)["tablas"]) == 1


@pytest.mark.parametrize("a,b", [("Lote 1 de 4 Valor total", "Lote 2 de 4 Valor total"),
                                 ("Tabla 1 de 3 Valor", "Tabla 2 de 3 Valor"),
                                 ("Grupo 3 of 5 Total", "Grupo 4 of 5 Total"),
                                 ("Cuadro 1/4 Valor", "Cuadro 2/4 Valor"),
                                 ("Cont. 1 Valor total", "Cont. 2 Valor total"),
                                 ("Suite 1 Tarifa", "Suite 2 Tarifa"),
                                 ("Continuacion 1 de obra Valor", "Continuacion 2 de obra Valor")])
def test_agrupaciones_distintas_no_se_unen(a, b, monkeypatch):
    assert not _une(a, b, monkeypatch)


@pytest.mark.parametrize("a,b", [("Valor total 2 de 6", "Valor total 3 de 6"), ("Valor total (2 de 6)", "Valor total (3 de 6)"),
                                 ("Valor total 2/6", "Valor total 3/6"), ("Hoja 2 de 6 Valor", "Hoja 3 de 6 Valor"),
                                 ("Valor", "Valor (cont. 2)"), ("Cuadro 3 Valor", "Cuadro 3 (continuacion 2) Valor")])
def test_paginas_y_marcas_entre_parentesis_siguen_siendo_continuacion(a, b, monkeypatch):
    assert _une(a, b, monkeypatch)


def test_sin_marcas_conserva_el_numero_de_agrupacion():
    assert up._sin_marcas("Lote 1 de 4 Valor total", True) != up._sin_marcas("Lote 2 de 4 Valor total", True)
    assert up._sin_marcas("Valor total 2 de 6", True) == "valor total"
