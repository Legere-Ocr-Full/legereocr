"""Columnas de prosa vs tabla de celdas con texto (195e17d, criterio (d)): la tabla se lee fila a fila."""
from __future__ import annotations

from legereocr.ingesta.orden_nativo import _columnas
from legereocr.ingesta.pdf import PalabraNativa

ALTO, PASO = 10.0, 12.5


def _renglon(x0: float, y: float, n: int = 6) -> list[PalabraNativa]:
    return [PalabraNativa("palabra", (x0 + 40 * i, y, x0 + 40 * i + 35, y + ALTO)) for i in range(n)]


def _prosa(x0: float, lineas: int, y0: float = 50.0, saltos=()) -> list[PalabraNativa]:
    out, y = [], y0
    for i in range(lineas):
        if i in saltos:
            y += 9.0
        out += _renglon(x0, y)
        y += PASO
    return out


def test_dos_columnas_de_prosa_se_separan():
    palabras = _prosa(50, 30) + _prosa(350, 30)
    assert len(_columnas(palabras)) == 2


def test_dos_columnas_de_prosa_con_parrafos_no_sincronizados_se_separan():
    palabras = _prosa(50, 30, saltos=(5, 14, 22)) + _prosa(350, 30, saltos=(8, 17, 26))
    assert len(_columnas(palabras)) == 2


def test_tabla_de_celdas_con_texto_no_se_lee_por_columnas():
    palabras = _prosa(50, 30, saltos=(5, 10, 15, 20, 25)) + _prosa(350, 30, saltos=(5, 10, 15, 20, 25))
    assert len(_columnas(palabras)) == 1
