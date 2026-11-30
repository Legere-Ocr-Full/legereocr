"""Rejilla de respaldo por alineación del texto (C07): tablas sin reglas verticales."""

from __future__ import annotations

from pathlib import Path

import pytest

from legereocr.tablas.alineacion import rejilla_por_alineacion
from legereocr.tablas.cruce import PalabraEnTabla

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
requiere_modelos = pytest.mark.skipif(
    not (MODELOS / "PP-DocLayout-S.onnx").exists()
    and not list(MODELOS.glob("*DocLayout*.onnx")),
    reason="modelos de layout/tablas no descargados")


def _p(texto, x0, y0, x1, y1, idx=0):
    return PalabraEnTabla(texto, (float(x0), float(y0), float(x1), float(y1)), 0.99, idx)


def _tabla_4x4(extra=()):
    columnas = [(100, 140), (300, 560), (800, 860), (1000, 1140)]
    palabras = []
    for r in range(4):
        y = 100 + 60 * r
        for c, (x0, x1) in enumerate(columnas):
            palabras.append(_p(f"c{r}{c}", x0, y, x1, y + 30, idx=r))
    return palabras + list(extra)


def test_cuatro_columnas_alineadas_dan_rejilla_4x4():
    rejilla = rejilla_por_alineacion(_tabla_4x4(), (50, 60, 1200, 360))

    assert rejilla is not None
    assert (rejilla.n_filas, rejilla.n_columnas) == (4, 4)
    assert len(rejilla.celdas) == 16
    # las franjas cubren la región sin huecos: el borde derecho de una columna
    # es el izquierdo de la siguiente
    fila0 = sorted((c for c in rejilla.celdas if c.fila == 0), key=lambda c: c.columna)
    assert all(a.caja[2] == b.caja[0] for a, b in zip(fila0, fila0[1:]))


def test_fila_corta_total_no_impide_la_rejilla():
    total = [_p("TOTAL", 300, 400, 420, 430, idx=4), _p("99", 1000, 400, 1060, 430, idx=4)]

    rejilla = rejilla_por_alineacion(_tabla_4x4(total), (50, 60, 1200, 460))

    assert rejilla is not None
    assert (rejilla.n_filas, rejilla.n_columnas) == (5, 4)


def test_texto_corrido_de_una_columna_no_da_rejilla():
    palabras = [_p("palabra", 100, 100 + 40 * i, 600, 130 + 40 * i) for i in range(6)]

    assert rejilla_por_alineacion(palabras, (50, 60, 700, 360)) is None


def test_columnas_sin_canal_vacio_no_dan_rejilla():
    # los grupos de una fila se solapan en x entre filas: no hay canal limpio
    palabras = []
    for r in range(4):
        y = 100 + 60 * r
        corrimiento = 90 * r
        palabras += [_p("a", 100 + corrimiento, y, 200 + corrimiento, y + 30),
                     _p("b", 400 + corrimiento, y, 500 + corrimiento, y + 30)]

    assert rejilla_por_alineacion(palabras, (50, 60, 1000, 360)) is None


def test_pocas_filas_no_dan_rejilla():
    palabras = [_p("a", 100, 100, 200, 130), _p("b", 500, 100, 600, 130),
                _p("c", 100, 160, 200, 190), _p("d", 500, 160, 600, 190)]

    assert rejilla_por_alineacion(palabras, (50, 60, 700, 230)) is None


@pytest.mark.slow
@requiere_modelos
def test_e2e_tabla_sin_reglas_verticales_sale_con_sus_cuatro_columnas():
    from legereocr import Legere

    ruta = RAIZ / "ejemplos" / "registro_tabla_escaneado.pdf"
    with Legere(perfil="equilibrado", modelos_dir=MODELOS) as legere:
        pagina = legere.analizar(str(ruta), tablas=True).paginas[0]

    assert len(pagina.tablas) == 1
    tabla = pagina.tablas[0]
    assert tabla.n_columnas == 4 and not tabla.dudosa
    assert tabla.encabezados[:4] and len(tabla.celdas) == tabla.n_filas * 4
