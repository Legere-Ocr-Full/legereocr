"""Conciliación de cajas de celda con la estructura de SLANeXt (sintético, sin modelos)."""

from __future__ import annotations

import numpy as np

from legereocr.tablas.conciliacion import (combinar_en_n, completar_celdas, kmeans, reasignar_con_conciliacion,
                                           rejilla_por_geometria, td_por_fila)
from legereocr.tablas.estructura import CeldaEstructura, RejillaTabla


def _rejilla(filas: int, cols: int, spans: dict | None = None) -> RejillaTabla:
    celdas = [CeldaEstructura(fila=f, columna=c) for f in range(filas) for c in range(cols)]
    return RejillaTabla(filas, cols, celdas, 1.0)


def _texto(filas: int, cols: int) -> list[tuple]:
    """Una palabra por celda de una cuadrícula de 100 x 30 px."""
    return [(c * 100 + 10, f * 30 + 5, c * 100 + 80, f * 30 + 25) for f in range(filas) for c in range(cols)]


def test_kmeans_es_determinista_y_separa_grupos():
    pts = np.array([[0, 0], [1, 1], [0, 1], [50, 50], [51, 50], [50, 51]], dtype=float)
    a, b = kmeans(pts, 2), kmeans(pts, 2)
    assert (a == b).all()
    assert len({*a[:3]}) == 1 and len({*a[3:]}) == 1 and a[0] != a[3]


def test_combinar_en_n_devuelve_n_cajas_envolventes():
    cajas = [(0, 0, 10, 10), (12, 0, 20, 10), (100, 100, 110, 110)]
    sal = combinar_en_n(cajas, 2)
    assert len(sal) == 2 and (0, 0, 20, 10) in sal


def test_completar_celdas_recorta_por_puntaje_y_completa_con_texto():
    celdas = [(0, 0, 10, 10), (20, 0, 30, 10), (40, 0, 50, 10)]
    assert completar_celdas(celdas, [0.9, 0.2, 0.8], [], 2) == [(0, 0, 10, 10), (40, 0, 50, 10)]
    final = completar_celdas([(0, 0, 10, 10)], [0.9], [(0, 0, 9, 9), (60, 0, 70, 10), (80, 0, 90, 10)], 2)
    assert len(final) == 2 and (0, 0, 10, 10) in final


def test_td_por_fila_cuenta_las_emitidas():
    assert td_por_fila(_rejilla(3, 2)) == [2, 2, 2]


def test_rejilla_por_geometria_pone_cada_celda_en_su_cuadricula():
    rej = _rejilla(4, 3)
    nueva = rejilla_por_geometria(rej, _texto(4, 3), ancho=300, alto=120)
    assert nueva is not None and len(nueva.celdas) == 12
    for c in nueva.celdas:
        x0, y0, x1, y1 = c.caja
        cx, cy = c.columna * 100 + 45, c.fila * 30 + 15
        assert x0 <= cx <= x1 and y0 <= cy <= y1


def test_rejilla_por_geometria_colspan_cubre_las_bandas():
    celdas = [CeldaEstructura(0, 0, colspan=2), CeldaEstructura(0, 2),
              *(CeldaEstructura(f, c) for f in (1, 2) for c in range(3))]
    rej = RejillaTabla(3, 3, celdas, 1.0)
    nueva = rejilla_por_geometria(rej, _texto(3, 3), ancho=300, alto=90)
    ancha = next(c for c in nueva.celdas if c.colspan == 2)
    assert ancha.caja[2] - ancha.caja[0] > 150


def test_rejilla_por_geometria_sin_canales_es_none():
    texto = [(0, 0, 100, 20), (0, 25, 100, 45)]                    # una sola columna de texto: 3 columnas no caben
    assert rejilla_por_geometria(_rejilla(2, 3), texto, ancho=100, alto=50) is None


def test_reasignar_con_conciliacion_sin_detector_usa_el_texto():
    rej = _rejilla(3, 2)
    nueva = reasignar_con_conciliacion(rej, [], None, _texto(3, 2))
    assert nueva is not None and len(nueva.celdas) == 6
    assert reasignar_con_conciliacion(rej, [], None, []) is None
