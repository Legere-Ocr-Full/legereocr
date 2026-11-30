"""Pie de totales de una factura en una sola fila, fila fantasma sobre la tabla y pie del Word (todo sintético).

Una columna de montos alineada a la derecha llena su celda: no es un párrafo envuelto, así que las filas
«Subtotal / IVA / Total» que SLANet fundió en una se parten en tres. Además, la fila de texto que SLANet recoge por
encima de la región se quita, y el Word saca el pie de la tabla para dejarlo como texto.
"""

from __future__ import annotations

from dataclasses import dataclass

from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc, _pie_como_texto, _quitar_fila_de_fuera
from legereocr.tablas.filas import partir_filas
from legereocr.tipos import Linea


@dataclass
class _Cel:
    fila: int
    columna: int
    rowspan: int = 1
    colspan: int = 1
    es_encabezado: bool = False
    caja: tuple = (0.0, 0.0, 0.0, 0.0)


@dataclass
class _Pal:
    texto: str
    caja: tuple
    linea_idx: int


def _fila_pie(textos_rotulo: list[str], textos_monto: list[str], ancho_monto: float = 300.0):
    """Una fila fundida: celda de rótulos (colspan 4, ancha) y celda de montos (angosta, llena de cifras)."""
    celdas = [_Cel(0, 0, colspan=4), _Cel(0, 4)]
    cajas = [(0.0, 0.0, 1400.0, 200.0), (1400.0, 0.0, 1400.0 + ancho_monto, 200.0)]
    rot, mon = [], []
    for i, (r, m) in enumerate(zip(textos_rotulo, textos_monto)):
        y = 10.0 + 60.0 * i
        rot.append(_Pal(r, (1250.0, y, 1380.0, y + 45.0), i))
        mon.append(_Pal(m, (1410.0 + 40.0, y, 1400.0 + ancho_monto - 5.0, y + 45.0), 10 + i))
    return celdas, cajas, [rot, mon]


def test_pie_de_montos_alineados_a_la_derecha_se_parte_en_tres_filas():
    celdas, cajas, por = _fila_pie(["Subtotal", "IVA 19 %", "TOTAL A PAGAR"],
                                   ["$ 6.017.000", "$ 1.143.230", "$ 7.160.230"])
    nuevas, _, _, n = partir_filas(celdas, cajas, por, 1)
    assert n == 3
    assert sorted({c.fila for c in nuevas}) == [0, 1, 2]


def test_parrafo_envuelto_de_palabras_sigue_sin_partirse():
    celdas = [_Cel(0, 0), _Cel(0, 1)]
    cajas = [(0.0, 0.0, 300.0, 200.0), (300.0, 0.0, 600.0, 200.0)]
    por = [[_Pal("texto largo de un parrafo", (0.0, 10.0 + 60.0 * i, 290.0, 55.0 + 60.0 * i), i) for i in range(3)],
           [_Pal("otro parrafo largo envuelto aqui", (300.0, 10.0 + 60.0 * i, 590.0, 55.0 + 60.0 * i), 10 + i)
            for i in range(3)]]
    _, _, _, n = partir_filas(celdas, cajas, por, 1)
    assert n == 1


def _celda(f, c, texto, caja, colspan=1):
    ln = Linea(texto=texto, caja=caja, confianza=0.9, palabras=[]) if texto else None
    return CeldaDoc(fila=f, columna=c, colspan=colspan, caja=caja, texto=texto, lineas=[ln] if ln else [])


def test_fila_fantasma_sobre_la_region_se_quita():
    celdas = [_celda(0, 1, "Forma de pago: Credito", (260, 688, 980, 734))]
    for c, t in enumerate(["Item", "Descripcion", "Cant.", "Unitario", "Total"]):
        celdas.append(_celda(1, c, t, (100 + 300 * c, 768, 380 + 300 * c, 829)))
    for c, t in enumerate(["1", "Resmas", "40", "$ 1.000", "$ 40.000"]):
        celdas.append(_celda(2, c, t, (100 + 300 * c, 860, 380 + 300 * c, 900)))
    t = TablaDoc(caja=(100, 706, 1600, 1000), n_filas=3, n_columnas=5, celdas=celdas,
                 fronteras_y=[706, 760, 850, 1000], origen="nivel3")
    _quitar_fila_de_fuera(t)
    assert t.n_filas == 2 and min(c.fila for c in t.celdas) == 0
    assert t.fronteras_y == [760, 850, 1000]


def test_pie_se_saca_de_la_tabla_para_el_word():
    celdas = []
    for f in range(3):
        for c, t in enumerate(["1", "Resmas", "40", "$ 1.000", "$ 40.000"]):
            celdas.append(_celda(f, c, t, (100 + 300 * c, 100 + 60 * f, 380 + 300 * c, 150 + 60 * f)))
    celdas.append(_celda(3, 0, "Subtotal", (100, 300, 1000, 350), colspan=4))
    celdas.append(_celda(3, 4, "$ 120.000", (1000, 300, 1600, 350)))
    celdas.append(_celda(4, 0, "TOTAL A PAGAR", (100, 360, 1000, 410), colspan=4))
    celdas.append(_celda(4, 4, "$ 142.800", (1000, 360, 1600, 410)))
    t = TablaDoc(caja=(100, 90, 1600, 420), n_filas=5, n_columnas=5, celdas=celdas,
                 fronteras_y=[90, 150, 210, 270, 355, 420], origen="nivel3")
    _pie_como_texto(t)
    assert t.n_filas == 3 and all(c.fila < 3 for c in t.celdas)
    assert t.caja[3] < 300


def test_tabla_sin_pie_no_cambia():
    celdas = [_celda(f, c, "x" if c < 4 else "$ 5", (0, 0, 1, 1)) for f in range(5) for c in range(5)]
    t = TablaDoc(caja=(0, 0, 10, 10), n_filas=5, n_columnas=5, celdas=celdas, origen="nivel3")
    _pie_como_texto(t)
    assert t.n_filas == 5
