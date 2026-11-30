"""Figura entera, octava vuelta: piezas lado a lado en una columna, rotulos absorbidos, un corte por renglon, firmas que son graficos."""
from __future__ import annotations

import cv2
import numpy as np

from legereocr.salidas import figuras_doc as fd
from legereocr.salidas import maqueta as Q
from legereocr.salidas.figuras_doc import FiguraDoc, _renglones_firmes, _recortar_piezas, _rotulos_de
from legereocr.salidas.maqueta import Banda, Columna, FiguraM
from legereocr.tipos import Palabra


class _Fig:
    caja = (0.0, 0.0, 10.0, 10.0)
    png = b""
    clase = "grafico"
    palabras: list = []


def test_piezas_lado_a_lado_en_una_columna_flotan_solo_con_figura_entera():
    a = FiguraM(figura=_Fig(), ancho=30, alto=90, x=40, y0=100)
    b = FiguraM(figura=_Fig(), ancho=30, alto=70, x=100, y0=120)
    banda = Banda(columnas=[Columna(ancho=200, elementos=[a, b])], y0=100)
    elementos, flotan = Q._flotar_figuras_de_fila([banda], False)
    assert flotan == [] and banda.columnas[0].elementos == [a, b]               # sin la opcion, nada cambia
    elementos, flotan = Q._flotar_figuras_de_fila([banda], True)
    assert set(map(id, flotan)) == {id(a), id(b)} and a.flotante and b.flotante
    assert banda.columnas[0].elementos == [] and (a.x, a.y0) == (40, 100)       # se quedan donde estaban


def test_rotulo_corto_junto_a_tinta_se_absorbe_y_la_prosa_se_corta():
    tinta = np.ones((400, 400), bool)
    caja = (0.0, 0.0, 400.0, 400.0)
    eje = Palabra("rotulo", (-40.0, 150.0, 60.0, 170.0), 0.97)                  # corto, solo: es un rotulo
    nuc = _renglones_firmes([eje])
    rot = _rotulos_de([eje], None, 1000.0)
    assert rot and any(n in rot for n, _ in nuc)
    n = _recortar_piezas(caja, nuc, tinta, 0, 0, rotulos=rot)
    assert n and n[0][0] <= -35.0 and n[0][1] == 0.0 and n[0][3] == 400.0       # la caja CRECE hasta contenerlo
    # tres renglones de ancho parecido apilados con la misma sangria: un parrafo, no un rotulo
    lin = [Palabra("palabra", (-40.0, 100.0 + 25 * i, 60.0, 120.0 + 25 * i), 0.97) for i in range(3)]
    assert not _rotulos_de(lin, None, 1000.0)


def test_rotulo_sin_tinta_junto_no_se_absorbe():
    tinta = np.zeros((400, 400), bool)
    tinta[:, 300:] = True                                                       # la tinta esta lejos del rotulo
    caja = (0.0, 0.0, 400.0, 400.0)
    p = Palabra("rotulo", (-40.0, 150.0, 60.0, 170.0), 0.97)
    nuc = _renglones_firmes([p])
    n = _recortar_piezas(caja, nuc, tinta, 0, 0, rotulos=_rotulos_de([p], None, 1000.0))
    assert n and n[0][0] > 0.0                                                  # se corta como prosa, no se absorbe


def test_un_renglon_arriba_y_otro_abajo_se_cortan_cada_uno_por_su_lado():
    tinta = np.ones((400, 400), bool)
    caja = (0.0, 0.0, 400.0, 400.0)
    arriba = Palabra("encabezado", (50.0, -40.0, 390.0, 12.0), 0.97)
    abajo = Palabra("pie de pagina", (50.0, 388.0, 390.0, 440.0), 0.97)
    nuc = _renglones_firmes([arriba, abajo])
    n = _recortar_piezas(caja, nuc, tinta, 0, 0)
    assert n and n[0][1] >= 5.0 and n[0][3] <= 395.0
    fd._CRUCE_CORTE_UNO = False
    try:
        assert _recortar_piezas(caja, nuc, tinta, 0, 0) is None                 # con un solo corte para ambos no hay figura
    finally:
        fd._CRUCE_CORTE_UNO = True


def _fig_color(dibujo) -> FiguraDoc:
    rgba = np.zeros((120, 160, 4), np.uint8)
    dibujo(rgba)
    ok, buf = cv2.imencode(".png", rgba)
    assert ok
    return FiguraDoc(caja=(100.0, 100.0, 260.0, 220.0), png=buf.tobytes(), clase="firma", transparente=True)


def test_curvas_anidadas_no_son_firma_y_un_trazo_con_ejes_si():
    def anidadas(a):
        for r in (50, 35, 20, 8):
            cv2.circle(a, (80, 60), r, (255, 0, 0, 255), 2)
    assert fd._anidadas_de(_fig_color(anidadas)) >= 3
    assert fd._es_grafico_de_color(_fig_color(anidadas))

    def trazo(a):
        pts = np.array([[10, 90], [40, 30], [70, 100], [110, 20], [150, 80]], np.int32)
        cv2.polylines(a, [pts], False, (255, 0, 0, 255), 3)
        cv2.line(a, (10, 105), (150, 105), (255, 0, 0, 255), 2)
        cv2.line(a, (10, 10), (10, 110), (255, 0, 0, 255), 2)                    # subrayado y vertical: sigue siendo firma
        cv2.circle(a, (120, 50), 14, (255, 0, 0, 255), 2)                        # un lazo no basta
    assert not fd._es_grafico_de_color(_fig_color(trazo))
    assert not fd._es_grafico_de_color(FiguraDoc(caja=(0.0, 0.0, 5.0, 5.0), png=b"", clase="firma"))
