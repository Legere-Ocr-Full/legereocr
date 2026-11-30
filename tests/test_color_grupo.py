"""Color de tinta por grupo: un encabezado de color de una tabla fotografiada (croma a medias por JPEG y desenfoque,
sobre un fondo de color) sale de un solo color; un croma a medias suelto o una luz de color no pintan nada.
Todo sintetico, sin modelos."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from legereocr.salidas import tipografia as tp

TINTA = (110, 85, 70)            # BGR: azul grisaceo, saturacion de la absorcion ~0.2 (bajo el umbral de una palabra suelta)
CELESTE = (243, 232, 226)        # BGR del fondo de la celda


def _frag(palabras, base, em=30.0):
    return SimpleNamespace(palabras=palabras, em=em, base=float(base), negrita=[], cursiva=[], color=[])


def _pagina(encabezado=True, palabras_enc=("ITEM", "DESCRIPCION", "CANTIDAD", "TOTAL"), solo_una=False):
    img = np.full((1000, 1000, 3), 255, np.uint8)
    frags = []
    for fila in range(9):                                   # cuerpo negro: da la referencia del texto neutro
        y = 380 + 60 * fila
        for x in (40, 340, 640):
            cv2.putText(img, "WORD", (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
            frags.append(_frag([("WORD", (x - 10, y - 36, x + 200, y + 10))], y))
    if encabezado:
        cv2.rectangle(img, (20, 60), (980, 140), CELESTE, -1)
        xs = [40, 260, 560, 800]
        for i, (x, t) in enumerate(zip(xs, palabras_enc)):
            if solo_una and i > 0:
                break
            cv2.putText(img, t, (x, 115), cv2.FONT_HERSHEY_DUPLEX, 1.1, TINTA, 3, cv2.LINE_AA)
            frags.append(_frag([(t, (x - 5, 80, x + 24 * len(t), 125))], 115))
    return cv2.GaussianBlur(img, (3, 3), 0.7), frags


def test_encabezado_de_color_a_medias_sale_de_un_solo_color():
    img, frags = _pagina()
    tp.colorear(frags, tp.Medidor(img, None, tam_ref=30.0))
    enc = [f.color[0] for f in frags[27:]]
    assert all(c is not None for c in enc)                           # sin el grupo, ninguna pasa el umbral de una palabra
    assert len(set(enc)) == 1
    r, g, b = enc[0]
    assert b > r and b > g                                           # tono azul
    assert all(f.color[0] is None for f in frags[:27])               # el cuerpo negro no se pinta


def test_una_palabra_suelta_de_croma_a_medias_no_se_pinta():
    img, frags = _pagina(solo_una=True)
    tp.colorear(frags, tp.Medidor(img, None, tam_ref=30.0))
    assert all(f.color[0] is None for f in frags)


def test_papel_con_luz_de_color_no_pinta_ningun_grupo():
    img, frags = _pagina(encabezado=False)
    img = (img.astype(np.float32) * np.array([0.8, 0.9, 1.0], np.float32)[None, None, :]).astype(np.uint8)
    tp.colorear(frags, tp.Medidor(img, None, tam_ref=30.0))
    assert all(f.color[0] is None for f in frags)


def test_palabra_corta_toma_el_color_de_su_renglon_solo_si_todas_las_medidas_lo_comparten():
    a = _frag([("V.", (0, 0, 5, 5)), ("unitario", (10, 0, 90, 5))], 100)
    a.color = [None, (8, 28, 75)]
    b = _frag([("V.", (0, 0, 5, 5)), ("unitario", (10, 0, 90, 5)), ("Total", (100, 0, 150, 5))], 200)
    b.color = [None, (8, 28, 75), None]
    tp._color_de_cortas([a, b])
    assert a.color[0] == (8, 28, 75) and b.color[0] is None


def test_tinta_saturada_oscura_conserva_el_tono_sin_volverse_negra():
    img = np.full((900, 900, 3), 255, np.uint8)
    frags = []
    colores = [(150, 40, 0)] + [(110, 110, 110)] * 10               # BGR: azul oscuro; el resto, un texto gris (referencia floja)
    for fila, color in enumerate(colores):
        y = 60 + 70 * fila
        cv2.putText(img, "WORD", (40, y), cv2.FONT_HERSHEY_DUPLEX, 1.6, color, 4, cv2.LINE_AA)
        frags.append(_frag([("WORD", (30, y - 40, 260, y + 12))], y))
    img = cv2.GaussianBlur(img, (5, 5), 1.6)                        # el desenfoque baja la absorcion: la escala sobrepasa 1
    tp.colorear(frags, tp.Medidor(img, None, tam_ref=30.0))
    r, g, b = frags[0].color[0]
    assert b > 90 and b > g > r + 15                                # azul reconocible (antes: R y G recortados a 0)


def test_celdas_de_encabezado_de_color_llevan_color_texto_en_el_word():
    from legereocr.salidas.tablas_doc import _medir_color_texto
    from legereocr.tipos import Linea, Palabra

    img, frags = _pagina()
    lineas = [Linea(f.palabras[0][0], f.palabras[0][1], 0.9, [Palabra(f.palabras[0][0], f.palabras[0][1], 0.9)])
              for f in frags]
    celdas = [SimpleNamespace(lineas=[ln], color_texto="") for ln in lineas[27:]]          # el encabezado
    cuerpo = SimpleNamespace(lineas=[lineas[0]], color_texto="")
    _medir_color_texto([SimpleNamespace(celdas=celdas + [cuerpo])], img, lineas)
    assert all(c.color_texto for c in celdas) and len({c.color_texto for c in celdas}) == 1
    assert cuerpo.color_texto == ""
