"""Negrita de rótulos y relleno de cabecera en fotos: contexto (columna de rótulos, franja) en vez de un umbral por palabra."""
from __future__ import annotations

import numpy as np

from legereocr.salidas import tablas_doc as td
from legereocr.salidas import tipografia as tp
from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc


class _Frag:
    def __init__(self, texto, x0, base, em=35.0, negrita=None):
        self.palabras = [(texto, (x0, base - em, x0 + 10 * len(texto), base))]
        self.x0, self.x1, self.base, self.em = x0, x0 + 10 * len(texto), base, em
        self.negrita = negrita if negrita is not None else [False]


def _pagina(pesos_rotulo, peso_valor=1.0):
    """Cinco rótulos alineados a la izquierda, cada uno con su valor a la derecha; ``puntaje`` por fragmento."""
    frags, puntaje = [], []
    for i, p in enumerate(pesos_rotulo):
        frags.append(_Frag("Etiqueta%d" % i, 80, 300 + 44 * i))
        puntaje.append([p])
        frags.append(_Frag("Valor%d" % i, 380, 300 + 44 * i))
        puntaje.append([peso_valor])
    return frags, puntaje


def test_columna_de_rotulos_debiles_va_en_negrita():
    frags, puntaje = _pagina([1.2, 1.19, 1.31, 1.16, 1.4])      # bajo el umbral estricto (~1.5), sobre sus valores
    tp._rotulos_debiles(frags, puntaje)
    assert [f.negrita[0] for f in frags[::2]] == [True] * 5
    assert [f.negrita[0] for f in frags[1::2]] == [False] * 5


def test_texto_regular_con_peso_alto_pero_sin_contraste_no_es_negrita():
    frags, puntaje = _pagina([1.0] * 5, peso_valor=1.0)
    tp._rotulos_debiles(frags, puntaje)
    assert not any(f.negrita[0] for f in frags)
    frags, puntaje = _pagina([1.2] * 5, peso_valor=1.2)       # peso alto de ambos lados: la luz, no la negrita
    tp._rotulos_debiles(frags, puntaje)
    assert not any(f.negrita[0] for f in frags)


def test_una_sigla_corta_o_un_renglon_suelto_no_se_marca():
    frags, puntaje = _pagina([1.2, 1.2])                         # solo dos rótulos: no forman columna
    tp._rotulos_debiles(frags, puntaje)
    assert not any(f.negrita[0] for f in frags)


def _cabecera(colores, razones_cab, razones_cuerpo=0.14):
    celdas, razones = [], {}
    for j, (col, r) in enumerate(zip(colores, razones_cab)):
        c = CeldaDoc(fila=0, columna=j, texto="Col%d" % j, lineas=[object()], fondo=col)
        celdas.append(c)
        razones[id(c)] = r
    for i in range(1, 3):
        for j in range(len(colores)):
            c = CeldaDoc(fila=i, columna=j, texto="x", lineas=[object()])
            celdas.append(c)
            razones[id(c)] = razones_cuerpo
    return TablaDoc(caja=(0, 0, 1, 1), n_filas=3, n_columnas=len(colores), celdas=celdas), razones


def test_cabecera_de_relleno_pesada_parejamente_es_negrita():
    t, r = _cabecera(["E7EDFF"] * 5, [0.152, 0.159, 0.155, 0.148, 0.153])
    td._cabecera_de_relleno_pesada(t, r)
    assert all(c.negrita for c in t.celdas if c.fila == 0)


def test_cabecera_de_relleno_igual_al_cuerpo_no_es_negrita():
    t, r = _cabecera(["E7EDFF"] * 5, [0.141, 0.146, 0.139, 0.143, 0.14])
    td._cabecera_de_relleno_pesada(t, r)
    assert not any(c.negrita for c in t.celdas)


def _imagen_con_franja(oscurece_celda=None):
    img = np.full((200, 500, 3), 255, np.uint8)
    img[20:60, 20:480] = (255, 238, 232)                          # franja azul claro BGR
    if oscurece_celda is not None:
        x0, x1 = oscurece_celda
        img[20:60, x0:x1] = (255, 243, 239)                        # una celda con menos relleno (luz)
    return img


def test_franja_de_relleno_se_completa_en_toda_la_fila():
    img = _imagen_con_franja(oscurece_celda=(260, 380))
    celdas = [CeldaDoc(fila=0, columna=j, caja=(20.0 + 115 * j, 20.0, 20.0 + 115 * (j + 1), 60.0), texto="c%d" % j)
              for j in range(4)]
    celdas += [CeldaDoc(fila=1, columna=j, caja=(20.0 + 115 * j, 80.0, 20.0 + 115 * (j + 1), 120.0), texto="v%d" % j)
               for j in range(4)]
    t = TablaDoc(caja=(20, 20, 480, 120), n_filas=2, n_columnas=4, celdas=celdas)
    td._medir_fondos([t], img)
    assert all(c.fondo for c in celdas if c.fila == 0)
    assert not any(c.fondo for c in celdas if c.fila == 1)
