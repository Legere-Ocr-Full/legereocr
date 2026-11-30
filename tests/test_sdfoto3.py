"""Fotos, tercera vuelta: vertical con aspecto de texto, fuente acotada al ancho, puntaje de doble lectura."""
from __future__ import annotations

import importlib

import numpy as np

from legereocr import api
from legereocr.tipos import Linea, Palabra

pt = importlib.import_module("legereocr.salidas.pdf_transcrito")


def _ln(texto, caja, conf):
    return Linea(texto=texto, caja=caja, confianza=conf, palabras=[Palabra(texto=texto, caja=caja, confianza=conf)])


def test_vertical_racha_de_un_caracter_no_se_escribe():
    assert not pt._vertical_legible(_ln("mmmmmmm", (10.0, 10.0, 50.0, 300.0), 0.98))
    assert not pt._vertical_legible(_ln("E E E", (10.0, 10.0, 50.0, 300.0), 0.98))
    assert not pt._vertical_legible(_ln("ab- 1", (10.0, 10.0, 50.0, 300.0), 0.98))   # sin token de 4


def test_vertical_real_sigue_escribiendose_y_el_dudoso_no():
    assert pt._vertical_legible(_ln("80193084", (10.0, 10.0, 50.0, 300.0), 0.99))
    assert pt._vertical_legible(_ln("Confidencial", (10.0, 10.0, 50.0, 300.0), 0.95))
    assert not pt._vertical_legible(_ln("80193084", (10.0, 10.0, 50.0, 300.0), 0.60))


def test_fuente_no_pasa_del_ancho_de_la_linea():
    # caja muy alta (70 px) y angosta para su texto: antes la fuente salía por altura y el texto se salía de la caja
    texto = "LORILLARD, INC. Research Center, 420 English Street, P.O. Box 21688"
    linea = _ln(texto, (500.0, 590.0, 1000.0, 660.0), 0.98)
    ops = pt._ops_texto(linea, None, 0.5, 800.0, negrita=False)
    assert b"Tz" in ops
    import re
    tam = float(re.search(rb"(\d+\.?\d*) Tf", ops).group(1))
    assert tam * 0.5 * 0 + tam <= 0.96 * 70 * 0.5       # nunca mayor que la altura de la caja
    assert len(texto) * tam * 0.45 * 0.85 <= 500.0 * 0.5 * 1.25   # cabe en el ancho (con holgura de AFM)


def test_puntaje_prefiere_la_lectura_con_importes():
    def intento(textos, conf):
        return api._IntentoOcr(todas=[_ln(t, (0.0, i * 10.0, 50.0, i * 10.0 + 8), conf) for i, t in enumerate(textos)],
                               n_dudosas=0, n_volteadas=0, reocr={}, limite_det=0)
    con = intento(["ORGANIC PAST", "5.99", "TOTAL", "70.34"], 0.95)
    sin = intento(["ORGANIC PAST", "5.", "TOTAL", "mmmm"], 0.96)
    assert api._puntaje_lectura(con) > api._puntaje_lectura(sin)
    assert api._puntaje_lectura(intento([], 1.0)) == 0.0


def test_escala_uvdoc_apagada_no_toca_la_imagen(monkeypatch):
    from legereocr.pre import foto
    monkeypatch.delenv("LEGERE_FOTO_UVDOC_ESCALA", raising=False)
    img = np.zeros((100, 80, 3), np.uint8)
    assert foto._a_densidad_original(img, {"foto_ocupacion": 0.3}, (100, 80)) is img
    monkeypatch.setenv("LEGERE_FOTO_UVDOC_ESCALA", "2")
    assert foto._a_densidad_original(img, {"foto_ocupacion": 0.25}, (100, 80)).shape[:2] == (50, 40)
