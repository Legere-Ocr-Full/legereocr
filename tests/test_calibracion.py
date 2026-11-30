"""Calibración por temperatura de la confianza CTC (post/calibracion.py).

La constante TEMPERATURA viene del ajuste de fase 0 (benchmark/fase0/
sintetizar.py, corpus GT de semilla 42); aquí se verifica el contrato de la
función — monotonía, rango, punto fijo, NaN — y su cableado en
``resumen_confianza`` / el pipeline, no el valor óptimo (eso es del benchmark).
"""

import json
import math
from statistics import fmean

import pytest

from legereocr.post import TEMPERATURA, calibrar, resumen_confianza
from legereocr.tipos import Linea


def _linea(confianza: float, texto: str = "texto de prueba") -> Linea:
    return Linea(texto=texto, caja=(0.0, 0.0, 1.0, 1.0),
                 confianza=confianza, palabras=[])


def test_temperatura_documentada_enfria():
    """T del ajuste fase 0: > 1 (la confianza CTC viene SOBRE-confiada)."""
    assert TEMPERATURA == pytest.approx(5.504)
    # dirección del efecto: arriba baja, abajo sube (compresión hacia 0.5)
    assert calibrar(0.99) < 0.99
    assert calibrar(0.10) > 0.10


def test_punto_fijo_y_rango():
    """0.5 es punto fijo para CUALQUIER T (logit 0); extremos sin inf/crash."""
    assert calibrar(0.5) == pytest.approx(0.5)
    assert calibrar(0.5, temperatura=37.0) == pytest.approx(0.5)
    for c in (0.0, 1e-9, 0.25, 0.999999, 1.0):
        assert 0.0 <= calibrar(c) <= 1.0
    # el clip del logit deja el tope claramente por debajo de 1: una línea
    # "perfecta" para el rec NO es una línea garantizada (medido en fase 0)
    assert calibrar(1.0) == pytest.approx(0.925, abs=0.005)


def test_monotonia_no_reordena():
    """Calibrar no cambia el ORDEN de las líneas por confianza."""
    crudas = [0.0, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99, 0.999, 1.0]
    calibradas = [calibrar(c) for c in crudas]
    assert calibradas == sorted(calibradas)


def test_t_igual_a_uno_es_identidad():
    for c in (0.1, 0.5, 0.9, 0.99):
        assert calibrar(c, temperatura=1.0) == pytest.approx(c, abs=1e-9)


def test_nan_propaga():
    """Mismo contrato que la media cruda: NaN no se disfraza de número."""
    assert math.isnan(calibrar(float("nan")))


def test_resumen_confianza_trae_calibrada_media():
    """Cableado: la media calibrada es la media de calibrar(c), no otra cosa."""
    confs = [0.99, 0.97, 0.80, 0.55]
    resumen = resumen_confianza([_linea(c) for c in confs])
    esperada = round(fmean(calibrar(c) for c in confs), 4)
    assert resumen["confianza_calibrada_media"] == pytest.approx(esperada, abs=1e-4)
    # con T>1 y confianzas altas, la calibrada queda por debajo de la cruda
    assert resumen["confianza_calibrada_media"] < resumen["confianza_media"]
    json.dumps(resumen)


def test_resumen_vacio_calibrada_none():
    assert resumen_confianza([])["confianza_calibrada_media"] is None
