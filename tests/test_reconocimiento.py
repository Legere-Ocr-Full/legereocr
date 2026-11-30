"""Unidad de helpers del reconocedor (sin modelos): softmax_si_hace_falta.

Fija la guardia contra el doble-softmax silencioso del camino INT8: una matriz
de PROBABILIDADES con una excursión numérica mínima (un valor levemente <0 o
>1, como las que emite el rec cuantizado) debe reconocerse como probabilidades
y devolverse INTACTA — el guard viejo de min/max la tomaba por logits y le
aplicaba softmax (doble softmax → confianzas colapsadas → texto vacío).
"""
from __future__ import annotations

import numpy as np

from legereocr.motores.reconocimiento import softmax_si_hace_falta


def _probs(T=8, C=504, semilla=0) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    logits = rng.standard_normal((T, C)).astype(np.float64)
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True))


def test_probabilidades_normales_pasan_intactas():
    p = _probs()
    out = softmax_si_hace_falta(p)
    assert np.allclose(out, p)              # ya suman 1: no se tocan


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def test_probabilidades_int8_con_excursion_no_se_doble_softmaxean():
    """REGRESIÓN del guard doble-softmax: probs cuantizadas con un −1e-5 / 1+1e-4
    (como emite el rec INT8). El guard NUEVO (suma por fila) las deja intactas;
    el VIEJO (min<0 → 'logits') les habría aplicado softmax, aplastando las
    confianzas — lo demostramos calculando ambos caminos."""
    p = _probs(semilla=1)
    p[0, 3] = -1e-5                          # excursión negativa de cuantización
    p[2, 7] += 1e-4                          # excursión >1 en otra fila
    conf_real = p.max(axis=-1).mean()        # confianza máx media (≈ lo que el rec leería)

    nuevo = softmax_si_hace_falta(p)
    viejo = _softmax(p)                       # lo que el guard de min/max habría hecho

    # el guard nuevo NO toca las probabilidades
    assert np.allclose(nuevo, p, atol=2e-4)
    assert np.isclose(nuevo.max(axis=-1).mean(), conf_real, atol=2e-4)
    # el camino viejo SÍ las habría aplastado (confianza media muy por debajo)
    assert viejo.max(axis=-1).mean() < 0.5 * conf_real


def test_logits_crudos_si_se_softmaxean():
    """Logits de verdad (filas que NO suman 1) → softmax aplicado, salida válida."""
    rng = np.random.default_rng(2)
    logits = rng.standard_normal((6, 504)) * 5.0   # rango amplio, no suma 1
    out = softmax_si_hace_falta(logits)
    assert np.allclose(out.sum(axis=-1), 1.0)      # ya normalizado
    assert out.min() >= 0.0
