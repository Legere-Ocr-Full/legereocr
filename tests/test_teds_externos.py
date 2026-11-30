"""TEDS / TEDS-struct del benchmark de bancos públicos (``benchmark/tablas/externos``).

La distancia de edición de árboles (Zhang-Shasha) se contrasta con una
referencia recursiva ingenua sobre tablas aleatorias pequeñas.
"""
from __future__ import annotations

import random
import sys
from functools import lru_cache
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "benchmark" / "tablas" / "externos"))
pytest.importorskip("rapidfuzz")
from teds import _coste_renombrar, _distancia, analizar_html, teds  # noqa: E402


def _n(nodo) -> int:
    return 1 + sum(_n(h) for h in nodo.hijos)


def _referencia(a, b, solo_estructura: bool) -> float:
    @lru_cache(None)
    def f(bosque_a, bosque_b):
        if not bosque_a and not bosque_b:
            return 0.0
        if not bosque_a:
            return float(sum(_n(g) for g in bosque_b))
        if not bosque_b:
            return float(sum(_n(x) for x in bosque_a))
        v, w = bosque_a[-1], bosque_b[-1]
        return min(
            f(bosque_a[:-1] + tuple(v.hijos), bosque_b) + 1,
            f(bosque_a, bosque_b[:-1] + tuple(w.hijos)) + 1,
            f(bosque_a[:-1], bosque_b[:-1]) + f(tuple(v.hijos), tuple(w.hijos))
            + _coste_renombrar(v, w, solo_estructura))
    return f((a,), (b,))


def _tabla_aleatoria(rng: random.Random) -> str:
    def celda():
        span = rng.choice(["", ' colspan="2"'])
        texto = "".join(rng.choice("abc") for _ in range(rng.randint(0, 3)))
        return f"<td{span}>{texto}</td>"
    filas = ["<tr>" + "".join(celda() for _ in range(rng.randint(1, 3))) + "</tr>"
             for _ in range(rng.randint(1, 3))]
    return "<table>" + "".join(filas) + "</table>"


def test_distancia_coincide_con_la_referencia():
    rng = random.Random(7)
    for _ in range(40):
        a, b = analizar_html(_tabla_aleatoria(rng)), analizar_html(_tabla_aleatoria(rng))
        for solo in (False, True):
            assert abs(_distancia(a, b, solo) - _referencia(a, b, solo)) < 1e-9


def test_teds_identica_y_distinta():
    t = "<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>"
    assert teds(t, t) == 1.0
    otra = t.replace(">d<", ">x<")
    # una celda con contenido totalmente distinto: pierde 1 de 8 nodos
    assert teds(otra, t) == pytest.approx(1 - 1 / 8)
    assert teds(otra, t, solo_estructura=True) == 1.0


def test_teds_penaliza_la_estructura():
    gt = "<table><tr><td colspan=\"2\">t</td></tr><tr><td>a</td><td>b</td></tr></table>"
    pred = "<table><tr><td>t</td><td></td></tr><tr><td>a</td><td>b</td></tr></table>"
    assert teds(pred, gt, solo_estructura=True) < 1.0
