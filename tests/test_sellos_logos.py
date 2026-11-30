"""Sellos frente a logos, sellos cortados por el borde y tinta negro-azulada (oct-2026). Todo sintético (PIL/cv2)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark" / "sellos"))
import generar_sellos_v3 as gen  # noqa: E402
from legereocr import sellos  # noqa: E402


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _pagina_con_sello(forma, tinta, variante, semilla):
    rng, rn = random.Random(semilla), np.random.default_rng(semilla)
    img = np.asarray(gen._pagina(rng)).astype(np.float32)
    alfa, caja, _, _ = gen._sello(rng, rn, forma, tinta, variante)
    img = gen._mult(img, alfa, gen.TINTAS[tinta])
    return np.clip(img, 0, 255).astype(np.uint8)[..., ::-1].copy(), caja


@pytest.mark.parametrize("tipo", ["disco_texto", "escudo", "multicolor", "anillo_icono", "banner"])
@pytest.mark.parametrize("semilla", [71001, 71002])
def test_logo_de_color_no_es_sello(tipo, semilla):
    rng = random.Random(semilla)
    im = gen._pagina(rng)
    gen._con_logo(rng, im, tipo)
    assert sellos.localizar_sellos(np.asarray(im)[..., ::-1].copy()) == []


def test_logo_con_aro_pero_sin_letras_queda_como_dudoso():
    rng = random.Random(71003)
    im = gen._pagina(rng)
    gen._logo(rng, "anillo_icono", im, 400, 600)
    img = np.asarray(im)[..., ::-1].copy()
    assert sellos.localizar_sellos(img) == []
    assert all(c.dudoso for c in sellos.localizar_sellos(img, dudosos=True))


@pytest.mark.parametrize("forma,semilla", [("circular", 72001), ("ovalado", 72002), ("rectangular", 72003)])
def test_sello_completo_sigue_localizandose_con_el_filtro(forma, semilla):
    img, caja = _pagina_con_sello(forma, "roja", "completo", semilla)
    cands = sellos.localizar_sellos(img)
    assert len(cands) == 1 and _iou(cands[0].caja, caja) > 0.7 and not cands[0].dudoso


@pytest.mark.parametrize("semilla", [72011, 72012])
def test_sello_negro_azulado_se_localiza(semilla):
    img, caja = _pagina_con_sello("circular", "negro_azul", "completo", semilla)
    cands = sellos.localizar_sellos(img)
    assert any(_iou(c.caja, caja) > 0.6 for c in cands)


def test_sello_circular_cortado_por_el_borde_se_localiza():
    img, caja = _pagina_con_sello("circular", "azul", "completo", 72021)
    x0, y0, x1, y1 = caja
    corte = int(x0 + 0.68 * (x1 - x0))                  # la página termina a un 68 % del sello
    cands = sellos.localizar_sellos(np.ascontiguousarray(img[:, :corte]))
    esperado = (x0, y0, corte, y1)
    hall = [c for c in cands if _iou(c.caja, esperado) > 0.6]
    assert hall and hall[0].parcial and hall[0].forma in ("circular", "ovalado")


def test_pagina_con_texto_negro_y_tinte_azul_general_no_da_sello():
    img = np.full((1700, 1200, 3), (250, 244, 240), np.uint8)       # papel con un leve tinte azul
    for y in range(300, 1500, 40):
        cv2.line(img, (100, y), (1100, y), (30, 28, 26), 3)
    assert sellos.localizar_sellos(img) == []


def _cand(relleno, trazos, color=False):
    return sellos.Candidato("circular", (0, 0, 100, 100), (50.0, 50.0), (50.0, 50.0), 0.0, color,
                            rasgos={"relleno": relleno, "trazos": trazos, "visible": 1.0})


def test_sello_negro_entintado_con_letras_no_es_logo():
    assert sellos._veredicto(_cand(0.65, 13)) == "si"
    assert sellos._veredicto(_cand(0.74, 5)) == "si"


def test_logo_macizo_sigue_descartado():
    assert sellos._veredicto(_cand(0.65, 4)) == "no"         # pocas letras: disco o logo
    assert sellos._veredicto(_cand(0.80, 30)) == "no"        # demasiado relleno
    assert sellos._veredicto(_cand(0.65, 13, color=True)) == "no"   # el color macizo sigue siendo logo


def test_macizo_se_acepta_sin_lectura_y_el_oscuro_normal_no():
    macizo = _cand(0.65, 13)
    macizo.macizo = True
    assert sellos.lectura_valida({"lineas": []}, macizo)
    assert not sellos.lectura_valida({"lineas": []}, _cand(0.40, 13))
