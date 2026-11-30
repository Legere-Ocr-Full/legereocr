"""Guarda de color de la vista (``recetas.vista_color_segura``): solo corrige croma inflada o tono girado; lo demás sale intacto (None)."""
import cv2
import numpy as np

from legereocr.pre import recetas

import pytest


@pytest.fixture(autouse=True)
def _opt_in(monkeypatch):
    """LEGERE_VISTA_SEGURA es opt-in por omisión (verificación 3): estas pruebas miden su efecto, así que la encienden."""
    monkeypatch.setenv("LEGERE_VISTA_SEGURA", "1")


def _lab(l, a, b, forma=(200, 300)):
    x = np.zeros((*forma, 3), np.uint8)
    x[:] = (l, a + 128, b + 128)
    return cv2.cvtColor(x, cv2.COLOR_LAB2BGR)


def _croma(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128).mean())


def test_igual_o_gris_no_se_toca():
    ref = _lab(200, 10, 10)
    assert recetas.vista_color_segura(ref, ref.copy()) is None
    gris = cv2.cvtColor(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert recetas.vista_color_segura(ref, gris) is None       # solo pierde croma: blanqueo legítimo


def test_croma_inflada_baja_a_la_original():
    ref = _lab(200, 15, 15)
    infl = _lab(200, 70, 70)
    v = recetas.vista_color_segura(ref, infl)
    assert v is not None and v.shape == ref.shape
    assert _croma(v) < 0.5 * _croma(infl) and abs(_croma(v) - _croma(ref)) < 6


def test_tono_girado_vuelve_al_original():
    ref = _lab(200, 0, -50)         # azul
    girada = _lab(200, -50, 0)      # verde: tono girado, croma parecida
    v = recetas.vista_color_segura(ref, girada)
    assert v is not None
    ab = cv2.cvtColor(v, cv2.COLOR_BGR2LAB).astype(np.float32)[100, 100, 1:] - 128
    assert ab[1] < -30 and abs(ab[0]) < 12


def test_pocos_pixeles_no_actuan(monkeypatch):
    ref = _lab(200, 15, 15, (400, 600))
    out = ref.copy()
    out[:2, :2] = _lab(200, 80, 80, (2, 2))        # << 0.3 % de la página
    assert recetas.vista_color_segura(ref, out) is None


def test_apagado_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_VISTA_SEGURA", "0")
    assert recetas.vista_color_segura(_lab(200, 15, 15), _lab(200, 70, 70)) is None


def test_guarda_conserva_vista_de_croma():
    v = np.zeros((4, 4, 3), np.uint8)
    assert recetas.guarda_vista_color(v, v, v) is v
