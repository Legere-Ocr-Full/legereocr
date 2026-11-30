"""Recibos fotografiados: el aplanado de fondo no se contamina con la mesa oscura y la relectura de tickets va sin
preprocesado (``benchmark/recibos/RESULTADOS-recibos2-oct23.md``). Imágenes sintéticas."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from legereocr import recibo_auto
from legereocr.pre import diagnostico, recetas


def _ticket_sobre_mesa(con_mesa: bool = True) -> np.ndarray:
    """Papel claro (210) con renglones de texto gris (110) y, a la izquierda, una mesa oscura (25)."""
    img = np.full((300, 400, 3), 210, np.uint8)
    for y in range(30, 280, 28):
        img[y:y + 8, 190:370] = 110
    if con_mesa:
        img[:, :150] = 25
    return img


def _sombra(env_antiguo: bool, img: np.ndarray, monkeypatch) -> float:
    if env_antiguo:
        monkeypatch.delenv("LEGERE_APLANAR_ROBUSTO", raising=False)
    else:
        monkeypatch.setenv("LEGERE_APLANAR_ROBUSTO", "1")
    return diagnostico._sombra(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def test_sombra_no_cuenta_la_mesa_oscura(monkeypatch):
    img = _ticket_sobre_mesa()
    antigua, nueva = _sombra(True, img, monkeypatch), _sombra(False, img, monkeypatch)
    assert antigua > diagnostico.UMBRAL_SOMBRA          # antes: una mesa oscura se leía como sombra
    assert nueva < diagnostico.UMBRAL_SOMBRA            # ahora solo cuenta la luz sobre el papel


def test_sombra_sin_mesa_es_la_de_siempre(monkeypatch):
    img = _ticket_sobre_mesa(con_mesa=False)
    x = np.linspace(0.75, 1.0, img.shape[1], dtype=np.float32)[None, :, None]   # degradado real de iluminación
    img = np.clip(img.astype(np.float32) * x, 0, 255).astype(np.uint8)
    assert _sombra(True, img, monkeypatch) == _sombra(False, img, monkeypatch)


def test_aplanado_no_aclara_la_tinta_junto_al_borde_oscuro(monkeypatch):
    img = _ticket_sobre_mesa()
    monkeypatch.delenv("LEGERE_APLANAR_ROBUSTO", raising=False)
    monkeypatch.setenv("LEGERE_APLANAR_BORDE", "0")               # «antiguo» = el estimador de siempre, sin el piso de borde
    antiguo = recetas.aplanar_fondo(img)
    monkeypatch.setenv("LEGERE_APLANAR_ROBUSTO", "1")
    nuevo = recetas.aplanar_fondo(img)
    tinta = (slice(30, 38), slice(190, 200))             # texto cerca de la mesa
    assert float(nuevo[tinta].mean()) < float(antiguo[tinta].mean()) - 5    # la tinta junto a la mesa se aclara menos
    assert float(nuevo[tinta].mean()) <= 1.3 * 110                     # el flat-field normal (papel 210 -> 255) sube la tinta 110 a ~133


def test_aplanado_sin_mesa_no_cambia(monkeypatch):
    img = _ticket_sobre_mesa(con_mesa=False)
    monkeypatch.delenv("LEGERE_APLANAR_ROBUSTO", raising=False)
    antiguo = recetas.aplanar_fondo(img)
    monkeypatch.setenv("LEGERE_APLANAR_ROBUSTO", "1")
    assert np.array_equal(antiguo, recetas.aplanar_fondo(img))


def test_relectura_de_tickets_sin_preprocesado_por_defecto(monkeypatch):
    monkeypatch.delenv("LEGERE_RECIBO_PRE", raising=False)
    assert recibo_auto.sin_pre() is True
    monkeypatch.setenv("LEGERE_RECIBO_PRE", "1")
    assert recibo_auto.sin_pre() is False


def test_instancia_normal_conserva_el_preprocesado():
    from legereocr import Legere
    with Legere() as lg:
        assert lg._sin_pre is False
