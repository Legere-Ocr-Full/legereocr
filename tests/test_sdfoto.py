"""Carta fotografiada sobre tela oscura: confirmación por contenido de la ruta de tickets y fondo oscuro con color."""
import numpy as np
import pytest

from legereocr import recibo_auto
from legereocr.pre import foto


class _L:
    def __init__(self, texto):
        self.texto = texto


def test_confirma_ticket_con_importes():
    lineas = [_L(t) for t in ("TIENDA LA ESQUINA", "LECHE", "2.500", "PAN", "1,200", "TOTAL 3.700")]
    assert recibo_auto.confirma_ticket(lineas)


def test_confirma_ticket_rechaza_carta_sin_importes():
    lineas = [_L(t) for t in ("December 3, 1986", "Dr. R. M. David", "5221 River Rd.", "Bethesda, MD 20816",
                              "Dear Ray:", "Enclosed are the signed protocols")]
    assert not recibo_auto.confirma_ticket(lineas)


def _cuadro(bgr, lado=200):
    img = np.empty((lado, lado, 3), np.uint8)
    img[:] = bgr
    img[lado // 4:3 * lado // 4, lado // 4:3 * lado // 4] = (200, 200, 200)   # «hoja» en el centro
    return img


def test_marco_de_escaner_acromatico_sigue_siendo_papel(monkeypatch):
    monkeypatch.delenv("LEGERE_FOTO_FONDO_COLOR", raising=False)
    assert foto._borde_es_papel(_cuadro((20, 20, 20)))
    monkeypatch.setenv("LEGERE_FOTO_FONDO_COLOR", "1")
    assert foto._borde_es_papel(_cuadro((20, 20, 20)))          # sin color: marco de escáner aunque se encienda


def test_tela_roja_oscura_es_foto_solo_si_se_enciende(monkeypatch):
    roja = _cuadro((10, 10, 40))                                   # BGR: rojo oscuro saturado, brillo < 45
    monkeypatch.delenv("LEGERE_FOTO_FONDO_COLOR", raising=False)
    assert foto._borde_es_papel(roja)                              # defecto (opt-in): comportamiento anterior
    monkeypatch.setenv("LEGERE_FOTO_FONDO_COLOR", "0")
    assert foto._borde_es_papel(roja)                              # apagado: comportamiento anterior
    monkeypatch.setenv("LEGERE_FOTO_FONDO_COLOR", "1")
    assert not foto._borde_es_papel(roja)


def test_borde_en_gris_se_conserva(monkeypatch):
    monkeypatch.setenv("LEGERE_FOTO_FONDO_COLOR", "1")
    g = cv2_gris(_cuadro((10, 10, 40)))
    assert foto._borde_es_papel(g)


def cv2_gris(img):
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
