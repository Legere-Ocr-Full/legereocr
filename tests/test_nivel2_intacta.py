"""Imagen limpia INTACTA y el único cambio sin bandera de la receta agresiva (nivel 2). Sintético, sin modelos."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from legereocr import pre


def _pagina(fondo=240, tinta=30, ancho=1400, alto=1000, tam=38):
    img = Image.new("L", (ancho, alto), fondo)
    d = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arialbd.ttf", tam)
    except OSError:
        fuente = ImageFont.load_default(tam)
    for i, y in enumerate(range(60, alto - 80, 52)):
        d.text((70, y), f"Linea de prueba numero {i} con texto sintetico de relleno", fill=tinta, font=fuente)
    a = np.asarray(img)
    return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)


def _corregir(img, modo, monkeypatch, nivel=1):
    monkeypatch.setenv("LEGERE_NIVELES_ZONA", modo)
    monkeypatch.setenv("LEGERE_REESCALAR", "0")
    return pre.corregir(img, pre.diagnosticar(img), nivel=nivel)[0]


def test_imagen_limpia_sale_intacta_en_nivel_1_y_2(monkeypatch):
    img = _pagina()
    diag = pre.diagnosticar(img)
    assert not any(diag[b] for b in ("oscura", "lavada", "bajo_contraste", "tinta_tenue", "iluminacion_desigual",
                                      "borrosa", "ruidosa"))
    for nivel in (1, 2):
        assert np.array_equal(_corregir(img, "2", monkeypatch, nivel), img)


def test_nivel2_solo_toca_sin_bandera_por_sombra_moderada(monkeypatch):
    # el único cambio de nivel 2 sin bandera es aplanar una sombra moderada (UMBRAL_SOMBRA_MODERADA < sombra <= 30)
    base = _pagina()
    rampa = np.linspace(0.92, 1.0, base.shape[1], dtype=np.float32)[None, :, None]
    img = (base.astype(np.float32) * rampa).astype(np.uint8)
    diag = pre.diagnosticar(img)
    assert not diag["iluminacion_desigual"]
    assert pre.diagnostico.UMBRAL_SOMBRA_MODERADA < diag["sombra"] <= pre.diagnostico.UMBRAL_SOMBRA
    assert np.array_equal(_corregir(img, "2", monkeypatch, 1), img)
    assert not np.array_equal(_corregir(img, "2", monkeypatch, 2), img)
