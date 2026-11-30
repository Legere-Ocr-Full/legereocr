"""Niveles por zona solo con tinta de bajo contraste (verificación independiente, 19-oct-2026). Sintético, sin modelos."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import pre, sellos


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


def _lavar(img, papel, tinta):
    return (tinta + (papel - tinta) * img.astype(np.float32) / 255.0).round().astype(np.uint8)


def _corregir(img, modo, monkeypatch, nivel=1):
    monkeypatch.setenv("LEGERE_NIVELES_ZONA", modo)
    monkeypatch.setenv("LEGERE_REESCALAR", "0")
    return pre.corregir(img, pre.diagnosticar(img), nivel=nivel)[0]


def test_lavada_legible_no_pasa_por_niveles_por_zona(monkeypatch):
    # tinta a ~40 niveles del papel (ya legible): los niveles estiraban de más y empeoraban el CER
    img = _lavar(_pagina(), 255.0, 212.0)
    diag = pre.diagnosticar(img)
    assert diag["lavada"] and 30 <= diag["contraste_tinta"] < 100
    con = _corregir(img, "2", monkeypatch)
    anterior = _corregir(img, "0", monkeypatch)       # receta sin niveles (CLAHE + gamma)
    assert np.array_equal(con, anterior)


def test_tinta_tenue_sigue_con_niveles_por_zona(monkeypatch):
    img = _lavar(_pagina(), 243.0, 232.0)
    diag = pre.diagnosticar(img)
    assert diag["tinta_tenue"] and diag["contraste_tinta"] < 15
    con = _corregir(img, "2", monkeypatch)
    sin = _corregir(img, "0", monkeypatch)
    assert not np.array_equal(con, sin)
    assert float(np.percentile(con, 1)) < 60            # la tinta tenue sube a negro


def test_umbral_de_niveles_se_puede_mover_por_entorno(monkeypatch):
    img = _lavar(_pagina(), 255.0, 212.0)
    monkeypatch.setenv("LEGERE_NIVELES_CT_MAX", "100")
    forzado = _corregir(img, "2", monkeypatch)
    monkeypatch.delenv("LEGERE_NIVELES_CT_MAX")
    assert not np.array_equal(forzado, _corregir(img, "2", monkeypatch))


def test_con_degradado_y_contraste_alto_no_entra_niveles_tras_aplanado(monkeypatch):
    # el degradado infla el contraste global (>= umbral) aunque la tinta local sea floja: sin niveles por zona
    # tampoco debe actuar niveles_tras_aplanado (solo para páginas sin bandera por zona)
    base = _lavar(_pagina(), 255.0, 205.0).astype(np.float32)
    t = np.linspace(1.0, 0.72, base.shape[1], dtype=np.float32)[None, :, None]
    img = (base * t).round().astype(np.uint8)
    diag = pre.diagnosticar(img)
    assert diag["iluminacion_desigual"] and any(diag[b] for b in ("oscura", "lavada", "bajo_contraste"))
    assert diag["contraste_tinta"] >= 20
    con = _corregir(img, "2", monkeypatch)
    sin = _corregir(img, "0", monkeypatch)
    assert np.array_equal(con, sin)
