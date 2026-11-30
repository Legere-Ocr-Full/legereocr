"""Reescalado por altura de letra: texto diminuto se amplía, resolución normal sale intacta."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import pre
from legereocr.pre import reescalado
from legereocr.tipos import Linea, Pagina, Transformacion

_pdf = importlib.import_module("legereocr.salidas.pdf_buscable")   # el paquete exporta la FUNCIÓN
_PALABRAS = ["Contrato", "numero", "valor", "total", "pagina", "informe", "entidad", "fecha"]


def _pagina(fuente_px: int, ancho: int = 600, alto: int = 800) -> np.ndarray:
    """Texto sintético (PIL) de ``fuente_px`` px sobre papel blanco, BGR."""
    try:
        fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", fuente_px)
    except OSError:
        fuente = ImageFont.load_default(size=fuente_px)
    img = Image.new("RGB", (ancho, alto), (250, 250, 250))
    d = ImageDraw.Draw(img)
    paso = int(fuente_px * 1.8)
    for k, y in enumerate(range(20, alto - paso, paso)):
        d.text((20, y), " ".join(_PALABRAS[(k + j) % 8] for j in range(5)), fill=(20, 20, 20), font=fuente)
    return np.array(img)[:, :, ::-1].copy()


def test_alto_texto_crece_con_la_fuente():
    chico, grande = reescalado.alto_texto(_pagina(9)), reescalado.alto_texto(_pagina(36, 1600, 1200))
    assert chico is not None and grande is not None
    assert chico < reescalado.UMBRAL_ALTO_PX < grande


def test_resolucion_normal_sale_intacta():
    img = _pagina(36, 1600, 1200)
    salida, escala = reescalado.reescalar(img)
    assert escala == 1.0 and salida is img


def test_texto_diminuto_se_amplia_y_queda_registrado():
    img = _pagina(9)
    diag: dict = {}
    salida, escala = reescalado.reescalar(img, diag)
    assert escala >= reescalado.ESCALA_MIN
    assert salida.shape[1] == round(img.shape[1] * escala)
    assert diag["reescalado"] == pytest.approx(escala, abs=1e-3)
    assert reescalado.alto_texto(salida) > reescalado.alto_texto(img)


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("LEGERE_REESCALAR", "0")
    img = _pagina(9)
    salida, escala = reescalado.reescalar(img)
    assert escala == 1.0 and salida is img


def test_sin_texto_no_se_toca():
    img = np.full((400, 400, 3), 255, np.uint8)
    salida, escala = reescalado.reescalar(img)
    assert escala == 1.0 and salida is img


def test_tope_de_pixeles(monkeypatch):
    img = _pagina(9)
    monkeypatch.setenv("LEGERE_MAX_PIXELS", str(img.shape[0] * img.shape[1] + 10))
    _, escala = reescalado.reescalar(img)
    assert escala == 1.0          # no cabe ni la ampliación mínima


def test_tope_de_lado(monkeypatch):
    img = _pagina(9)
    monkeypatch.setenv("LEGERE_MAX_LADO_IMG", "1000")
    salida, escala = reescalado.reescalar(img)
    assert max(salida.shape[:2]) <= 1000
    assert escala == 1.0 or escala < 1000 / 800 + 1e-6


def test_corregir_pone_la_escala_en_la_transformacion():
    img = _pagina(9)
    diag = pre.diagnosticar(img)
    salida, t = pre.corregir(img, diag)
    assert t.escala > 1.0 and t.invertible
    assert salida.shape[1] == round(img.shape[1] * t.escala)
    assert diag["reescalado"] == pytest.approx(t.escala, abs=1e-3)


def test_corregir_normal_no_cambia_dimensiones():
    img = _pagina(36, 1600, 1200)
    salida, t = pre.corregir(img, pre.diagnosticar(img))
    assert t.escala == 1.0 and salida.shape == img.shape


def test_corregir_con_kill_switch(monkeypatch):
    monkeypatch.setenv("LEGERE_REESCALAR", "0")
    img = _pagina(9)
    salida, t = pre.corregir(img, pre.diagnosticar(img))
    assert t.escala == 1.0 and salida.shape == img.shape


def test_coordenadas_se_mapean_al_mismo_punto_del_pdf():
    """Una caja en la imagen ampliada (×2) cae en el mismo lugar del PDF que su original."""
    def pagina(escala: float, caja):
        ancho, alto = round(600 * escala), round(800 * escala)
        return Pagina(indice=0, ancho=ancho, alto=alto,
                      lineas=[Linea(texto="x", caja=caja, confianza=0.9, palabras=[])],
                      transformacion=Transformacion(escala=escala),
                      diagnostico={"dpi_efectivo": 72, "ancho_pt": 600.0, "alto_pt": 800.0})

    orig = pagina(1.0, (50.0, 100.0, 250.0, 130.0))
    amp = pagina(2.0, (100.0, 200.0, 500.0, 260.0))
    a = _pdf._mapear_caja_geo(orig.lineas[0].caja, _pdf._geometria(orig))
    b = _pdf._mapear_caja_geo(amp.lineas[0].caja, _pdf._geometria(amp))
    assert a == pytest.approx(b, abs=1e-6)


def test_tope_de_factor_por_defecto_y_por_variable(monkeypatch):
    from legereocr.pre import reescalado as r
    monkeypatch.delenv("LEGERE_REESCALA_MAX", raising=False)
    assert r.ESCALA_MAX == 4.0                                  # el defecto NO se baja (verificacion oct-2026)
    assert r.factor_reescalado(4.0, 600, 500) == 4.0           # 26/4 = 6.5 -> tope ×4
    assert r.factor_reescalado(16.0, 600, 500) == 26.0 / 16.0  # por debajo del tope no cambia
    monkeypatch.setenv("LEGERE_REESCALA_MAX", "2")
    assert r.factor_reescalado(4.0, 600, 500) == 2.0           # opt-in: tope ×2
    monkeypatch.setenv("LEGERE_REESCALA_MAX", "basura")
    assert r.factor_reescalado(4.0, 600, 500) == 4.0           # valor inválido: se ignora
