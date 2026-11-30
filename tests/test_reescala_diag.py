"""Re-diagnóstico tras reescalar (``LEGERE_REESCALA_DIAG``): solo cuando se amplió; sin tocar las páginas normales."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import pre
from legereocr.pre import reescalado

_PALABRAS = ["Contrato", "numero", "valor", "total", "pagina", "informe", "entidad", "fecha"]


def _pagina(fuente_px: int, ancho: int = 600, alto: int = 800) -> np.ndarray:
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


def test_modo_por_variable(monkeypatch):
    monkeypatch.delenv(reescalado.VAR_REDIAG, raising=False)
    assert reescalado.modo_rediagnostico() == reescalado._MODO_DEFECTO
    for v in ("1", "2", "3", "4"):
        monkeypatch.setenv(reescalado.VAR_REDIAG, v)
        assert reescalado.modo_rediagnostico() == v
    monkeypatch.setenv(reescalado.VAR_REDIAG, "basura")
    assert reescalado.modo_rediagnostico() == "0"


def test_rediagnosticar_solo_cambia_lo_que_dice_el_modo(monkeypatch):
    img = _pagina(9)
    diag = pre.diagnosticar(img)
    ampliada, _ = reescalado.reescalar(img, {})
    monkeypatch.setenv(reescalado.VAR_REDIAG, "3")
    nuevo = reescalado.rediagnosticar(ampliada, diag)
    assert nuevo is not diag
    assert nuevo["nitidez"] != diag["nitidez"]
    assert nuevo["ruido"] == diag["ruido"] and nuevo["skew_estimado_grados"] == diag["skew_estimado_grados"]


@pytest.mark.parametrize("modo", ["0", "1", "2", "3", "4"])
def test_pagina_normal_sale_identica_con_cualquier_modo(monkeypatch, modo):
    img = _pagina(36, 1600, 1200)
    diag = pre.diagnosticar(img)
    monkeypatch.setenv(reescalado.VAR_REDIAG, "0")
    ref, t_ref = pre.corregir(img, dict(diag))
    monkeypatch.setenv(reescalado.VAR_REDIAG, modo)
    salida, t = pre.corregir(img, dict(diag))
    assert t.escala == 1.0 == t_ref.escala and np.array_equal(salida, ref)


def test_texto_diminuto_re_diagnostica_y_deja_el_diag_original(monkeypatch):
    img = _pagina(9)
    diag = pre.diagnosticar(img)
    antes = dict(diag)
    monkeypatch.setenv(reescalado.VAR_REDIAG, "0")
    ref, _ = pre.corregir(img, dict(diag))
    monkeypatch.setenv(reescalado.VAR_REDIAG, "1")
    salida, t = pre.corregir(img, diag)
    assert t.escala > 1.0 and salida.shape[1] == ref.shape[1]
    assert {k: v for k, v in diag.items() if k not in ("alto_texto_px", "reescalado")} == antes


def test_modo_5_ruidosa_sale_del_fondo_de_la_original(monkeypatch):
    monkeypatch.setenv(reescalado.VAR_REDIAG, "5")
    limpia = _pagina(9)
    diag = pre.diagnosticar(limpia)
    ampliada, _ = reescalado.reescalar(limpia, {})
    assert reescalado.rediagnosticar(ampliada, diag, limpia)["ruidosa"] is False
    rng = np.random.RandomState(3)
    sucia = np.clip(limpia.astype(np.float32) + rng.normal(0, 6, limpia.shape), 0, 255).astype(np.uint8)
    ampliada2, _ = reescalado.reescalar(sucia, {})
    r = reescalado.rediagnosticar(ampliada2, pre.diagnosticar(sucia), sucia)
    assert r["ruido_fondo"] >= reescalado.UMBRAL_RUIDO_FONDO and r["ruidosa"] is True
