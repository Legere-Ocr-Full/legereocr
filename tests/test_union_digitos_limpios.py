"""Veto `digitos`: el ruido del OCR en los digitos de la cabecera repetida no debe cortar una continuacion."""
from types import SimpleNamespace as NS

import pytest

from legereocr.post import union_paginas as U

COLS = ["Item", "Descripcion", "Cantidad"]


def _t(h):
    return NS(filas=[COLS + [h]])


def _veto(a, b):
    return U._cabecera_otro_numero(_t(a), _t(b))


def test_cambio_limpio_de_anio_sigue_vetando():
    assert _veto("Valor ofertado vigencia 2025", "Valor ofertado vigencia 2026")
    assert _veto("Valor del lote 3", "Valor del lote 4")


@pytest.mark.parametrize("a,b", [
    ("Valor ofertado vigencia 2025", "Valor ofertado vigencia 2O25"),    # O por 0: parte el ano
    ("Valor ofertado vigencia 2025", "Valor ofertado vigencia 202"),     # digito perdido
    ("Valor ofertado vigencia 2025", "Valor ofertado vigencia 20255"),   # digito sobrante
    ("Valor ofertado vigencia 2O25", "Valor ofertado vigencia 2O25"),
    ("Valor del lote 12", "Valor del lote l2"),                          # 1 leido como l
    ("Valor del lote 12", "Valor del lote 1"),
])
def test_ruido_de_ocr_no_corta_la_continuacion(a, b, monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_VETOS", "digitos,digitos_limpios")
    assert not _veto(a, b)


def test_por_defecto_el_veto_no_cambia(monkeypatch):
    monkeypatch.delenv("LEGERE_UNION_VETOS", raising=False)
    assert _veto("Valor ofertado vigencia 2025", "Valor ofertado vigencia 2O25")
