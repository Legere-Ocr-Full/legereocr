"""``legere markdown``/``estructura`` piden las regiones de V3 (equilibrado y maximo); minimo y ``LEGERE_MD_REGIONES=0`` no."""

from __future__ import annotations

import pytest

from legereocr.api import Legere
from legereocr.cli import main

from tests.test_cli import TEXTOS_PAGINAS, _pdf_nativo


def _llamadas(monkeypatch, tmp_path, comando, perfil="equilibrado"):
    llamadas = []
    original = Legere.analizar

    def espia(self, *a, **k):
        llamadas.append(k.get("regiones"))
        return original(self, *a, **{**k, "regiones": False})   # sin cargar la red en la prueba

    monkeypatch.setattr(Legere, "analizar", espia)
    pdf = _pdf_nativo(tmp_path / "d.pdf", TEXTOS_PAGINAS[:1])
    assert main([comando, str(pdf), "--perfil", perfil, "--modelos", str(tmp_path / "sin_modelos")]) == 0
    return llamadas


@pytest.mark.parametrize("comando", ["markdown", "estructura"])
def test_markdown_y_estructura_piden_regiones(tmp_path, monkeypatch, capsys, comando):
    monkeypatch.delenv("LEGERE_MD_REGIONES", raising=False)
    assert _llamadas(monkeypatch, tmp_path, comando) == [True]


def test_regiones_apagadas_con_la_variable(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LEGERE_MD_REGIONES", "0")
    assert _llamadas(monkeypatch, tmp_path, "markdown") == []


def test_ocr_no_pide_regiones(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("LEGERE_MD_REGIONES", raising=False)
    assert _llamadas(monkeypatch, tmp_path, "ocr") == []


def test_minimo_no_pide_regiones(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("LEGERE_MD_REGIONES", raising=False)
    assert _llamadas(monkeypatch, tmp_path, "markdown", perfil="minimo") == []


@pytest.mark.parametrize("base,esperado", [("minimo", False), ("equilibrado", True), ("maximo", True)])
def test_auto_que_resuelve_a_minimo_no_pide_regiones(monkeypatch, base, esperado):
    import argparse

    import legereocr.perfiles as perfiles
    from legereocr.cli import _perfil_con_regiones

    monkeypatch.delenv("LEGERE_MD_REGIONES", raising=False)
    monkeypatch.setattr(perfiles, "_elegir_base", lambda hw: base)
    assert _perfil_con_regiones(argparse.Namespace(perfil="auto")) is esperado
