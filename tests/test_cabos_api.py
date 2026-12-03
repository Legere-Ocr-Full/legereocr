"""Casos límite de la API: HEIC sin el extra instalado, hotwords como texto, salida en carpeta y analizar(carpeta). Sin modelos."""

from __future__ import annotations

import builtins

import numpy as np
import pytest

from legereocr import Legere
from legereocr.ingesta import imagenes
from legereocr.ingesta.imagenes import IngestaError

_HEIC = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00heicmif1" + b"\x00" * 64


def _heic(tmp_path):
    p = tmp_path / "foto.heic"
    p.write_bytes(_HEIC)
    return p


def test_heic_sin_pillow_heif_dice_como_instalar(tmp_path, monkeypatch):
    monkeypatch.delenv("LEGERE_HEIC", raising=False)
    real = builtins.__import__

    def sin_heif(nombre, *a, **k):
        if nombre == "pillow_heif":
            raise ImportError(nombre)
        return real(nombre, *a, **k)

    monkeypatch.setattr(builtins, "__import__", sin_heif)
    with pytest.raises(IngestaError, match=r"pillow-heif.*legereocr\[heic\]"):
        imagenes._leer_imagen(_heic(tmp_path))


def test_heic_desactivado_lo_dice(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_HEIC", "0")
    with pytest.raises(IngestaError, match="LEGERE_HEIC=0"):
        imagenes._leer_imagen(_heic(tmp_path))


def test_hotwords_str_es_una_palabra(monkeypatch):
    with Legere(hotwords="alfa") as leg:
        assert leg._hotwords == ["alfa"]
        assert leg._combinar_hotwords("beta") == ["alfa", "beta"]


def test_salida_carpeta_falla_antes_del_ocr(tmp_path):
    with Legere() as leg:
        for fn in (leg.pdf_buscable, leg.pdf_transcrito, leg.word, leg.excel, leg.svg):
            with pytest.raises(ValueError, match="es una carpeta"):
                fn(tmp_path / "no_existe.pdf", tmp_path)


def test_analizar_carpeta_dice_que_es_carpeta(tmp_path):
    with Legere() as leg:
        with pytest.raises(IngestaError, match="es una carpeta"):
            leg.analizar(tmp_path)
