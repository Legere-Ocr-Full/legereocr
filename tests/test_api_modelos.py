"""Resolución de la carpeta de modelos en ``Legere()`` y modelo alterado."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import Legere
from legereocr.api import ModelosFaltantesError
from legereocr.perfiles import candidatas_modelos, resolver_dir_modelos

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
_NECESARIOS = ("ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
               "ch_PP-LCNet_x0_25_textline_ori.onnx", "PP-LCNet_x1_0_doc_ori.onnx",
               "rec_latin_charset.txt")
requiere_modelos = pytest.mark.skipif(
    not all((MODELOS / n).exists() for n in _NECESARIOS), reason="faltan modelos")


def _imagen(ruta: Path) -> Path:
    img = Image.new("RGB", (500, 80), "white")
    try:
        fuente = ImageFont.truetype("arial.ttf", 32)
    except OSError:
        fuente = ImageFont.load_default()
    ImageDraw.Draw(img).text((20, 20), "CONTRATO 202600000926", fill="black", font=fuente)
    img.save(ruta)
    return ruta


def test_resolucion_explicito_gana_a_entorno(monkeypatch, tmp_path):
    monkeypatch.setenv("LEGERE_MODELOS", str(tmp_path / "env"))
    assert resolver_dir_modelos(tmp_path / "x") == tmp_path / "x"
    assert resolver_dir_modelos() == tmp_path / "env"


def test_resolucion_sin_entorno_usa_local_o_paquete(monkeypatch, tmp_path):
    monkeypatch.delenv("LEGERE_MODELOS", raising=False)
    monkeypatch.chdir(tmp_path)           # sin ./modelos: junto al paquete o fallback
    esperado = candidatas_modelos()[-1]
    assert resolver_dir_modelos() == (esperado if esperado.is_dir() else Path("modelos"))
    (tmp_path / "modelos").mkdir()
    assert resolver_dir_modelos() == Path("modelos")


def test_legere_sin_modelos_lista_las_rutas_probadas(monkeypatch, tmp_path):
    vacia = tmp_path / "vacia"
    vacia.mkdir()
    monkeypatch.setenv("LEGERE_MODELOS", str(vacia))
    monkeypatch.chdir(tmp_path)
    ocr = Legere(perfil="minimo", workers=1)
    assert ocr._modelos_dir == vacia
    with pytest.raises(ModelosFaltantesError) as exc:
        ocr.texto(_imagen(tmp_path / "a.png"))
    mensaje = str(exc.value)
    assert "carpetas probadas" in mensaje
    assert str(vacia.resolve()) in mensaje


@requiere_modelos
def test_legere_desde_cwd_ajeno_con_variable_de_entorno(monkeypatch, tmp_path):
    monkeypatch.setenv("LEGERE_MODELOS", str(MODELOS))
    monkeypatch.chdir(tmp_path)
    with Legere(perfil="minimo", workers=1) as ocr:
        texto = ocr.texto(_imagen(tmp_path / "a.png"))
    assert "2026" in texto


@requiere_modelos
def test_modelo_alterado_llega_como_error_claro_no_como_paginas_vacias(monkeypatch, tmp_path):
    carpeta = tmp_path / "m"
    carpeta.mkdir()
    for nombre in _NECESARIOS:
        shutil.copy(MODELOS / nombre, carpeta / nombre)
    rec = carpeta / "latin_PP-OCRv5_rec_mobile.onnx"
    rec.write_bytes(rec.read_bytes() + b"\xc0\x3e\x01")
    monkeypatch.delenv("LEGERE_VERIFICAR_MODELOS", raising=False)
    monkeypatch.setenv("LEGERE_MODELOS", str(carpeta))
    ocr = Legere(perfil="minimo", workers=1, det_modelo="det_mobile")
    imagen = _imagen(tmp_path / "a.png")
    with pytest.raises(ModelosFaltantesError, match="alterado"):
        ocr.analizar(imagen)
    with pytest.raises(ModelosFaltantesError, match="alterado"):
        list(ocr.iterar(imagen))
    ocr.cerrar()
