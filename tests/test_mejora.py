"""Mejora de imagen sin OCR: API (``Legere.mejorar``) y subcomando ``legere mejorar``."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pikepdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import Legere
from legereocr.cli import main
from legereocr.motores import sesiones


def _texto_limpio() -> Image.Image:
    img = Image.new("RGB", (900, 400), "white")
    dib = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        fuente = ImageFont.load_default()
    for i in range(8):
        dib.text((40, 30 + i * 44), f"Contrato 202600000926 linea {i} de prueba", fill="black", font=fuente)
    return img


def _guardar(img: Image.Image, ruta: Path) -> Path:
    img.save(ruta)
    return ruta


def _degradada() -> Image.Image:
    arr = np.asarray(_texto_limpio()).astype(np.float32)
    arr = 150 + arr * 0.2                       # bajo contraste + oscura
    img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    return img.rotate(4, expand=True, fillcolor=(150, 150, 150))   # sesgo


@pytest.fixture(autouse=True)
def sin_modelos(monkeypatch, tmp_path):
    monkeypatch.setenv("LEGERE_MODELOS", str(tmp_path / "no_hay"))

    def prohibido(*a, **k):
        raise AssertionError("mejorar no debe cargar sesiones ONNX")

    monkeypatch.setattr(sesiones, "crear_sesion", prohibido)


def test_pagina_limpia_sale_intacta(tmp_path):
    ruta = _guardar(_texto_limpio(), tmp_path / "limpia.png")
    original = cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)
    paginas = Legere.mejorar(ruta, tmp_path / "out.png")
    assert len(paginas) == 1 and paginas[0].intacta
    escrita = cv2.imdecode(np.fromfile(str(tmp_path / "out.png"), np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(escrita, original)


def test_pagina_degradada_se_corrige(tmp_path):
    ruta = _guardar(_degradada(), tmp_path / "mala.png")
    paginas = Legere.mejorar(ruta)
    assert not paginas[0].intacta
    assert paginas[0].aplicado
    original = cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)
    assert not np.array_equal(paginas[0].imagen, original)


def test_cli_mejorar_imagen_y_no_pisa_origen(tmp_path):
    ruta = _guardar(_degradada(), tmp_path / "mala.png")
    salida = tmp_path / "buena.png"
    assert main(["mejorar", str(ruta), "-o", str(salida)]) == 0
    assert salida.is_file()
    assert main(["mejorar", str(ruta), "-o", str(ruta)]) == 2


def test_cli_mejorar_sin_o_usa_nombre_derivado(tmp_path):
    ruta = _guardar(_texto_limpio(), tmp_path / "doc.png")
    assert main(["mejorar", str(ruta)]) == 0
    assert (tmp_path / "doc_mejorada.png").is_file()


def test_cli_mejorar_pdf_de_imagenes(tmp_path):
    _guardar(_texto_limpio(), tmp_path / "a.png")
    entrada = tmp_path / "entrada.pdf"
    paginas = [_texto_limpio(), _degradada().convert("RGB")]
    paginas[0].save(entrada, save_all=True, append_images=paginas[1:], resolution=150)
    salida = tmp_path / "salida.pdf"
    assert main(["mejorar", str(entrada), "-o", str(salida)]) == 0
    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 2
    assert main(["mejorar", str(entrada), "-o", str(tmp_path / "p2.pdf"), "--paginas", "2"]) == 0
    with pikepdf.open(tmp_path / "p2.pdf") as pdf:
        assert len(pdf.pages) == 1


def test_cli_mejorar_multipagina_a_imagenes_numeradas(tmp_path):
    entrada = tmp_path / "multi.tif"
    paginas = [_texto_limpio(), _texto_limpio()]
    paginas[0].save(entrada, save_all=True, append_images=paginas[1:])
    assert main(["mejorar", str(entrada), "-o", str(tmp_path / "s.png")]) == 0
    assert (tmp_path / "s-001.png").is_file() and (tmp_path / "s-002.png").is_file()


def test_cli_mejorar_archivo_inexistente_exit_1(tmp_path):
    assert main(["mejorar", str(tmp_path / "nada.png")]) == 1
