"""Entradas raras por la API de ingesta: resultado correcto o error claro en español, sin avisos ni trazas profundas.

Fixtures SINTÉTICOS (PIL / pypdfium2); sin modelos.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw

from legereocr import ingesta
from legereocr.ingesta.pdf import IngestaError


def _imagen() -> Image.Image:
    im = Image.new("RGB", (300, 100), "white")
    ImageDraw.Draw(im).text((10, 10), "Contrato 202600000926", fill="black")
    return im


@pytest.mark.parametrize("ruta", [None, 5, b"x.png"])
def test_ruta_de_tipo_invalido_da_error_en_espanol(ruta):
    with pytest.raises(IngestaError, match="ruta inválida"):
        ingesta.iterar_paginas(ruta)


def test_jpg_renombrado_a_pdf_dice_el_formato_real(tmp_path):
    p = tmp_path / "foto.pdf"
    _imagen().save(p, "JPEG")
    with pytest.raises(IngestaError, match=r"extensión \.pdf.*JPEG"):
        ingesta.iterar_paginas(p)


def test_pdf_sin_paginas_no_muestra_el_success_de_pdfium(tmp_path):
    p = tmp_path / "cero.pdf"
    pdfium.PdfDocument.new().save(p)
    with pytest.raises(IngestaError) as info:
        list(ingesta.iterar_paginas(p))
    assert "Success" not in str(info.value) and "Failed to load" not in str(info.value)
    assert "no se pudo abrir el PDF" in str(info.value)


def test_pdf_corrupto_da_motivo_en_espanol(tmp_path):
    p = tmp_path / "roto.pdf"
    p.write_bytes(b"%PDF-1.4\n" + bytes(range(256)) * 4)
    with pytest.raises(IngestaError) as info:
        list(ingesta.iterar_paginas(p))
    assert "Failed to load" not in str(info.value)


def test_webp_se_acepta_por_extension(tmp_path):
    p = tmp_path / "a.webp"
    _imagen().save(p)
    paginas = list(ingesta.iterar_paginas(p))
    assert len(paginas) == 1 and paginas[0].imagen.shape[2] == 3


def test_heic_sin_decodificador_da_error_claro(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_HEIC", "0")
    p = tmp_path / "a.heic"
    p.write_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + bytes(300))
    with pytest.raises(IngestaError):
        list(ingesta.iterar_paginas(p))[0].imagen


def test_imagen_entre_los_topes_de_pillow_y_legere_no_emite_aviso(tmp_path):
    """Proceso aparte: pytest reconfigura los filtros de avisos y taparía el que importa."""
    p = tmp_path / "a.png"
    Image.new("L", (200, 100), 255).save(p)
    codigo = "; ".join(["from PIL import Image; Image.MAX_IMAGE_PIXELS = 10_000",
                        "from legereocr import ingesta",
                        f"list(ingesta.iterar_paginas({str(p)!r}))[0].imagen"])
    r = subprocess.run([sys.executable, "-W", "default", "-c", codigo], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "DecompressionBomb" not in r.stderr


def test_paginas_que_no_es_slice_da_error_claro(tmp_path):
    p = tmp_path / "a.png"
    _imagen().save(p)
    with pytest.raises(IngestaError, match="slice"):
        ingesta.iterar_paginas(p, paginas=3)


def test_salida_que_es_carpeta_da_error_claro(tmp_path):
    from legereocr.salidas._destino import verificar_destino
    with pytest.raises(ValueError, match="es una carpeta"):
        verificar_destino(tmp_path)
    verificar_destino(tmp_path / "nuevo.pdf")        # un archivo aún inexistente es válido


def test_proyeccion_croma_ignora_cajas_no_finitas_sin_avisos():
    import cv2
    import math
    import warnings
    from legereocr.pre import recetas
    img = np.full((200, 300, 3), (60, 170, 60), np.uint8)
    cv2.putText(img, "Contrato 202600000926", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (195, 92, 108), 2)
    nan = np.full((4, 2), math.nan, np.float32)
    inf = np.array([[0, 0], [math.inf, 0], [math.inf, 9], [0, 9]], np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert recetas.proyeccion_croma(img, [nan, inf]) is None


@pytest.mark.parametrize("forma", [(2, 3), (7, 7), (1, 1)])
def test_anillo_plano_de_imagen_menor_que_un_bloque_no_avisa(forma):
    import warnings
    from legereocr.pre import foto
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert foto._anillo_plano(np.zeros((*forma, 3), np.uint8)) == 0.0


def test_rasgos_de_recibo_con_cajas_no_finitas_no_avisan():
    import math
    import warnings
    from legereocr import recibo_auto
    caja = np.array([[0, 0], [math.inf, 0], [math.inf, 10], [0, 10]], np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = recibo_auto.rasgos_geometria([caja] * 8, 1000, 700)
    assert not recibo_auto.es_ticket_geometria(r)
