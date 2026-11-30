"""Entradas: imágenes raras por la ingesta y el PDF base (sintéticas, sin modelos)."""
import contextlib

import numpy as np
import pytest
from PIL import Image

from legereocr.ingesta import iterar_paginas
from legereocr.ingesta.imagenes import contar_frames
from legereocr.salidas.pdf_buscable import _pdf_desde_imagen


def _tiff_multimodo(ruta):
    base = Image.fromarray(np.full((40, 60), 255, np.uint8))
    marcos = [base, base.convert("RGB"), base.convert("CMYK"), base.convert("RGB"), base.convert("RGB")]
    marcos[0].save(ruta, save_all=True, append_images=marcos[1:])
    return ruta.read_bytes()


def _truncado(tmp_path):
    datos = _tiff_multimodo(tmp_path / "ok.tif")
    for corte in range(int(len(datos) * 0.5), len(datos), 7):
        ruta = tmp_path / "trunc.tif"
        ruta.write_bytes(datos[:corte])
        with Image.open(ruta) as im:
            try:
                im.n_frames
            except Exception:
                return ruta
    pytest.skip("no se logró un TIFF con la cadena de IFDs rota")


def test_tiff_truncado_no_pierde_en_silencio_las_paginas_legibles(tmp_path):
    ruta = _truncado(tmp_path)
    assert contar_frames(ruta) > 1          # antes devolvía 1 y perdía las páginas 2..N sin avisar


def test_tiff_truncado_marca_error_solo_en_el_frame_danado(tmp_path):
    ruta = _truncado(tmp_path)
    crudas = list(iterar_paginas(ruta))
    assert [c.indice for c in crudas] == list(range(len(crudas)))
    assert len(crudas) > 1
    assert crudas[0]._error_render is None
    assert crudas[-1]._error_render is not None


@pytest.mark.parametrize("modo", ["1", "L", "RGB"])
def test_pdf_base_desde_imagen_de_cualquier_modo(tmp_path, modo):
    ruta = tmp_path / "x.png"
    Image.new("L", (80, 40), 255).convert(modo).save(ruta)
    with contextlib.ExitStack() as pila:
        pdf = _pdf_desde_imagen(ruta, {}, pila)      # en modo "1" fallaba: quality solo vale para JPEG
        assert len(pdf.pages) == 1


def test_pdf_base_de_tiff_truncado_conserva_el_numero_de_paginas(tmp_path):
    ruta = _truncado(tmp_path)
    n = contar_frames(ruta)
    diag = {n - 1: {"error": "IngestaError: frame ilegible"}}
    with contextlib.ExitStack() as pila:
        assert len(_pdf_desde_imagen(ruta, diag, pila).pages) == n


def test_pdf_base_no_borra_un_frame_legible_con_error_de_ocr(tmp_path):
    """Un error en el diagnóstico que no es de decodificación (OCR, tiempo agotado) no cambia la imagen por blanco."""
    ruta = tmp_path / "multi.tif"
    _tiff_multimodo(ruta)
    diag = {1: {"error": "TiempoAgotadoError: presupuesto agotado"}}
    with contextlib.ExitStack() as pila:
        pdf = _pdf_desde_imagen(ruta, diag, pila)
        assert len(pdf.pages) == 5
        assert len(list(pdf.pages[1].images)) == 1
