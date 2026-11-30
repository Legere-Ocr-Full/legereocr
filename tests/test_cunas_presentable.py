"""El PDF presentable no muestra las cuñas blancas del enderezado (la hoja gris se lee como una hoja derecha)."""

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest

from legereocr.pre.geometria import mascara_hoja, rellenar_cunas, rotar_sin_recorte
from legereocr.salidas.pdf_buscable import pdf_buscable
from tests.test_pdf_buscable import hacer_documento, hacer_pagina
from tests.test_pdf_presentable import como_bgr


def _hoja(papel: int, ancho: int = 600, alto: int = 800) -> np.ndarray:
    rng = np.random.default_rng(1)
    gris = np.full((alto, ancho), papel, np.int16) + rng.normal(0, 2, (alto, ancho)).astype(np.int16)
    gris[100:110, 80:500] = 30       # una línea de tinta
    return np.clip(gris, 0, 255).astype(np.uint8)


def _zonas(forma, grados):
    hoja = mascara_hoja(forma, grados)
    cuna = cv2.erode((hoja == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    dentro = cv2.erode((hoja == 255).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return cuna, dentro


@pytest.mark.parametrize("papel", [200, 230])
@pytest.mark.parametrize("grados", [1.0, -3.0, 6.0])
def test_rellenar_cunas_pinta_papel_y_no_toca_la_hoja(papel, grados):
    girada = rotar_sin_recorte(_hoja(papel), grados)
    salida = rellenar_cunas(girada, grados)
    cuna, dentro = _zonas(girada.shape, grados)
    assert cuna.sum() > 1000
    assert (np.abs(girada[cuna].astype(int) - papel) > 12).all()          # antes: blanco
    assert (np.abs(salida[cuna].astype(int) - papel) > 12).sum() == 0     # después: papel
    assert np.array_equal(girada[dentro], salida[dentro])                 # la tinta no se toca


def test_rellenar_cunas_color_y_sin_giro():
    bgr = como_bgr(rotar_sin_recorte(_hoja(220), 3.0))
    assert rellenar_cunas(bgr, 3.0).shape == bgr.shape
    sin_giro = _hoja(220)
    assert rellenar_cunas(sin_giro, 0.0) is sin_giro


def test_presentable_pdf_sin_cunas_blancas(tmp_path):
    grados = 3.0
    girada = rotar_sin_recorte(_hoja(225), grados)
    alto, ancho = girada.shape
    pagina = hacer_pagina([], ancho, alto, dpi=150, ancho_pt=ancho * 0.48, alto_pt=alto * 0.48)
    pagina.transformacion.deskew_grados = grados
    origen = tmp_path / "o.png"
    cv2.imwrite(str(origen), girada)
    salida = tmp_path / "s.pdf"
    pdf_buscable(hacer_documento([pagina]), origen, salida, modo="presentable", imagenes={0: como_bgr(girada)})
    render = np.array(pdfium.PdfDocument(str(salida))[0].render(scale=150 / 72).to_pil().convert("L"))
    cuna, _ = _zonas(girada.shape, grados)
    cuna = cv2.resize(cuna.astype(np.uint8), (render.shape[1], render.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    assert (np.abs(render[cuna].astype(int) - 225) > 12).mean() < 0.01
