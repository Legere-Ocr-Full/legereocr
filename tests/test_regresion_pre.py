"""Regresiones de ``pre`` (sintéticas; contrato 202600000926)."""
import cv2
import numpy as np
import pikepdf

from legereocr import mejora
from legereocr.pre import geometria


def _pagina_sesgada(grados: float) -> np.ndarray:
    img = np.full((1123, 794), 255, np.uint8)
    y = 60
    while y < 1060:
        cv2.putText(img, "CONTRATO 202600000926 Lorem ipsum dolor sit amet consectetur", (60, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2, cv2.LINE_AA)
        y += 50
    return geometria.rotar_sin_recorte(img, grados)


def test_mejorar_pdf_no_estira_la_pagina_enderezada(tmp_path):
    ruta = tmp_path / "sesgada.png"
    cv2.imwrite(str(ruta), _pagina_sesgada(3.0))
    salida = tmp_path / "mejorada.pdf"
    paginas = mejora.mejorar(ruta, salida)
    pag = paginas[0]
    assert "deskew" in pag.aplicado
    alto, ancho = pag.imagen.shape[:2]
    assert abs(pag.ancho_pt / pag.alto_pt - ancho / alto) < 1e-3
    with pikepdf.open(salida) as pdf:
        x0, y0, x1, y1 = (float(v) for v in pdf.pages[0].mediabox)
    assert abs((x1 - x0) / (y1 - y0) - ancho / alto) < 1e-3
