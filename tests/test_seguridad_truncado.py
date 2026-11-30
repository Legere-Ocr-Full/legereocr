"""JPEG truncado: se lee la parte presente y se marca, sin relajar los topes de la ingesta.

Brecha de la batería contra Paddle (oct-2026): un JPEG cortado a la mitad (descarga
interrumpida) Paddle lo leía a medias y Legere lo rechazaba entero. Imágenes sintéticas.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from legereocr import Legere, ingesta, limites
from legereocr.ingesta import imagenes
from legereocr.ingesta.pdf import IngestaError
from legereocr.tipos import Pagina, Transformacion


def _jpeg(progresivo: bool = False) -> bytes:
    img = np.full((800, 600, 3), 255, np.uint8)
    for i in range(18):
        cv2.putText(img, f"linea {i} contrato 202600000926", (20, 40 + i * 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    params = [cv2.IMWRITE_JPEG_QUALITY, 90]
    if progresivo:
        params += [cv2.IMWRITE_JPEG_PROGRESSIVE, 1]
    ok, buf = cv2.imencode(".jpg", img, params)
    assert ok
    return buf.tobytes()


def _escribir(tmp_path, nombre: str, datos: bytes):
    ruta = tmp_path / nombre
    ruta.write_bytes(datos)
    return ruta


@pytest.mark.parametrize("progresivo", [False, True])
def test_jpeg_cortado_a_la_mitad_se_lee_y_se_marca(tmp_path, progresivo):
    datos = _jpeg(progresivo)
    ruta = _escribir(tmp_path, "mitad.jpg", datos[: len(datos) // 2])
    cruda = next(iter(ingesta.iterar_paginas(ruta)))
    assert cruda.imagen_truncada is True
    img = cruda.imagen
    assert img.shape == (800, 600, 3)                       # lo que declara la cabecera
    assert float(img[:150].mean()) < 250                    # la parte presente trae tinta
    # el contrato de 2 valores de leer_imagen_y_dpi no cambia
    img2, _dpi = imagenes.leer_imagen_y_dpi(ruta)
    assert img2.shape == img.shape


def test_jpeg_cortado_recarga_igual_tras_liberar(tmp_path):
    datos = _jpeg()
    cruda = next(iter(ingesta.iterar_paginas(_escribir(tmp_path, "m.jpg", datos[: len(datos) // 2]))))
    antes = cruda.imagen.copy()
    cruda.liberar_imagen()
    assert np.array_equal(cruda.imagen, antes)


def test_jpeg_integro_no_se_marca(tmp_path):
    cruda = next(iter(ingesta.iterar_paginas(_escribir(tmp_path, "entero.jpg", _jpeg()))))
    assert cruda.imagen_truncada is False


def test_jpeg_sin_cabecera_completa_sigue_rechazado(tmp_path):
    """Cortado dentro de la cabecera: no hay dimensiones que medir, no se decodifica nada."""
    ruta = _escribir(tmp_path, "cabecera.jpg", _jpeg()[:120])
    with pytest.raises(IngestaError):
        list(ingesta.iterar_paginas(ruta))


def test_jpeg_truncado_respeta_el_tope_de_pixeles(tmp_path, monkeypatch):
    datos = _jpeg()
    ruta = _escribir(tmp_path, "grande.jpg", datos[: len(datos) // 2])
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, str(600 * 800 - 1))
    with pytest.raises(limites.SeguridadError):
        list(ingesta.iterar_paginas(ruta))


def test_png_truncado_sigue_rechazado(tmp_path):
    """Fuera de alcance: PNG no tiene relleno de libpng equivalente (Paddle también falla)."""
    ok, buf = cv2.imencode(".png", np.full((300, 300, 3), 200, np.uint8))
    datos = buf.tobytes()
    ruta = _escribir(tmp_path, "mitad.png", datos[: len(datos) // 2])
    with pytest.raises(IngestaError):
        list(ingesta.iterar_paginas(ruta))


def test_diagnostico_de_pagina_lleva_imagen_truncada(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_BLANCO", "0")       # la imagen de prueba es lisa: aquí debe pasar por el OCR (falso)
    datos = _jpeg()
    cortado = _escribir(tmp_path, "mitad.jpg", datos[: len(datos) // 2])
    entero = _escribir(tmp_path, "entero.jpg", datos)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos", workers=1)

    def pagina_ocr(cruda, base, hotwords=None):
        alto, ancho = cruda.imagen.shape[:2]
        return Pagina(indice=cruda.indice, ancho=ancho, alto=alto, lineas=[],
                      transformacion=Transformacion(), diagnostico=dict(base)), None

    monkeypatch.setattr(ocr, "_pagina_ocr", pagina_ocr)
    try:
        assert ocr.analizar(cortado, relaciones=False).paginas[0].diagnostico["imagen_truncada"] is True
        assert "imagen_truncada" not in ocr.analizar(entero, relaciones=False).paginas[0].diagnostico
    finally:
        ocr.cerrar()
