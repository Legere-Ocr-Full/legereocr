"""Fotos de celular: detección, perspectiva, sombras, kill-switches y escaneo intacto."""
import os

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from legereocr.ingesta.imagenes import leer_imagen
from legereocr.pre import corregir, diagnosticar, foto


def _pagina(alto=900, ancho=650) -> np.ndarray:
    im = Image.new("RGB", (ancho, alto), (250, 250, 250))
    d = ImageDraw.Draw(im)
    for i in range(18):
        d.rectangle([60, 70 + i * 44, ancho - 60 - (i % 4) * 50, 90 + i * 44], fill=(30, 30, 30))
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def _foto_sintetica() -> tuple[np.ndarray, np.ndarray]:
    """Página con perspectiva sobre un fondo de mesa texturizado; devuelve (foto, esquinas)."""
    pag = _pagina()
    alto, ancho = pag.shape[:2]
    rng = np.random.default_rng(7)
    fondo = np.full((1100, 1000, 3), (90, 110, 130), np.uint8)
    fondo = cv2.add(fondo, rng.integers(0, 45, fondo.shape, dtype=np.uint8))
    origen = np.array([[0, 0], [ancho, 0], [ancho, alto], [0, alto]], np.float32)
    destino = np.array([[150, 120], [820, 170], [870, 980], [110, 930]], np.float32)
    h = cv2.getPerspectiveTransform(origen, destino)
    cv2.warpPerspective(pag, h, (1000, 1100), dst=fondo, borderMode=cv2.BORDER_TRANSPARENT)
    return fondo, destino


def test_escaneo_limpio_sale_intacto():
    pag = _pagina()
    diag = diagnosticar(pag)
    assert diag["foto"] is False
    salida, _ = corregir(pag, diag)
    assert np.array_equal(salida, pag)
    assert "foto_correccion" not in diag


def test_detecta_foto_con_fondo():
    img, _ = _foto_sintetica()
    diag = diagnosticar(img)
    assert diag["foto"] is True
    assert diag["foto_ocupacion"] < 0.95


def test_perspectiva_clasica_endereza(monkeypatch):
    monkeypatch.setenv("LEGERE_FOTO_FONDO_LISO", "0")   # estas pruebas miden la perspectiva/UVDoc, no el recorte del papel sobre fondo liso
    monkeypatch.setenv("LEGERE_FOTO_CURVATURA", "0")
    monkeypatch.setenv("LEGERE_FOTO_PERSPECTIVA", "1")
    img, esquinas = _foto_sintetica()
    plano = foto.enderezar_perspectiva(img, esquinas)
    assert plano[5:15, 5:15].min() > 200      # esquina = papel, no fondo de mesa
    assert plano[-15:-5, -15:-5].min() > 200
    diag = diagnosticar(img)
    salida, _ = corregir(img, diag)
    assert diag["foto_correccion"] == ["perspectiva"]
    assert salida.shape[0] < img.shape[0]


def test_kill_switch_foto(monkeypatch):
    monkeypatch.setenv("LEGERE_FOTO", "0")
    img, _ = _foto_sintetica()
    diag = diagnosticar(img)
    assert diag["foto"] is False
    assert "foto_correccion" not in diag


def test_sin_uvdoc_ni_optin_no_toca_la_foto(monkeypatch):
    monkeypatch.setenv("LEGERE_FOTO_FONDO_LISO", "0")   # estas pruebas miden la perspectiva/UVDoc, no el recorte del papel sobre fondo liso
    monkeypatch.setenv("LEGERE_FOTO_CURVATURA", "0")
    monkeypatch.delenv("LEGERE_FOTO_PERSPECTIVA", raising=False)
    img, _ = _foto_sintetica()
    diag = diagnosticar(img)
    corregir(img, diag)
    assert "foto_correccion" not in diag


def test_corregir_pasa_modelos_dir_a_uvdoc(monkeypatch, tmp_path):
    monkeypatch.setenv("LEGERE_FOTO_FONDO_LISO", "0")   # estas pruebas miden la perspectiva/UVDoc, no el recorte del papel sobre fondo liso
    # Legere(modelos_dir=) no llegaba a UVDoc: en una instalación con pip la foto salía sin desabombar
    monkeypatch.delenv("LEGERE_FOTO_CURVATURA", raising=False)
    vistos = []

    def falso(img, modelos_dir=None):
        vistos.append(modelos_dir)
        return img.copy()

    monkeypatch.setattr(foto, "desabombar", falso)
    img, _ = _foto_sintetica()
    diag = diagnosticar(img)
    corregir(img, diag, modelos_dir=tmp_path)
    assert vistos == [tmp_path]
    assert diag["foto_correccion"] == ["uvdoc"]


def test_ruta_uvdoc_usa_las_carpetas_de_modelos(monkeypatch, tmp_path):
    monkeypatch.delenv("LEGERE_UVDOC", raising=False)
    entorno = tmp_path / "entorno"
    entorno.mkdir()
    (entorno / foto.UVDOC_ARCHIVO).write_bytes(b"x")
    monkeypatch.setenv("LEGERE_MODELOS", str(entorno))
    assert foto.ruta_uvdoc() == str(entorno / foto.UVDOC_ARCHIVO)
    monkeypatch.delenv("LEGERE_MODELOS")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "modelos").mkdir()
    (tmp_path / "modelos" / foto.UVDOC_ARCHIVO).write_bytes(b"x")
    assert os.path.samefile(foto.ruta_uvdoc(), tmp_path / "modelos" / foto.UVDOC_ARCHIVO)


@pytest.mark.parametrize("orientacion", [3, 6, 8])
def test_exif_orientacion_respetada(tmp_path, orientacion):
    im = Image.fromarray(np.full((300, 200, 3), 200, np.uint8))
    exif = Image.Exif()
    exif[0x0112] = orientacion
    ruta = tmp_path / "f.jpg"
    im.save(ruta, exif=exif)
    img = leer_imagen(ruta)
    esperado = (200, 300) if orientacion in (6, 8) else (300, 200)
    assert img.shape[:2] == esperado


def test_exif_camara(tmp_path):
    im = Image.fromarray(np.full((50, 50, 3), 200, np.uint8))
    sin, con = tmp_path / "a.jpg", tmp_path / "b.jpg"
    im.save(sin)
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = "MarcaX", "ModeloY"
    im.save(con, exif=exif)
    from legereocr.ingesta.imagenes import tiene_exif_camara
    assert not tiene_exif_camara(sin)
    assert tiene_exif_camara(con)


def test_heic_sin_modulo_falla_limpio(tmp_path, monkeypatch):
    from legereocr.ingesta.pdf import IngestaError
    ruta = tmp_path / "x.heic"
    ruta.write_bytes(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64)
    monkeypatch.setenv("LEGERE_HEIC", "0")
    with pytest.raises(IngestaError):
        leer_imagen(ruta)


@pytest.mark.skipif(foto.ruta_uvdoc() is None, reason="falta modelos/uvdoc.onnx")
def test_uvdoc_corrige_y_sombras_solo_opt_in(monkeypatch):
    monkeypatch.setenv("LEGERE_FOTO_FONDO_LISO", "0")   # estas pruebas miden la perspectiva/UVDoc, no el recorte del papel sobre fondo liso
    img, _ = _foto_sintetica()
    diag = diagnosticar(img)
    corregir(img, diag)
    assert diag["foto_correccion"] == ["uvdoc"]
    monkeypatch.setenv("LEGERE_FOTO_SOMBRAS", "1")
    diag = diagnosticar(img)
    salida, _ = corregir(img, diag)
    assert diag["foto_correccion"] == ["uvdoc", "sombras"]
    assert salida.dtype == np.uint8 and salida.ndim == 3
    assert np.array_equal(corregir(_pagina(), diagnosticar(_pagina()))[0], _pagina())


@pytest.mark.parametrize("forma", [(1, 1), (8, 8), (20, 600), (31, 31), (40, 40)])
def test_imagenes_degeneradas_no_rompen_el_camino_de_foto(forma):
    """Imágenes diminutas o casi vacías: nunca ZeroDivisionError ni cv2.error."""
    for valor in (0, 110, 128, 255):
        img = np.full((*forma, 3), valor, np.uint8)
        diag = diagnosticar(img)
        corregir(img, diag)
        assert diag["foto"] in (True, False)


def test_cuadrilatero_degenerado_no_divide_por_cero(monkeypatch):
    degenerado = np.array([[10, 10], [10, 10], [200, 200], [10, 200]], np.float32)
    monkeypatch.setattr(foto, "detectar_pagina", lambda img: {
        "esquinas": degenerado, "ocupacion": 0.5, "contraste_fondo": 30.0})
    res = foto.detectar_foto(np.full((300, 300, 3), 120, np.uint8))
    assert res["foto"] is False


def test_segmentacion_no_depende_del_generador_de_opencv():
    """GrabCut usa el generador de OpenCV (uno por hilo): sin semilla fija, la página de la MISMA foto cambiaba según lo
    procesado antes en ese hilo. Fondo claro y ruidoso, casi del tono del papel: el caso donde la segmentación duda."""
    pag = _pagina()
    alto, ancho = pag.shape[:2]
    rng = np.random.default_rng(3)
    fondo = cv2.add(np.full((1100, 1000, 3), (200, 205, 210), np.uint8), rng.integers(0, 50, (1100, 1000, 3), dtype=np.uint8))
    pag = np.clip(pag.astype(int) - 15 + rng.integers(0, 20, pag.shape), 0, 255).astype(np.uint8)
    origen = np.array([[0, 0], [ancho, 0], [ancho, alto], [0, alto]], np.float32)
    destino = np.array([[150, 120], [820, 170], [870, 980], [110, 930]], np.float32)
    cv2.warpPerspective(pag, cv2.getPerspectiveTransform(origen, destino), (1000, 1100), dst=fondo,
                        borderMode=cv2.BORDER_TRANSPARENT)
    img = cv2.resize(fondo, (500, 550))
    mascaras = []
    for semilla in (1, 2, 3, 4):
        cv2.setRNGSeed(semilla)          # otro estado del generador, como tras otras páginas en el mismo hilo
        mascaras.append(foto._segmentar_pagina(img))
    assert all(np.array_equal(m, mascaras[0]) for m in mascaras[1:])
