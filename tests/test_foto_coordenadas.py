"""Coordenadas de las páginas de FOTO aplanada (UVDoc/perspectiva).

La deformación de UVDoc no es paramétrica: ``Transformacion`` no puede deshacerla
(``invertible=False``). Política: toda salida que pinta texto sobre una imagen usa
la imagen APLANADA (la corregida) como base; jamás se superpone texto al original
deformado. Aquí se verifica la alineación con el texto extraído y el render.
"""

import logging
from pathlib import Path

import cv2
import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw

from legereocr.pre import corregir, diagnosticar, foto
from legereocr.salidas.hocr import hocr as vista_hocr
from legereocr.salidas.alto import alto as vista_alto
from legereocr.salidas.pdf_buscable import pdf_buscable
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion
from tests.test_pdf_buscable import extraer_pagina
from tests.test_pdf_presentable import (
    _fuente,
    como_bgr,
    requiere_modelos,
)

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
DPI = 150
PALABRAS = [("alfa", 100, 300), ("bravo", 420, 640)]
Y0, Y1 = 400, 470


def _plana() -> np.ndarray:
    """Página aplanada de referencia: dos bloques negros en posiciones conocidas."""
    im = Image.new("L", (800, 1000), 245)
    d = ImageDraw.Draw(im)
    for _, x0, x1 in PALABRAS:
        d.rectangle([x0, Y0, x1, Y1], fill=20)
    return np.array(im)


def _deformada(plana: np.ndarray) -> np.ndarray:
    """La misma página con deformación sinusoidal (lo que haría una foto abombada)."""
    alto, ancho = plana.shape
    ys, xs = np.mgrid[0:alto, 0:ancho].astype(np.float32)
    mapa_y = ys + 70.0 * np.sin(xs / ancho * np.pi)
    return cv2.remap(plana, xs, mapa_y, cv2.INTER_LINEAR, borderValue=245)


def _pagina(invertible: bool, indice: int = 0) -> Pagina:
    palabras = [Palabra(texto=t, caja=(x0, Y0, x1, Y1), confianza=0.95)
                for t, x0, x1 in PALABRAS]
    linea = Linea(texto="alfa bravo", caja=(100, Y0, 640, Y1), confianza=0.95,
                  palabras=palabras)
    return Pagina(indice=indice, ancho=800, alto=1000, lineas=[linea],
                  transformacion=Transformacion(invertible=invertible),
                  diagnostico={"dpi_efectivo": DPI, "ancho_pt": 800 * 72 / DPI,
                               "alto_pt": 1000 * 72 / DPI})


def _caja_y_gris(ruta: Path, indice: int = 0):
    texto, cajas = extraer_pagina(ruta, indice)
    doc = pdfium.PdfDocument(str(ruta))
    try:
        pag = doc[indice]
        alto_pt = pag.get_height()
        gris = pag.render(scale=2.0).to_numpy()[:, :, 0]
    finally:
        doc.close()
    return texto, cajas, alto_pt, gris


def _tinta(gris, alto_pt, cajas_grupo) -> float:
    """Fracción de píxeles oscuros bajo la envolvente de unos caracteres."""
    l, b = min(c[0] for c in cajas_grupo), min(c[1] for c in cajas_grupo)
    r, t = max(c[2] for c in cajas_grupo), max(c[3] for c in cajas_grupo)
    recorte = gris[int((alto_pt - t) * 2):int((alto_pt - b) * 2), int(l * 2):int(r * 2)]
    return float((recorte < 128).mean()) if recorte.size else 0.0


def _tinta_bajo_palabras(ruta: Path) -> list[float]:
    texto, cajas, alto_pt, gris = _caja_y_gris(ruta)
    salida = []
    for palabra, _, _ in PALABRAS:
        i = texto.index(palabra)
        salida.append(_tinta(gris, alto_pt, cajas[i:i + len(palabra)]))
    return salida


@pytest.fixture()
def origen_deformado(tmp_path):
    ruta = tmp_path / "foto.png"
    Image.fromarray(_deformada(_plana()), "L").save(ruta, dpi=(DPI, DPI))
    return ruta


def test_fiel_foto_aplanada_usa_la_imagen_aplanada(tmp_path, origen_deformado):
    salida = tmp_path / "s.pdf"
    pdf_buscable(Documento([_pagina(False)], str(origen_deformado), "t"),
                 origen_deformado, salida, imagenes={0: como_bgr(_plana())})
    texto, _ = extraer_pagina(salida)
    assert "alfa" in texto and "bravo" in texto
    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 1
        assert abs(float(pdf.pages[0].mediabox[2]) - 800 * 72 / DPI) < 0.1
    assert all(f > 0.6 for f in _tinta_bajo_palabras(salida))      # texto sobre su tinta


def test_fiel_foto_sin_imagen_no_pone_texto_desplazado(tmp_path, origen_deformado, caplog):
    salida = tmp_path / "s.pdf"
    with caplog.at_level(logging.WARNING):
        pdf_buscable(Documento([_pagina(False)], str(origen_deformado), "t"),
                     origen_deformado, salida)
    assert "alfa" not in extraer_pagina(salida)[0]
    assert "no invertible" in caplog.text


def test_fiel_pagina_invertible_no_cambia(tmp_path):
    """Control: con Transformacion invertible el texto va sobre el original, sin imagen."""
    ruta = tmp_path / "plana.png"
    Image.fromarray(_plana(), "L").save(ruta, dpi=(DPI, DPI))
    salida = tmp_path / "s.pdf"
    pdf_buscable(Documento([_pagina(True)], str(ruta), "t"), ruta, salida)
    assert all(f > 0.6 for f in _tinta_bajo_palabras(salida))


def test_el_origen_deformado_desalinea_sin_la_politica(tmp_path, origen_deformado):
    """Demuestra el defecto que evita la política: texto sobre el original deformado."""
    salida = tmp_path / "s.pdf"
    pdf_buscable(Documento([_pagina(True)], str(origen_deformado), "t"),
                 origen_deformado, salida)
    assert min(_tinta_bajo_palabras(salida)) < 0.3


def test_mixto_conserva_orden_de_paginas(tmp_path):
    ruta = tmp_path / "triple.pdf"
    pdf = pikepdf.new()
    for _ in range(3):
        pdf.add_blank_page(page_size=(100, 100))
    pdf.save(ruta)
    paginas = [_pagina(inv, i) for i, inv in enumerate((True, False, True))]
    salida = tmp_path / "s.pdf"
    pdf_buscable(Documento(paginas, str(ruta), "t"), ruta, salida,
                 imagenes={1: como_bgr(_plana())})
    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 3
        anchos = [round(float(p.mediabox[2])) for p in pdf.pages]
    assert anchos[0] == 100 and anchos[2] == 100 and anchos[1] == round(800 * 72 / DPI)
    assert "alfa" in extraer_pagina(salida, 1)[0]


def test_hocr_y_alto_declaran_la_foto_aplanada():
    doc = Documento([_pagina(False)], "foto.png", "t")
    assert "x_aplanada 1" in vista_hocr(doc)
    assert "foto aplanada" in vista_alto(doc)
    doc = Documento([_pagina(True)], "foto.png", "t")
    assert "x_aplanada" not in vista_hocr(doc)
    assert "foto aplanada" not in vista_alto(doc)


def test_corregir_marca_no_invertible_solo_si_hubo_foto(monkeypatch):
    img = np.full((300, 300, 3), 250, np.uint8)
    assert corregir(img, {"foto": False})[1].invertible is True
    monkeypatch.setattr(foto, "corregir_foto", lambda im, d, modelos_dir=None: (im, ["uvdoc"]))
    assert corregir(img, {"foto": True})[1].invertible is False
    monkeypatch.setattr(foto, "corregir_foto", lambda im, d, modelos_dir=None: (im, []))
    assert corregir(img, {"foto": True})[1].invertible is True


# ------------------------------------ e2e ------------------------------------


def _foto_con_texto() -> np.ndarray:
    pag = Image.new("RGB", (900, 1200), (250, 250, 250))
    d = ImageDraw.Draw(pag)
    for i, t in enumerate(["ACTA DE INICIO", "Contrato No. 202600000926",
                           "Valor del contrato", "Entidad contratante"]):
        d.text((80, 150 + i * 200), t, fill=(20, 20, 20), font=_fuente(60))
    pag = cv2.cvtColor(np.asarray(pag), cv2.COLOR_RGB2BGR)
    rng = np.random.default_rng(7)
    fondo = np.full((1500, 1300, 3), (90, 110, 130), np.uint8)
    fondo = cv2.add(fondo, rng.integers(0, 45, fondo.shape, dtype=np.uint8))
    ori = np.array([[0, 0], [900, 0], [900, 1200], [0, 1200]], np.float32)
    dst = np.array([[190, 140], [1090, 200], [1150, 1350], [140, 1280]], np.float32)
    cv2.warpPerspective(pag, cv2.getPerspectiveTransform(ori, dst), (1300, 1500),
                        dst=fondo, borderMode=cv2.BORDER_TRANSPARENT)
    return fondo


@pytest.mark.slow
@requiere_modelos
@pytest.mark.skipif(foto.ruta_uvdoc() is None, reason="falta modelos/uvdoc.onnx")
def test_e2e_foto_fiel_y_presentable_alineados(tmp_path):
    from legereocr.api import Legere

    origen = tmp_path / "foto.png"
    cv2.imencode(".png", _foto_con_texto())[1].tofile(str(origen))
    assert diagnosticar(_foto_con_texto())["foto"]
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    for modo in ("fiel", "presentable"):
        salida = tmp_path / f"{modo}.pdf"
        doc = ocr.pdf_buscable(origen, salida, modo=modo)
        assert doc.paginas[0].transformacion.invertible is False
        texto, cajas, alto_pt, gris = _caja_y_gris(salida)
        assert "202600000926" in texto.replace(" ", "")
        # cada línea leída aterriza sobre tinta: texto y píxeles comparten marco
        sobre_tinta = 0
        for linea in doc.paginas[0].lineas:
            i = texto.find(linea.texto[:6])
            if i >= 0:
                sobre_tinta += _tinta(gris, alto_pt, cajas[i:i + len(linea.texto)]) > 0.04
        assert sobre_tinta >= 3, modo


def test_ingesta_propaga_exif_de_camara(tmp_path):
    from legereocr import ingesta

    sin = tmp_path / "sin.png"
    Image.fromarray(np.full((50, 50, 3), 200, np.uint8)).save(sin)
    con = tmp_path / "camara.jpg"
    exif = Image.Exif()
    exif[0x010F] = "MarcaSintetica"
    Image.fromarray(np.full((50, 50, 3), 200, np.uint8)).save(con, exif=exif)
    assert next(iter(ingesta.iterar_paginas(sin))).exif_camara is False
    assert next(iter(ingesta.iterar_paginas(con))).exif_camara is True
