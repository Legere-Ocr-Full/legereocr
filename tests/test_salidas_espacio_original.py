"""hOCR y ALTO en el espacio del ORIGINAL (por defecto): cajas sobre la tinta del archivo original.

Sin modelos. La verdad son rectángulos de tinta en un lienzo "original" sintético; la imagen corregida se fabrica con las
MISMAS operaciones del pipeline (giro horario, escala, ``rotar_sin_recorte``) y las cajas del documento se miden sobre la tinta
de esa imagen corregida, de modo que el mapeo inverso se prueba contra una verdad independiente.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from legereocr.pre import geometria
from legereocr.salidas.alto import NS, alto
from legereocr.salidas.hocr import hocr
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

A = "{" + NS + "}"
# palabras: (x0, y0, x1, y1) en el original (px)
CAJAS = [(60, 50, 180, 80), (200, 50, 330, 80), (60, 120, 150, 150), (170, 120, 300, 150), (60, 200, 220, 232), (250, 200, 340, 232)]
ANCHO, ALTO = 420, 300


def _capa_horizontal(cajas):
    capa = np.full((ALTO, ANCHO), 255, np.uint8)
    for x0, y0, x1, y1 in cajas:
        capa[y0:y1, x0:x1] = 0
    return capa


def _capa_original(cajas, rotacion, escala, deskew):
    """El ORIGINAL de la capa: el texto horizontal de la página corregida, con la inversa de giro, escala y enderezado (el texto
    de una página torcida está torcido en el original, como en un escaneo real)."""
    gris = _capa_horizontal(cajas)
    if deskew:
        gris = geometria.rotar_sin_recorte(gris, -deskew)
    if escala != 1.0:
        gris = cv2.resize(gris, (round(gris.shape[1] / escala), round(gris.shape[0] / escala)), interpolation=cv2.INTER_AREA)
    if rotacion:
        gris = np.ascontiguousarray(np.rot90(gris, k=(rotacion // 90) % 4))
    return gris


def _corregir(gris, rotacion, escala, deskew):
    if rotacion:
        gris = np.ascontiguousarray(np.rot90(gris, k=(-rotacion // 90) % 4))
    if escala != 1.0:
        gris = cv2.resize(gris, (round(gris.shape[1] * escala), round(gris.shape[0] * escala)), interpolation=cv2.INTER_CUBIC)
    if deskew:
        gris = geometria.rotar_sin_recorte(gris, deskew)
    return gris


def _caja_de_tinta(gris):
    ys, xs = np.nonzero(gris < 128)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _documento(rotacion, escala, deskew, ruta="/no/existe.png", diag=None):
    corr = _corregir(_capa_original(CAJAS, rotacion, escala, deskew), rotacion, escala, deskew)
    cajas = [_caja_de_tinta(_corregir(_capa_original([c], rotacion, escala, deskew), rotacion, escala, deskew)) for c in CAJAS]
    lineas = [Linea(texto=f"p{i}", caja=c, confianza=0.9, palabras=[Palabra(f"p{i}", c, 0.9)]) for i, c in enumerate(cajas)]
    pag = Pagina(indice=0, ancho=corr.shape[1], alto=corr.shape[0], lineas=lineas, diagnostico=dict(diag or {}),
                 transformacion=Transformacion(rotacion=rotacion, deskew_grados=deskew, escala=escala))
    return Documento(paginas=[pag], ruta=ruta, version_pipeline="t"), corr


def _cajas_hocr(xml):
    pagina = re.search(r'class="ocr_page"[^>]*title="([^"]*)"', xml).group(1)
    lienzo = tuple(int(v) for v in re.search(r"bbox 0 0 (\d+) (\d+)", pagina).groups())
    cajas = [tuple(int(v) for v in m) for m in re.findall(r'class="ocrx_word"[^>]*title="bbox (\d+) (\d+) (\d+) (\d+);', xml)]
    return lienzo, cajas


def _cajas_alto(xml):
    raiz = ET.fromstring(xml)
    pag = raiz.find(f".//{A}Page")
    lienzo = (int(pag.get("WIDTH")), int(pag.get("HEIGHT")))
    cajas = []
    for s in raiz.iter(f"{A}String"):
        x, y, w, h = (int(s.get(k)) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
        cajas.append((x, y, x + w, y + h))
    return lienzo, cajas


def _comprobar(lienzo, cajas, verdad, dim):
    # el lienzo de una página enderezada se recupera analíticamente con +-2 px (la expansión del lienzo redondea hacia arriba)
    assert abs(lienzo[0] - dim[0]) <= 2 and abs(lienzo[1] - dim[1]) <= 2, (lienzo, dim)
    assert len(cajas) == len(verdad)
    ious = [_iou(c, v) for c, v in zip(cajas, verdad)]
    assert float(np.median(ious)) >= 0.8, ious
    assert min(ious) >= 0.6, ious
    for x0, y0, x1, y1 in cajas:
        assert 0 <= x0 < x1 <= lienzo[0] and 0 <= y0 < y1 <= lienzo[1]


CASOS = [(0, 1.0, 0.0), (90, 1.0, 0.0), (180, 1.0, 0.0), (270, 1.0, 0.0), (0, 1.0, 3.0), (0, 1.0, -3.0), (90, 1.0, 3.0),
         (0, 2.0, 0.0), (270, 2.0, -3.0), (180, 1.5, 3.0)]


@pytest.mark.parametrize("rotacion,escala,deskew", CASOS)
def test_cajas_de_hocr_y_alto_caen_sobre_la_tinta_del_original(rotacion, escala, deskew):
    doc, _ = _documento(rotacion, escala, deskew)
    verdad = [_caja_de_tinta(_capa_original([c], rotacion, escala, deskew)) for c in CAJAS]
    orig = _capa_original(CAJAS, rotacion, escala, deskew)
    for emitir, leer in ((hocr, _cajas_hocr), (alto, _cajas_alto)):
        lienzo, cajas = leer(emitir(doc))
        _comprobar(lienzo, cajas, verdad, (orig.shape[1], orig.shape[0]))


@pytest.mark.parametrize("dpi", [150, 300])
def test_pdf_a_150_y_300_dpi_usa_la_pagina_rasterizada(dpi):
    f = dpi / 300.0
    verdad = [tuple(round(v * f) for v in c) for c in CAJAS]
    ancho, alto_px = round(ANCHO * f), round(ALTO * f)
    lineas = [Linea(texto=f"p{i}", caja=tuple(map(float, c)), confianza=0.9, palabras=[Palabra(f"p{i}", tuple(map(float, c)), 0.9)])
              for i, c in enumerate(verdad)]
    # escala_carga NO se deshace en un PDF: el lienzo es el render al DPI de ingesta
    pag = Pagina(indice=0, ancho=ancho, alto=alto_px, lineas=lineas, transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": dpi, "escala_carga": 0.5})
    doc = Documento(paginas=[pag], ruta="/no/existe.pdf", version_pipeline="t")
    xml = hocr(doc)
    lienzo, cajas = _cajas_hocr(xml)
    _comprobar(lienzo, cajas, verdad, (ancho, alto_px))
    assert f"scan_res {dpi} {dpi}" in xml


def test_imagen_reducida_en_la_carga_vuelve_a_los_pixeles_del_archivo():
    # el archivo mide 2x la imagen de trabajo (escala_carga 0.5): lienzo y cajas van en píxeles del archivo
    doc, _ = _documento(90, 1.0, 0.0, diag={"dpi_efectivo": 100, "escala_carga": 0.5})
    xml = hocr(doc)
    lienzo, cajas = _cajas_hocr(xml)
    verdad = [tuple(2 * v for v in _caja_de_tinta(_capa_original([c], 90, 1.0, 0.0))) for c in CAJAS]
    _comprobar(lienzo, cajas, verdad, (2 * ALTO, 2 * ANCHO))
    assert "scan_res 200 200" in xml
    lienzo_a, cajas_a = _cajas_alto(alto(doc))
    _comprobar(lienzo_a, cajas_a, verdad, (2 * ALTO, 2 * ANCHO))


@pytest.mark.parametrize("rotacion,escala,deskew", [(90, 1.0, 0.0), (0, 2.0, 3.0)])
def test_espacio_corregida_conserva_el_contrato_historico(rotacion, escala, deskew):
    doc, corr = _documento(rotacion, escala, deskew)
    pag = doc.paginas[0]
    for emitir, leer in ((hocr, _cajas_hocr), (alto, _cajas_alto)):
        lienzo, cajas = leer(emitir(doc, espacio="corregida"))
        assert lienzo == (pag.ancho, pag.alto) == (corr.shape[1], corr.shape[0])
        assert cajas == [tuple(round(v) for v in ln.caja) for ln in pag.lineas]


def test_variable_de_entorno_corregida_equivale_al_argumento(monkeypatch):
    doc, _ = _documento(90, 1.0, 0.0)
    monkeypatch.setenv("LEGERE_ESPACIO_SALIDAS", "corregida")
    assert hocr(doc) == hocr(doc, espacio="corregida")
    assert alto(doc) == alto(doc, espacio="corregida")


def test_foto_aplanada_sigue_en_el_espacio_corregido():
    doc, _ = _documento(0, 1.0, 0.0)
    pag = doc.paginas[0]
    pag.transformacion = Transformacion(invertible=False)
    xml = hocr(doc)
    assert "x_aplanada 1" in xml
    assert f"bbox 0 0 {pag.ancho} {pag.alto}" in xml
    assert "foto aplanada" in alto(doc)


def test_hocr_y_alto_bien_formados_con_scan_res():
    doc, _ = _documento(270, 2.0, -3.0, diag={"dpi_efectivo": 300})
    xml = hocr(doc)
    assert ET.fromstring(xml).tag.endswith("html")
    assert re.search(r'image &quot;[^"]*&quot;; bbox 0 0 \d+ \d+; ppageno 0; scan_res 300 300', xml)
    ET.fromstring(alto(doc))
