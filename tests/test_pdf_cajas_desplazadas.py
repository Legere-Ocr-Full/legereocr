"""Páginas PDF con CropBox/MediaBox de origen distinto de (0, 0), /Rotate y UserUnit.

Antes, la ingesta mapeaba la geometría de pdfium (espacio de usuario) a pt visuales como si
la página empezara en (0, 0): el texto nativo quedaba corrido (y el filtro de "origen fuera de
la página" descartaba texto legítimo). La verdad de estas pruebas es ``FPDF_PageToDevice``,
la misma transformación que usa el render de pdfium. PDFs 100 % sintéticos.
"""

import ctypes

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytest
from pikepdf import Array, Dictionary, Name

from legereocr.ingesta.pdf import caja_visual, iterar_paginas_pdf
from legereocr.ingesta.reglas_nativas import extraer_reglas
from legereocr.salidas.figuras_doc import _objetos_imagen_pdf
from legereocr.salidas.pdf_buscable import mapear_caja, pdf_buscable
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

_RELLENO = "El presente documento describe las obligaciones pactadas por las partes ok"

# (id, MediaBox, CropBox, Rotate, UserUnit)
CASOS = [
    ("origen0", [0, 0, 300, 400], None, 0, None),
    ("crop_desplazado", [0, 0, 300, 400], [20, 30, 250, 350], 0, None),
    ("media_negativa", [-50, -60, 250, 340], None, 0, None),
    ("crop_menor", [0, 0, 400, 500], [60, 70, 290, 390], 0, None),
    ("crop_rot90", [0, 0, 300, 400], [20, 30, 250, 350], 90, None),
    ("crop_rot180", [0, 0, 300, 400], [20, 30, 250, 350], 180, None),
    ("crop_rot270", [0, 0, 300, 400], [20, 30, 250, 350], 270, None),
    ("media_neg_rot90", [-50, -60, 250, 340], None, 90, None),
    ("rot90_sin_crop", [0, 0, 300, 400], None, 90, None),
    ("userunit", [0, 0, 300, 400], [20, 30, 250, 350], 0, 2.0),
]
IDS = [c[0] for c in CASOS]


def _pdf(ruta, media, crop, rot, uu, rect=False):
    """Página con texto (o un rectángulo negro), una regla y una imagen, a posiciones
    fijas RELATIVAS al origen de la caja efectiva."""
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(100, 100))
        p = pdf.pages[0]
        p.MediaBox = Array(media)
        if crop:
            p.CropBox = Array(crop)
        if rot:
            p.Rotate = rot
        if uu:
            p.UserUnit = uu
        caja = crop or media
        ox, oy = caja[0], caja[1]
        fuente = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1,
                                              BaseFont=Name.Helvetica))
        img = pikepdf.Stream(pdf, bytes([0, 0, 0] * 16))
        img.Type, img.Subtype = Name.XObject, Name.Image
        img.Width, img.Height, img.BitsPerComponent = 4, 4, 8
        img.ColorSpace = Name.DeviceRGB
        p.Resources = Dictionary(Font=Dictionary(F1=fuente),
                                 XObject=Dictionary(Im1=pdf.make_indirect(img)))
        if rect:
            cont = f"0 g {ox + 40} {oy + 50} 60 30 re f"
        else:
            cont = (f"BT /F1 6 Tf {ox + 20} {oy + 60} Td ({_RELLENO}) Tj ET "
                    f"1 w {ox + 30} {oy + 200} m {ox + 130} {oy + 200} l S "
                    f"q 40 0 0 40 {ox + 30} {oy + 100} cm /Im1 Do Q")
        p.Contents = pdf.make_indirect(pikepdf.Stream(pdf, cont.encode()))
        pdf.save(ruta)
    return ox, oy


def _a_visual(ruta, x, y):
    """Verdad: punto de usuario → pt visuales (origen arriba-izq) con FPDF_PageToDevice."""
    doc = pdfium.PdfDocument(str(ruta))
    try:
        pg = doc[0]
        w, h = pg.get_size()
        k = 64
        dx, dy = ctypes.c_int(), ctypes.c_int()
        assert pdfium_c.FPDF_PageToDevice(pg, 0, 0, round(w * k), round(h * k), 0,
                                          x, y, ctypes.byref(dx), ctypes.byref(dy))
        return dx.value / k, dy.value / k
    finally:
        doc.close()


def _dentro(caja, punto, tol):
    return (caja[0] - tol <= punto[0] <= caja[2] + tol
            and caja[1] - tol <= punto[1] <= caja[3] + tol)


@pytest.fixture(params=CASOS, ids=IDS)
def caso(request, tmp_path):
    _, media, crop, rot, uu = request.param
    ruta = tmp_path / "t.pdf"
    ox, oy = _pdf(ruta, media, crop, rot, uu)
    return ruta, ox, oy, (media, crop, rot, uu)


def test_texto_nativo_en_su_sitio_y_sin_perder_texto(caso):
    ruta, ox, oy, _ = caso
    pag = next(iter(iterar_paginas_pdf(ruta)))
    assert pag.texto_nativo and "presente documento" in pag.texto_nativo
    linea = pag.lineas_nativas[0]
    assert "presente documento" in linea.texto
    # el inicio de la línea base está en la esquina izquierda de la caja visual
    inicio = _a_visual(ruta, ox + 20, oy + 60)
    assert _dentro(linea.caja_pt, inicio, 3.0), (linea.caja_pt, inicio)
    # y la caja cabe en la página visual
    assert 0 <= linea.caja_pt[0] and linea.caja_pt[2] <= pag.ancho_pt + 0.5
    assert 0 <= linea.caja_pt[1] and linea.caja_pt[3] <= pag.alto_pt + 0.5


def test_reglas_nativas_en_su_sitio(caso):
    ruta, ox, oy, _ = caso
    doc = pdfium.PdfDocument(str(ruta))
    try:
        pg = doc[0]
        w, h = pg.get_size()
        reglas = extraer_reglas(pg, w, h)
    finally:
        doc.close()
    assert len(reglas) == 1
    a, b = _a_visual(ruta, ox + 30, oy + 200), _a_visual(ruta, ox + 130, oy + 200)
    esperada = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
    assert all(abs(r - e) <= 1.0 for r, e in zip(reglas[0], esperada)), (reglas[0], esperada)


def test_figura_embebida_en_su_sitio(caso):
    ruta, ox, oy, _ = caso
    objs, esc, _ = _objetos_imagen_pdf((ruta, 0), ancho_px=600)
    assert len(objs) == 1
    caja = objs[0][0]
    a, b = _a_visual(ruta, ox + 30, oy + 100), _a_visual(ruta, ox + 70, oy + 140)
    esperada = (min(a[0], b[0]) * esc, min(a[1], b[1]) * esc,
                max(a[0], b[0]) * esc, max(a[1], b[1]) * esc)
    assert all(abs(c - e) <= 2.0 * esc for c, e in zip(caja, esperada)), (caja, esperada)


def _tinta_px(ruta, escala=2.0):
    doc = pdfium.PdfDocument(str(ruta))
    try:
        pg = doc[0]
        w, h = pg.get_size()
        img = pg.render(scale=escala).to_numpy()[..., :3].min(axis=2)
    finally:
        doc.close()
    ys, xs = np.nonzero(img < 128)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), (w, h), img.shape


def test_pdf_buscable_y_anclaje_sobre_la_tinta(tmp_path, caso):
    _, _, _, (media, crop, rot, uu) = caso
    origen = tmp_path / "o.pdf"
    _pdf(origen, media, crop, rot, uu, rect=True)
    (x0, y0, x1, y1), (w_pt, h_pt), (alto_px, ancho_px) = _tinta_px(origen)
    palabra = Palabra(texto="HOLA", caja=(x0, y0, x1, y1), confianza=0.95)
    linea = Linea(texto="HOLA", caja=palabra.caja, confianza=0.95, palabras=[palabra])
    pagina = Pagina(indice=0, ancho=ancho_px, alto=alto_px, lineas=[linea],
                    transformacion=Transformacion(), origen_texto="ocr",
                    diagnostico={"dpi_efectivo": 144, "ancho_pt": w_pt, "alto_pt": h_pt})
    doc = Documento(paginas=[pagina], ruta="d.pdf", version_pipeline="test")
    salida = tmp_path / "s.pdf"
    pdf_buscable(doc, origen, salida)

    # (a) anclaje: la caja en pt (origen abajo-izq, espacio visual) cae sobre la tinta
    esperada = (x0 / 2, h_pt - y1 / 2, x1 / 2, h_pt - y0 / 2)
    assert all(abs(c - e) <= 0.6 for c, e in zip(mapear_caja(palabra.caja, pagina), esperada))

    # (b) la capa invisible re-extraída con pdfium cae sobre la tinta (en pt visuales)
    d = pdfium.PdfDocument(str(salida))
    try:
        pg = d[0]
        tp = pg.get_textpage()
        assert "HOLA" in tp.get_text_bounded()
        cajas = [tp.get_charbox(i, loose=True) for i in range(tp.count_chars())]
        capa = (min(c[0] for c in cajas), min(c[1] for c in cajas),
                max(c[2] for c in cajas), max(c[3] for c in cajas))
        vis = caja_visual(pg, *capa)
    finally:
        d.close()
    tinta = (x0 / 2, y0 / 2, x1 / 2, y1 / 2)
    assert all(abs(v - t) <= 0.2 * 30 for v, t in zip(vis, tinta)), (vis, tinta)
