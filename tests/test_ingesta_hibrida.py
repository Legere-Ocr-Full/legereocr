"""Regla de página híbrida: imágenes GRANDES (unión + componentes), no la suma de logos y sellos."""

import io
import time

import pikepdf
import pytest
from PIL import Image, ImageDraw

from legereocr import ingesta
from legereocr.ingesta import pdf

TEXTO = ("Registro presupuestal de prueba número 202600000926, expedido para el rubro de "
         "funcionamiento de la vigencia fiscal con cargo al presupuesto general.")
CARTA = (612, 792)


def _jpg(ancho=120, alto=160, nivel=255, barras=True, banda=None):
    """JPEG gris: fondo ``nivel``; con ``barras``, renglones oscuros (un escaneo con tinta). ``banda``
    = (x0, y0, x1, y1) en px: un único rectángulo negro (sin barras)."""
    im = Image.new("L", (ancho, alto), nivel)
    dib = ImageDraw.Draw(im)
    if banda is not None:
        dib.rectangle(banda, fill=0)
    elif barras:
        for y in range(4, alto - 4, 12):
            dib.rectangle((6, y, ancho - 6, y + 4), fill=0)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    return buf.getvalue(), (ancho, alto)


def _pdf(ruta, imagenes, texto=TEXTO, texto_antes=False, texto_xy=(72, 700), jpg=None, tam=11):
    """``imagenes``: lista de (x, y, w, h) en pt. El texto se dibuja antes o después de las imágenes."""
    jpg, (wp, hp) = jpg or _jpg()
    with pikepdf.new() as doc:
        doc.add_blank_page(page_size=CARTA)
        pag = doc.pages[-1]
        fuente = doc.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica, Encoding=pikepdf.Name.WinAnsiEncoding))
        xobj = pikepdf.Dictionary()
        cuerpo_img = b""
        for k, (x, y, w, h) in enumerate(imagenes):
            ximg = pikepdf.Stream(doc, jpg, Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image,
                                  Width=wp, Height=hp, ColorSpace=pikepdf.Name.DeviceGray,
                                  BitsPerComponent=8, Filter=pikepdf.Name.DCTDecode)
            xobj[f"/Im{k}"] = doc.make_indirect(ximg)
            cuerpo_img += f"q {w:g} 0 0 {h:g} {x:g} {y:g} cm /Im{k} Do Q\n".encode()
        bt = (f"BT /F1 {tam} Tf {texto_xy[0]} {texto_xy[1]} Td (".encode()
              + texto.encode("cp1252") + b") Tj ET\n")
        contenido = (bt + cuerpo_img) if texto_antes else (cuerpo_img + bt)
        pag.Resources = pikepdf.Dictionary(XObject=xobj, Font=pikepdf.Dictionary(F1=fuente))
        pag.Contents = doc.make_indirect(pikepdf.Stream(doc, contenido))
        doc.save(ruta)
    return ruta


def _primera(ruta):
    return next(ingesta.iterar_paginas(ruta))


def test_logos_y_sellos_dispersos_que_suman_mucho_son_nativa(tmp_path):
    # 6 sellos de 180x200 pt (7.4 % cada uno, 44 % en suma) con huecos de 20 pt o más entre sí
    cajas = [(20 + 200 * c, 20 + 260 * f, 180, 200) for c in range(3) for f in range(2)]
    ruta = _pdf(tmp_path / "sellos.pdf", cajas)
    suma = sum(w * h for _, _, w, h in cajas) / (CARTA[0] * CARTA[1])
    assert suma >= 0.32
    with pdf._BLOQUEO_PDFIUM:
        doc = pdf._abrir(ruta, None)
        try:
            pg = doc[0]
            assert pdf._fraccion_imagen(pg, *pg.get_size()) >= 0.32
            assert pdf._fraccion_grande(pg, *pg.get_size()) == 0.0
        finally:
            doc.close()
    pagina = _primera(ruta)
    assert pagina.texto_nativo is not None
    assert not pagina.imagen_cargada


def test_escaneo_en_tiras_contiguas_con_renglon_es_hibrida(tmp_path):
    # 4 tiras contiguas que cubren ~64 % de la página: cada una pesa 16 % pero juntas son un escaneo
    tiras = [(36, 96 + 125 * k, 540, 125) for k in range(4)]
    pagina = _primera(_pdf(tmp_path / "tiras.pdf", tiras))
    assert pagina.texto_nativo is None
    assert pagina.imagen_cargada


def test_escaneo_en_tiras_pequenas_con_hueco_de_una_celda_sigue_unido(tmp_path, monkeypatch):
    # tiras de 6 % del alto (cada una < MIN_COMPONENTE) separadas ~1 %: unidas por la dilatación, 42 %
    tiras = [(36, 96 + 55 * k, 540, 47) for k in range(8)]
    ruta = _pdf(tmp_path / "tiras2.pdf", tiras)
    monkeypatch.setenv("LEGERE_OCR_REGIONES", "0")
    assert _primera(ruta).texto_nativo is None
    monkeypatch.delenv("LEGERE_OCR_REGIONES")
    assert _primera(ruta).texto_nativo is None      # por defecto manda la regla binaria: OCR completo
    monkeypatch.setenv("LEGERE_OCR_REGIONES_DESDE_OCR", "1")
    pagina = _primera(ruta)       # con regiones: unidas son UNA región (42 %), no un escaneo
    assert pagina.texto_nativo is not None and len(pagina.regiones_ocr) == 1


def test_componentes_imagen_metricas():
    union, mayor, grande = pdf._componentes_imagen([(0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5)])
    assert union == pytest.approx(0.5) and mayor == pytest.approx(0.5) and grande == pytest.approx(0.5)
    assert pdf._componentes_imagen([]) == (0.0, 0.0, 0.0)
    # dos cajas solapadas no se cuentan dos veces
    u, _, _ = pdf._componentes_imagen([(0.0, 0.0, 0.5, 0.5), (0.0, 0.0, 0.5, 0.5)])
    assert u == pytest.approx(0.25)


def test_imagen_grande_con_renglon_aparte_sigue_hibrida(tmp_path):
    # 52 % de la página con tinta: en esencia un escaneo, OCR completo
    pagina = _primera(_pdf(tmp_path / "escaneo.pdf", [(36, 96, 504, 504)]))
    assert pagina.texto_nativo is None


def test_costo_de_la_geometria_por_pagina(tmp_path):
    cajas = [(10 + 20 * (k % 25), 10 + 30 * (k // 25), 18, 28) for k in range(100)]
    ruta = _pdf(tmp_path / "muchas.pdf", cajas)
    with pdf._BLOQUEO_PDFIUM:
        doc = pdf._abrir(ruta, None)
        try:
            pg = doc[0]
            w, h = pg.get_size()
            pdf._fraccion_grande(pg, w, h)
            t0 = time.perf_counter()
            for _ in range(20):
                pdf._fraccion_grande(pg, w, h)
            ms = (time.perf_counter() - t0) / 20 * 1000
        finally:
            doc.close()
    assert ms < 10        # la meta medida es < 2 ms; el margen cubre una CI cargada


def test_membrete_de_fondo_a_pagina_completa_detras_del_texto_es_nativa(tmp_path):
    fondo = _jpg(612, 792, nivel=235, barras=False)
    pagina = _primera(_pdf(tmp_path / "membrete.pdf", [(0, 0, 612, 792)], jpg=fondo))
    assert pagina.texto_nativo is not None
    assert not pagina.imagen_cargada


def test_marca_de_agua_clara_sobre_el_texto_es_nativa(tmp_path):
    fondo = _jpg(612, 792, nivel=235, barras=False)
    pagina = _primera(_pdf(tmp_path / "agua.pdf", [(0, 0, 612, 792)], jpg=fondo, texto_antes=True))
    assert pagina.texto_nativo is not None


def test_escaneo_a_pagina_completa_con_tinta_es_hibrida(tmp_path):
    escaneo = _jpg(612, 792)
    pagina = _primera(_pdf(tmp_path / "escaneo_total.pdf", [(0, 0, 612, 792)], jpg=escaneo))
    assert pagina.texto_nativo is None


TEXTO_CORTO = "Registro presupuestal 202600000926 de prueba para el rubro general."
TAM = 16


def _banda_bajo_el_texto(tmp_path):
    """Rectángulo (px = pt, origen arriba-izquierda) que ocupa el texto de ``TEXTO_CORTO``, medido con pdfium."""
    ruta = _pdf(tmp_path / "solo_texto.pdf", [], texto=TEXTO_CORTO, tam=TAM)
    with pdf._BLOQUEO_PDFIUM:
        doc = pdf._abrir(ruta, None)
        try:
            pg = doc[0]
            obj = next(iter(pg.get_objects(filter=(pdf.pdfium_c.FPDF_PAGEOBJ_TEXT,))))
            izq, abajo, der, arriba = obj.get_bounds()
        finally:
            doc.close()
    return (int(izq) + 2, int(CARTA[1] - arriba) + 2, int(der) - 2, int(CARTA[1] - abajo) - 2)


def test_texto_debajo_de_una_imagen_opaca_no_explica_su_tinta(tmp_path):
    fondo = _jpg(612, 792, banda=_banda_bajo_el_texto(tmp_path))
    ruta = _pdf(tmp_path / "oculto.pdf", [(0, 0, 612, 792)], texto=TEXTO_CORTO, texto_antes=True, jpg=fondo, tam=TAM)
    assert _primera(ruta).texto_nativo is None


def test_mismo_texto_dibujado_despues_de_la_imagen_si_la_explica(tmp_path):
    fondo = _jpg(612, 792, banda=_banda_bajo_el_texto(tmp_path))
    ruta = _pdf(tmp_path / "visible.pdf", [(0, 0, 612, 792)], texto=TEXTO_CORTO, texto_antes=False, jpg=fondo, tam=TAM)
    assert _primera(ruta).texto_nativo is not None
