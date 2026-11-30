"""Salidas vectoriales (SVG y PDF vectorial): calco Bezier, modos, niveles, preparación y escritores.

Todo sintético y sin modelos ONNX: el ``Documento`` se arma a mano con una imagen dibujada con OpenCV.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest

from legereocr.salidas import _calco, pdf_vectorial, svg
from legereocr.salidas import _vectorial as V
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

NS = "{http://www.w3.org/2000/svg}"
SIN_TOPES = _calco.Limites(0, 0, 0)


def _caja_palabra(c, i, n):
    w = (c[2] - c[0]) / n
    return (c[0] + i * w, c[1], c[0] + (i + 1) * w - 4, c[3])


def _imagen(textos=("HOLA MUNDO",), caja=True, sombra=False):
    img = np.full((220, 520, 3), 235, np.uint8)
    cajas = []
    for i, t in enumerate(textos):
        y = 50 + 55 * i
        cv2.putText(img, t, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (25, 25, 25), 2, cv2.LINE_AA)
        (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
        cajas.append((30.0, float(y - h - 2), float(30 + w), float(y + 8)))
    if caja:
        cv2.rectangle(img, (330, 120), (500, 200), (40, 40, 40), 3)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    if sombra:
        gx = np.linspace(1.0, 0.55, img.shape[1], dtype=np.float32)[None, :, None]
        img = (img * gx).astype(np.uint8)
    return img, cajas


def _doc(textos=("HOLA MUNDO",), **kw):
    img, cajas = _imagen(textos, **kw)
    lineas = []
    for t, c in zip(textos, cajas):
        pals = [Palabra(texto=p, caja=_caja_palabra(c, i, len(t.split())), confianza=0.95)
                for i, p in enumerate(t.split())]
        lineas.append(Linea(texto=t, caja=c, confianza=0.95, palabras=pals))
    pag = Pagina(indice=0, ancho=img.shape[1], alto=img.shape[0], lineas=lineas, transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 100.0})
    return Documento(paginas=[pag], ruta="sintetico", version_pipeline="test"), {0: img}


def _raster_calco(calco, alto, ancho):
    lienzo = np.zeros((alto, ancho), np.uint8)
    polis = []
    u = np.linspace(0, 1, 12, endpoint=False)[None]
    for curvas in calco.contornos:
        pts = [_calco._bez_lote(c[None], u)[0] for c in curvas.astype(np.float64)]
        polis.append(np.round(np.concatenate(pts) * 16).astype(np.int32))
    cv2.fillPoly(lienzo, polis, 255, lineType=cv2.LINE_8, shift=4)
    return lienzo > 0


# ---------------------------------------------------------------- núcleo del calco

def test_calco_de_un_circulo_reproduce_la_forma_con_pocas_curvas():
    img = np.full((160, 160), 235, np.uint8)
    cv2.circle(img, (80, 80), 40, 30, -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    calco = _calco.trazar(img, ibp=0, tope=SIN_TOPES)
    assert len(calco.contornos) == 1
    assert calco.n_curvas < 40
    est = _raster_calco(calco, 160, 160)
    radio = float(np.sqrt(est.sum() / np.pi))
    assert abs(radio - 40.5) < 1.0                    # cv2.circle(r=40) rellena hasta ~40.5 px
    ys, xs = np.nonzero(est)
    assert abs(xs.mean() - 80) < 0.5 and abs(ys.mean() - 80) < 0.5


def test_ajuste_por_lotes_respeta_la_tolerancia():
    t = np.linspace(0, 2 * np.pi, 800, endpoint=False)
    forma = np.stack([100 + 60 * np.cos(t) + 12 * np.cos(5 * t), 100 + 40 * np.sin(t) + 8 * np.sin(3 * t)], 1) * 8
    segs, t1, t2, _ne = _calco._segmentos_contorno(forma, 8, 60.0, 2.0)
    res, deg = _calco._ajustar_lote(segs, t1, t2, (0.1 * 8) ** 2)
    assert deg == 0
    u = np.linspace(0, 1, 400)[None]
    muestra = np.concatenate([_calco._bez_lote(np.asarray(c)[None], u)[0] for curvas in res for c in curvas])
    d = np.sqrt(((forma[:, None, :] - muestra[None, :, :]) ** 2).sum(-1)).min(1)
    assert d.max() / 8 < 0.35        # px de la imagen: dentro de la tolerancia (más el suavizado del contorno)


def test_el_calco_une_curvas_sin_saltos():
    img, _ = _imagen()
    calco = _calco.trazar(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), ibp=0, tope=SIN_TOPES)
    assert calco.contornos
    for c in calco.contornos:
        assert np.allclose(c[:-1, 3], c[1:, 0], atol=1e-4)      # cada curva empieza donde acaba la anterior
        assert np.allclose(c[-1, 3], c[0, 0], atol=1e-3)        # y el contorno cierra


# ---------------------------------------------------------------- modos y escritores

@pytest.mark.parametrize("modo", V.MODOS)
def test_svg_es_xml_valido_en_los_tres_modos(tmp_path, modo):
    doc, imgs = _doc(("HOLA MUNDO", "SEGUNDA LINEA"))
    rutas = svg(doc, tmp_path / "a.svg", imgs, modo=modo, ibp=1)
    raiz = ET.parse(rutas[0]).getroot()
    assert raiz.tag == NS + "svg"
    assert raiz.get("viewBox") == "0 0 520 220"
    paths = list(raiz.iter(NS + "path"))
    assert paths and all(p.get("d") for p in paths)
    textos = list(raiz.iter(NS + "text"))
    if modo == "calco":
        assert not textos
    else:
        assert len(textos) == 2
        invisible = all(t.get("fill-opacity") == "0" for t in textos)
        assert invisible == (modo == "calco_buscable")


def test_texto_extraible_del_svg_y_del_pdf_es_el_ocr(tmp_path):
    doc, imgs = _doc(("HOLA MUNDO", "SEGUNDA LINEA"))
    ruta = svg(doc, tmp_path / "a.svg", imgs, modo="calco_buscable", ibp=1)[0]
    raiz = ET.parse(ruta).getroot()
    extraido = " ".join("".join(t.itertext()).strip() for t in raiz.iter(NS + "text"))
    assert "".join(extraido.split()) == "HOLAMUNDOSEGUNDALINEA"
    pdf_vectorial(doc, tmp_path / "a.pdf", imgs, modo="calco_buscable", ibp=1)
    pdf = pdfium.PdfDocument(str(tmp_path / "a.pdf"))
    try:
        t = pdf[0].get_textpage().get_text_bounded()
    finally:
        pdf.close()
    assert "".join(t.split()) == "HOLAMUNDOSEGUNDALINEA"


def test_pdf_vectorial_no_trae_imagenes_y_mide_lo_que_la_pagina(tmp_path):
    doc, imgs = _doc()
    pdf_vectorial(doc, tmp_path / "a.pdf", imgs, modo="mixto", ibp=1)
    with pikepdf.open(tmp_path / "a.pdf") as pdf:
        pag = pdf.pages[0]
        assert "/XObject" not in pag.Resources
        assert abs(float(pag.MediaBox[2]) - 520 * 72 / 100.0) < 0.5


def test_mixto_calca_menos_que_calco_porque_el_texto_se_escribe_aparte():
    doc, imgs = _doc(("HOLA MUNDO",))
    pag = doc.paginas[0]
    todo = V.construir(imgs[0], pag, modo="calco_buscable", ibp=1)
    mixto = V.construir(imgs[0], pag, modo="mixto", ibp=1)
    assert todo.calco.n_curvas > 2 * mixto.calco.n_curvas
    assert len(mixto.calco.contornos) <= 3                      # el recuadro (exterior + interior)
    assert mixto.textos and mixto.textos[0].visible


def test_mixto_conserva_las_reglas_que_cruzan_el_texto():
    img = np.full((140, 520, 3), 240, np.uint8)
    cv2.putText(img, "TOTAL FACTURA", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.line(img, (10, 84), (510, 84), (20, 20, 20), 2)         # subrayado largo, bajo el glifo
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    ln = Linea("TOTAL FACTURA", (28.0, 40.0, 300.0, 80.0), 0.95,
               [Palabra("TOTAL", (28.0, 40.0, 130.0, 80.0), 0.95), Palabra("FACTURA", (140.0, 40.0, 300.0, 80.0), 0.95)])
    pag = Pagina(0, 520, 140, [ln], Transformacion(), diagnostico={"dpi_efectivo": 100.0})
    pv = V.construir(img, pag, modo="mixto", ibp=1)
    assert len(pv.calco.contornos) >= 1
    anchos = [np.ptp(c.reshape(-1, 2)[:, 0]) for c in pv.calco.contornos]
    assert max(anchos) > 400                                    # la regla larga sigue calcada


def test_texto_en_negativo_no_se_tipografia_en_mixto():
    img = np.full((120, 520, 3), 240, np.uint8)
    cv2.rectangle(img, (10, 10), (500, 100), (110, 40, 20), -1)
    cv2.putText(img, "BLANCO SOBRE AZUL", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    ln = Linea("BLANCO SOBRE AZUL", (28.0, 36.0, 480.0, 80.0), 0.95, [])
    pag = Pagina(0, 520, 120, [ln], Transformacion(), diagnostico={"dpi_efectivo": 100.0})
    pv = V.construir(img, pag, modo="mixto", ibp=1)
    assert not pv.textos                      # el texto sigue en el calco (como huecos del fondo)


def test_relleno_pura_normaliza_la_tinta_y_el_papel():
    doc, imgs = _doc()
    pv = V.construir(imgs[0], doc.paginas[0], modo="calco", relleno="pura", ibp=1)
    assert pv.papel == (255, 255, 255)
    assert {g[0] for g in pv.grupos} == {(18, 18, 18)}
    pv2 = V.construir(imgs[0], doc.paginas[0], modo="calco", relleno="medido", ibp=1)
    assert pv2.papel != (255, 255, 255)


def test_varias_paginas_un_archivo_por_pagina(tmp_path):
    doc, imgs = _doc()
    doc.paginas.append(Pagina(indice=1, ancho=520, alto=220, lineas=[], transformacion=Transformacion(),
                              diagnostico={"dpi_efectivo": 100.0}))
    imgs[1] = imgs[0].copy()
    rutas = svg(doc, tmp_path / "doc.svg", imgs, modo="calco", ibp=1)
    assert [r.name for r in rutas] == ["doc_p001.svg", "doc_p002.svg"]
    assert all(r.exists() for r in rutas)


def test_pagina_sin_imagen_sale_en_blanco(tmp_path):
    doc, imgs = _doc()
    rutas = svg(doc, tmp_path / "a.svg", {99: imgs[0]}, modo="calco")
    assert ET.parse(rutas[0]).getroot().tag == NS + "svg"


def test_svg_sin_imagenes_es_un_error_claro(tmp_path):
    doc, _ = _doc()
    with pytest.raises(ValueError, match="imágenes"):
        svg(doc, tmp_path / "a.svg", None)


def test_modo_y_relleno_invalidos_fallan():
    doc, imgs = _doc()
    with pytest.raises(ValueError, match="modo"):
        V.construir(imgs[0], doc.paginas[0], modo="raro")
    with pytest.raises(ValueError, match="relleno"):
        V.construir(imgs[0], doc.paginas[0], relleno="raro")


def test_numeros_del_svg_son_decimales_cortos():
    from legereocr.salidas.svg import _cent, _num
    assert [_cent(v) for v in (0, 5, -5, 100, 150, 1234, -250)] == ["0", "0.05", "-0.05", "1", "1.5", "12.34", "-2.5"]
    assert _num(3.14159) == "3.14"
    with pytest.raises(ValueError):
        _num(float("nan"))


# ---------------------------------------------------------------- niveles papel/tinta y preparación

@pytest.mark.parametrize("niveles", _calco.NIVELES)
def test_niveles_dan_un_campo_valido(niveles):
    doc, imgs = _doc(("HOLA MUNDO", "SEGUNDA LINEA"), sombra=True)
    cov, _papel, _tinta = _calco.campo_cobertura(imgs[0], niveles, doc.paginas[0].lineas)
    assert cov.shape == imgs[0].shape[:2] and np.isfinite(cov).all()
    x0, y0, x1, y1 = [int(v) for v in doc.paginas[0].lineas[0].caja]
    assert float(np.percentile(cov[y0:y1, x0:x1], 98)) > 0.6          # la tinta de la línea se ve como tinta
    assert float(np.median(cov[:20, :200])) < 0.15                    # y el papel como papel


def test_niveles_por_linea_igualan_una_sombra_que_global_no():
    doc, imgs = _doc(("HOLA MUNDO",), sombra=True, caja=False)
    x0, y0, x1, y1 = [int(v) for v in doc.paginas[0].lineas[0].caja]

    def desbalance(modo):
        cov = _calco.campo_cobertura(imgs[0], modo, doc.paginas[0].lineas)[0]
        mid = (x0 + x1) // 2
        return abs(float(np.percentile(cov[y0:y1, x0:mid], 95)) - float(np.percentile(cov[y0:y1, mid:x1], 95)))
    assert desbalance("mapa_linea") <= desbalance("global") + 0.05


def test_niveles_desconocido_falla():
    doc, imgs = _doc()
    with pytest.raises(ValueError, match="niveles"):
        _calco.campo_cobertura(imgs[0], "raro")


def test_pre_gancho_callable_y_tamano():
    doc, imgs = _doc()
    llamado = []

    def identidad(im):
        llamado.append(im.shape)
        return im
    V.construir(imgs[0], doc.paginas[0], modo="calco", pre=identidad, ibp=1)
    assert llamado == [imgs[0].shape]
    with pytest.raises(ValueError, match="mismo tamaño"):
        V.construir(imgs[0], doc.paginas[0], modo="calco", pre=lambda im: im[:50], ibp=1)


@pytest.mark.parametrize("pre", ["niveles", "rescate:niv_g07", "ninguna", "legere"])
def test_pre_con_nombre(pre):
    doc, imgs = _doc(sombra=True)
    pv = V.construir(imgs[0], doc.paginas[0], modo="calco", pre=pre, ibp=1)
    assert pv.calco.n_curvas > 10


def test_pre_desconocido_falla():
    doc, imgs = _doc()
    with pytest.raises(ValueError, match="pre"):
        V.construir(imgs[0], doc.paginas[0], pre="magia", ibp=1)
    with pytest.raises(ValueError, match="receta"):
        V.construir(imgs[0], doc.paginas[0], pre="rescate:no_existe", ibp=1)


def test_calibrar_nivel_acerca_el_borde_al_original_tras_una_curva_no_lineal():
    doc, imgs = _doc()

    def gamma(im):
        return (255.0 * (im / 255.0) ** 0.5).astype(np.uint8)       # curva no lineal: engorda la tinta aparente
    tinta = {}
    for cal in (False, True):
        pv = V.construir(imgs[0], doc.paginas[0], modo="calco", pre=gamma, calibrar_nivel=cal, ibp=1)
        tinta[cal] = int(_raster_calco(pv.calco, 220, 520).sum())
    base = int(_raster_calco(V.construir(imgs[0], doc.paginas[0], modo="calco", ibp=1).calco, 220, 520).sum())
    assert abs(tinta[True] - base) < abs(tinta[False] - base)


def test_escala_de_captura_no_infla_las_curvas():
    doc, imgs = _doc(("HOLA MUNDO",), caja=False)
    grande = cv2.resize(imgs[0], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    a = _calco.trazar(cv2.cvtColor(imgs[0], cv2.COLOR_BGR2GRAY), ibp=0, tope=SIN_TOPES)
    b = _calco.trazar(cv2.cvtColor(grande, cv2.COLOR_BGR2GRAY), ibp=0, tope=SIN_TOPES, escala=3.0)
    assert b.n_curvas < 2.0 * a.n_curvas
