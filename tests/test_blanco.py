"""Camino rápido de páginas en blanco (``legereocr/blanco.py``, ``LEGERE_BLANCO``). Imágenes y PDF sintéticos, sin modelos."""

from __future__ import annotations

import cv2
import numpy as np
import pikepdf
import pytest

from legereocr import Legere, blanco, ingesta


def _texto(img, *args, **kw):
    """``cv2.putText`` sobre un arreglo flotante (OpenCV 5 solo dibuja sobre uint8): dibuja en uint8 y devuelve a ``img``."""
    u = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    cv2.putText(u, *args, **kw)
    img[...] = u


def _papel(alto=2200, ancho=1700, nivel=245, ruido=0.0, semilla=1):
    g = np.full((alto, ancho), float(nivel), np.float32)
    if ruido:
        g += np.random.default_rng(semilla).normal(0, ruido, g.shape).astype(np.float32)
    return np.clip(g, 0, 255).astype(np.uint8)


def _bgr(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def test_papel_limpio_y_con_ruido_es_blanco():
    assert blanco.pagina_en_blanco(_bgr(_papel()))[0]
    assert blanco.pagina_en_blanco(_bgr(_papel(ruido=1.2)))[0]
    assert blanco.pagina_en_blanco(_papel())[0]                      # también en gris


@pytest.mark.parametrize("contraste", [14, 35, 110])
def test_una_linea_corta_o_un_folio_no_es_blanco(contraste):
    g = _papel().astype(np.float32)
    _texto(g, "Folio 17", (700, 2100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 245 - contraste, 2, cv2.LINE_AA)
    assert not blanco.pagina_en_blanco(_bgr(np.clip(g, 0, 255).astype(np.uint8)))[0]


def test_sello_de_color_y_trazo_de_un_pixel_no_son_blanco():
    img = _bgr(_papel())
    cv2.circle(img, (800, 900), 90, (200, 120, 60), 3, cv2.LINE_AA)           # sello azul tenue
    assert not blanco.pagina_en_blanco(img)[0]
    linea = _bgr(_papel())
    cv2.line(linea, (200, 1000), (900, 1003), (120, 120, 120), 1)             # trazo fino de firma
    assert not blanco.pagina_en_blanco(linea)[0]


def test_pagina_con_texto_sale_por_la_muestra_y_la_blanca_no():
    g = _papel()
    for i in range(30):
        cv2.putText(g, "Linea de texto numero %d del documento" % i, (100, 120 + 65 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, 20, 2, cv2.LINE_AA)
    en_blanco, medida = blanco.pagina_en_blanco(_bgr(g))
    assert not en_blanco and medida == {"tinta_evidente": True}             # sin pagar la medida completa
    assert "celdas" in blanco.pagina_en_blanco(_bgr(_papel(ruido=1.2)))[1]  # la blanca sí se mide entera
    g = _papel().astype(np.float32)
    _texto(g, "Folio 17", (700, 2100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2, cv2.LINE_AA)
    en_blanco, medida = blanco.pagina_en_blanco(_bgr(g.astype(np.uint8)))
    assert not en_blanco and "celdas" in medida                             # una marca suelta la decide la medida completa


def test_fondo_oscuro_con_texto_claro_no_es_blanco():
    g = _papel(nivel=30)
    cv2.putText(g, "TEXTO", (300, 500), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 230, 6, cv2.LINE_AA)
    assert not blanco.pagina_en_blanco(_bgr(g))[0]
    assert not blanco.pagina_en_blanco(_bgr(_papel(nivel=30)))[0]             # decidir no: el papel oscuro sigue su camino


def test_interruptor_apaga_el_camino_rapido(monkeypatch):
    monkeypatch.setenv("LEGERE_BLANCO", "0")
    assert not blanco.activo()
    assert blanco.pagina_en_blanco(_bgr(_papel())) == (False, {})


def _pdf(ruta, paginas_blancas=2, con_texto=False):
    with pikepdf.new() as doc:
        for _ in range(paginas_blancas):
            doc.add_blank_page(page_size=(300, 400))
        if con_texto:
            doc.add_blank_page(page_size=(300, 400))
            pag = doc.pages[-1]
            pag.Contents = doc.make_stream(b"BT /F1 24 Tf 40 300 Td (Hola 202600000926) Tj ET")
            pag.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)))
        doc.save(ruta)
    return ruta


def test_pdf_sin_objetos_no_se_renderiza_y_la_con_texto_si(tmp_path):
    ruta = _pdf(tmp_path / "a.pdf", paginas_blancas=2, con_texto=True)
    crudas = list(ingesta.iterar_paginas(ruta))
    assert [c.sin_objetos is not None for c in crudas] == [True, True, False]
    assert crudas[0]._imagen is None                                    # el render se evitó
    assert crudas[0].sin_objetos == (round(300 * crudas[0].dpi_efectivo / 72), round(400 * crudas[0].dpi_efectivo / 72)) \
        or crudas[0].sin_objetos[0] > 0


def test_pdf_sin_objetos_con_interruptor_se_renderiza(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_BLANCO", "0")
    crudas = list(ingesta.iterar_paginas(_pdf(tmp_path / "b.pdf", 1)))
    assert crudas[0].sin_objetos is None and crudas[0]._imagen is not None


def test_pagina_vacia_sale_sin_cargar_sesiones_ni_tablas(tmp_path, monkeypatch):
    ruta = _pdf(tmp_path / "c.pdf", 2)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "m", workers=1)
    monkeypatch.setattr(ocr, "_asegurar_motores", lambda: None)
    monkeypatch.setattr(ocr, "_precargar_sesiones", lambda: pytest.fail("no debe cargar sesiones"))
    monkeypatch.setattr(ocr, "_pagina_ocr", lambda *a, **k: pytest.fail("no debe pasar por el OCR"))
    try:
        doc = ocr.analizar(ruta)
    finally:
        ocr.cerrar()
    assert len(doc.paginas) == 2
    for p in doc.paginas:
        assert p.diagnostico["en_blanco"] is True and p.diagnostico["en_blanco_motivo"] == "pdf_sin_objetos"
        assert p.lineas == [] and p.ancho > 0 and p.alto > 0
        assert p.calidad["en_blanco"] is True and p.calidad["recomendacion"] == "omitir"


def test_imagen_en_blanco_sale_vacia_y_la_con_tinta_sigue_el_ocr(tmp_path, monkeypatch):
    (tmp_path / "blanca.png").write_bytes(cv2.imencode(".png", _bgr(_papel()))[1].tobytes())
    con = _bgr(_papel())
    cv2.putText(con, "Contrato 202600000926", (200, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 3, cv2.LINE_AA)
    (tmp_path / "tinta.png").write_bytes(cv2.imencode(".png", con)[1].tobytes())
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "m", workers=1)
    vistas = []

    def falso(cruda, base, hotwords=None):
        from legereocr.tipos import Pagina, Transformacion
        vistas.append(cruda.indice)
        return Pagina(indice=cruda.indice, ancho=10, alto=10, lineas=[], transformacion=Transformacion(),
                      diagnostico=dict(base)), None
    monkeypatch.setattr(ocr, "_asegurar_motores", lambda: None)
    monkeypatch.setattr(ocr, "_precargar_sesiones", lambda: None)
    monkeypatch.setattr(ocr, "_pagina_ocr", falso)
    try:
        d_blanca = ocr.analizar(tmp_path / "blanca.png")
        d_con = ocr.analizar(tmp_path / "tinta.png")
    finally:
        ocr.cerrar()
    assert d_blanca.paginas[0].diagnostico["en_blanco"] is True and d_blanca.paginas[0].diagnostico["en_blanco_motivo"] == "sin_tinta"
    assert d_blanca.paginas[0].ancho == 1700 and d_blanca.paginas[0].alto == 2200
    assert "en_blanco" not in d_con.paginas[0].diagnostico and len(vistas) == 1


def _con_mancha(prof, ancho_rel=0.12, ruido=0.0):
    g = _papel(1754, 1240, 255, ruido).astype(np.float32)
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    w = g.shape[1] * ancho_rel
    g -= prof * np.exp(-(((xx - 620) / w) ** 2 + ((yy - 700) / (w * 0.7)) ** 2))
    return _bgr(np.clip(g, 0, 255).astype(np.uint8))


@pytest.mark.parametrize("prof,ruido", [(15, 0.0), (15, 1.5), (35, 0.0)])
def test_mancha_suave_grande_no_es_blanca(prof, ruido):
    """Una mancha suave y grande (logo difuso, foto sin bordes) la absorbe la mediana del fondo local: la ruta completa
    la ve como región y puede leer caracteres de ella, así que NO se descarta."""
    assert not blanco.pagina_en_blanco(_con_mancha(prof, ruido=ruido))[0]


def test_viñeteo_que_toca_el_borde_sigue_en_blanco():
    g = _papel(1754, 1240, 255).astype(np.float32)
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    r = np.hypot((xx - 620) / 620, (yy - 877) / 877)
    g *= 1 - 0.15 * np.clip(r - 0.3, 0, 1) ** 1.5
    assert blanco.pagina_en_blanco(_bgr(np.clip(g + np.random.default_rng(3).normal(0, 1, g.shape), 0, 255).astype(np.uint8)))[0]
