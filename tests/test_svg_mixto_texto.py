"""Texto del SVG/PDF vectorial ``mixto``: mismo tamaño por renglón que el transcrito, geometría del SVG igual a la
del PDF, colas de palabras des-guionadas en páginas nativas y render de la página nativa. Todo sintético, sin modelos."""
from __future__ import annotations

import re

import cv2
import numpy as np
import pikepdf

from legereocr.salidas import _vectorial as V
from legereocr.salidas.pdf_vectorial import pdf_vectorial
from legereocr.salidas.svg import svg
from legereocr.salidas.pdf_transcrito import _ops_texto
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

TEXTOS = ["El cuerpo del documento sale de un solo tamano", "de letra aunque las cajas del detector",
          "midan distinto por el unclip de cada renglon", "y por los ascendentes de cada una de ellas"]


def _doc(origen="ocr", alturas=(34, 40, 36, 42)):
    img = np.full((420, 900, 3), 240, np.uint8)
    lineas = []
    for i, (t, h) in enumerate(zip(TEXTOS, alturas)):
        y1 = 60 + 90 * i + h // 2
        y0 = y1 - h
        n = len(t.split())
        pals, x = [], 40.0
        for p in t.split():
            w = 17.0 * len(p)
            pals.append(Palabra(texto=p, caja=(x, float(y0), x + w, float(y1)), confianza=0.95))
            x += w + 14
        cv2.putText(img, t, (40, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
        lineas.append(Linea(texto=t, caja=(40.0, float(y0), x - 14, float(y1)), confianza=0.95, palabras=pals, orden=i))
    pag = Pagina(indice=0, ancho=900, alto=420, lineas=lineas, transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 100.0}, origen_texto=origen)
    return Documento(paginas=[pag], ruta="sintetico", version_pipeline="test"), {0: img}


def _tamanos_svg(ruta):
    xml = ruta.read_text(encoding="utf-8")
    return [float(m) for m in re.findall(r'<text y="[-\d.]+" font-size="([-\d.]+)"', xml)]


def test_el_cuerpo_sale_de_un_solo_tamano_en_svg_y_pdf(tmp_path):
    doc, imgs = _doc()
    [ruta] = svg(doc, tmp_path / "a.svg", imgs, modo="mixto")
    tams = _tamanos_svg(ruta)
    assert len(tams) == 4 and max(tams) - min(tams) < 0.06      # con las cajas, la altura daba 34..42 px
    pdf_vectorial(doc, tmp_path / "a.pdf", imgs, modo="mixto")
    with pikepdf.open(tmp_path / "a.pdf") as pdf:
        flujo = pdf.pages[0].Contents.read_bytes().decode("latin-1")
    tf = set(re.findall(r"/F1 ([\d.]+) Tf", flujo))
    assert len(tf) == 1


def test_la_geometria_del_svg_es_la_de_ops_texto():
    doc, _ = _doc()
    esc = 0.72
    for ln in doc.paginas[0].lineas:
        tam = 11.0
        ops = _ops_texto(ln, doc.paginas[0], esc, 400.0, tam_base=tam, negrita=False).decode("latin-1")
        pdf = [(float(tz), float(x)) for tz, x in re.findall(r"([\d.]+) Tz ([\d.]+) [\d.]+ Td", ops)]
        mio = V.disponer_palabras(ln, tam, esc, False)
        assert len(pdf) == len(mio)
        for (tz, x), (_t, bx, _a) in zip(pdf, mio):
            assert abs(x - bx * esc) < 0.01


def test_mixto_marca_negrita_solo_si_se_confirma(tmp_path):
    doc, imgs = _doc()
    [ruta] = svg(doc, tmp_path / "b.svg", imgs, modo="mixto")
    assert "font-weight" not in ruta.read_text(encoding="utf-8")


def test_colas_de_guion_cubren_el_hueco_a_la_izquierda_solo_en_el_tope():
    def ln(x0, y0, x1, y1):
        return Linea(texto="palabra", caja=(x0, y0, x1, y1), confianza=1.0, palabras=[])
    lineas = [ln(100, 100, 600, 130), ln(220, 140, 600, 170), ln(100, 180, 600, 210), ln(500, 220, 600, 250)]
    m = V.colas_de_guion(lineas, (300, 700))
    assert m[155, 150] and not m[155, 90]            # el hueco 100..220 del segundo renglón
    assert not m[115, 150]                           # un renglón que empieza en el borde no tiene cola
    assert m[235, 450] and not m[235, 200]           # hueco enorme (400 px): solo hasta el tope de caracteres


def test_pagina_nativa_borra_la_cola_y_la_ocr_no():
    n = {}
    for origen in ("nativo", "ocr"):
        doc, imgs = _doc(origen)
        pag = doc.paginas[0]
        ln = pag.lineas[1]
        cv2.rectangle(imgs[0], (45, int(ln.caja[1]) + 8), (120, int(ln.caja[3]) - 8), (20, 20, 20), -1)   # la cola
        ln.palabras[0].caja = (150.0, ln.caja[1], 150.0 + 17 * len(ln.palabras[0].texto), ln.caja[3])
        ln.caja = (150.0, ln.caja[1], ln.caja[2], ln.caja[3])
        pv = V.construir(imgs[0], pag, modo="mixto")
        n[origen] = len(pv.calco.contornos)
    assert n["nativo"] < n["ocr"]          # en la nativa la cola no se calca; en la OCR (texto que falta) se conserva


def test_svg_pide_el_render_de_las_paginas_nativas(monkeypatch, tmp_path):
    """Sin ``imagen_nativas`` una página de PDF nativo no traía imagen y salía en blanco (nada que calcar)."""
    from legereocr import api
    pedido = {}

    def falso(self, ruta, password, hotwords, con_figuras, imagen_nativas=False, siempre_imagen=False):
        pedido["nativas"] = imagen_nativas
        raise RuntimeError("corte")

    monkeypatch.setattr(api.Legere, "_doc_e_imagenes", falso)
    lg = api.Legere.__new__(api.Legere)
    try:
        lg.svg(tmp_path / "x.png", tmp_path / "y.svg", modo="mixto")
    except RuntimeError:
        pass
    assert pedido.get("nativas") is True


def test_reponer_colas_parte_la_palabra_des_guionada_en_sus_dos_renglones():
    def palabra(t, x0, x1, y0, y1):
        return Palabra(texto=t, caja=(x0, y0, x1, y1), confianza=1.0)
    # renglón A: «aaa bbb ccc ... conversaciones,» con la última acortada a «con-»; B empieza tras el hueco de la cola
    a_pal = [palabra("uno", 100, 140, 100, 130), palabra("dos", 150, 190, 100, 130), palabra("tres", 200, 250, 100, 130),
             palabra("cuatro", 260, 330, 100, 130), palabra("conversaciones,", 340, 380, 100, 130)]
    b_pal = [palabra("siete", 200, 250, 140, 170), palabra("ocho", 260, 310, 140, 170)]
    A = Linea(texto="uno dos tres cuatro conversaciones,", caja=(100, 100, 380, 130), confianza=1.0, palabras=a_pal)
    B = Linea(texto="siete ocho", caja=(200, 140, 310, 170), confianza=1.0, palabras=b_pal)
    C = Linea(texto="otra linea de la columna", caja=(100, 180, 400, 210), confianza=1.0,
              palabras=[palabra("otra", 100, 400, 180, 210)])
    nuevas, medida, cabezas = V.reponer_colas([A, B, C])
    na, nb, nc = nuevas
    assert nc is C and na.palabras[-1].texto.endswith("-") and na.palabras[-1].caja == a_pal[-1].caja
    cola = nb.palabras[0]
    assert (na.palabras[-1].texto[:-1] + cola.texto) == "conversaciones,"
    assert cola.caja[0] == 100 and cola.caja[2] <= 200 and nb.caja[0] == 100
    assert medida[id(nb)] is B and len(cabezas) == 1
    assert A.texto.endswith("conversaciones,")          # no muta la entrada
