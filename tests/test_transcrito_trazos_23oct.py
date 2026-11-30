"""PDF transcrito: recortes de «trazos a mano» y ancho de la línea (revisión visual del 23-oct).

Sintético: la sombra de una foto no es firma, el recorte de unas casillas no repite el texto escrito y la
caja del detector inflada por tinta no leída no estira el texto.
"""
from __future__ import annotations

import importlib

import numpy as np
import pypdfium2 as pdfium

from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

pt = importlib.import_module("legereocr.salidas.pdf_transcrito")


def _hoja(fondo=245):
    return np.full((2200, 1700, 3), fondo, np.uint8)


def test_borde_de_sombra_no_es_firma_y_la_tinta_si(monkeypatch):
    import cv2

    sombra = _hoja()
    cv2.ellipse(sombra, (800, 600), (200, 80), 0, 0, 360, (200, 200, 200), -1)
    monkeypatch.setattr(pt, "_TRAZO_CONTRASTE_MIN", -1.0)
    assert len(pt._detectar_trazos_a_mano(sombra, [], [], [])) == 1      # sin el contraste pasaba por firma
    monkeypatch.undo()
    assert pt._detectar_trazos_a_mano(sombra, [], [], []) == []

    firma = _hoja()
    pts = np.array([[600, 650], [680, 560], [740, 660], [820, 570], [900, 640], [980, 590]], np.int32)
    cv2.polylines(firma, [pts], False, (40, 20, 20), 5)
    assert len(pt._detectar_trazos_a_mano(firma, [], [], [])) == 1


def _linea(texto, palabras):
    cajas = [c for _, c in palabras]
    caja = (min(c[0] for c in cajas), min(c[1] for c in cajas), max(c[2] for c in cajas), max(c[3] for c in cajas))
    return Linea(texto=texto, caja=caja, confianza=0.97,
                 palabras=[Palabra(texto=t, caja=c, confianza=0.97) for t, c in palabras])


def test_recorte_de_casillas_borra_las_letras_que_se_escriben():
    img = _hoja(255)
    img[100:140, 100:300] = 0                       # letras de «COPIA SIMPLE», que se escriben como texto
    img[100:140, 330:370] = 0                       # la casilla, que solo vive en el recorte
    ln = _linea("COPIA SIMPLE", [("COPIA", (100, 100, 190, 140)), ("SIMPLE", (200, 100, 300, 140))])
    trazo = type("_T", (), {"caja": (250.0, 95.0, 375.0, 145.0)})()
    limpia = pt._sin_texto_escrito(img, [trazo], [ln], [trazo])
    assert limpia[120, 280].min() == 255            # la cola de «SIMPLE» dentro del recorte: borrada
    assert limpia[120, 350].max() == 0              # la casilla queda
    assert limpia[120, 150].max() == 0              # fuera del recorte no se toca
    assert img[120, 280].max() == 0                 # la imagen original sigue intacta

    adentro = type("_T", (), {"caja": (90.0, 90.0, 320.0, 150.0)})()
    intacta = pt._sin_texto_escrito(img, [adentro], [ln], [adentro])
    assert intacta[120, 280].max() == 0             # línea con centro en el recorte: no se escribe, no se borra


def test_caja_inflada_por_tinta_no_leida_no_estira_el_texto(tmp_path):
    """El detector incluyó la casilla «☐» en la caja de la línea: el texto debe acabar donde acaba su
    última palabra, no estirarse hasta la casilla."""
    pals = [("COPIA", (332, 830, 443, 885)), ("SIMPLE", (460, 830, 597, 885))]
    ln = _linea("COPIA SIMPLE", pals)
    ln.caja = (332, 830, 675, 885)
    cuerpo = [_linea(f"renglon de cuerpo numero {i} con varias palabras",
                     [(f"palabra{j}", (300 + 160 * j, 1000 + 60 * i, 440 + 160 * j, 1040 + 60 * i)) for j in range(6)])
              for i in range(6)]
    pagina = Pagina(indice=0, ancho=1700, alto=2200, lineas=[ln] + cuerpo, transformacion=Transformacion(),
                    diagnostico={"dpi_efectivo": 200.0}, bloques=[])
    salida = tmp_path / "t.pdf"
    pt.pdf_transcrito(Documento(paginas=[pagina], ruta="x", version_pipeline="test"), salida)
    pdf = pdfium.PdfDocument(str(salida))
    try:
        tp = pdf[0].get_textpage()
        texto = tp.get_text_range()
        i = texto.index("SIMPLE") + len("SIMPLE") - 1
        fin_pt = tp.get_charbox(i)[2]
    finally:
        pdf.close()
    esc = pt._factor_pt(pagina)
    assert fin_pt < 620 * esc                       # la palabra acaba en 597 px; la casilla empieza en ~640
