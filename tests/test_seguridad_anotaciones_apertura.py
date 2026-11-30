"""PDF hostiles de la tercera revisión de la ingesta (20-oct-2026): anotaciones y aperturas de pdfium.

- Un /Annots compartido de cientos de miles de referencias: QPDF (``getAllPages``) y la medición
  las recorrían en cada página y pdfium dibujaba cada una (16 s por página, GB de RAM).
- pdfium reabría el documento por cada página de OCR: un /Resources compartido enorme o un flujo
  de objetos inflable se volvía a analizar cada vez. Ahora, una apertura por ventana, en memoria.

Sin modelos: PDF sintéticos con pikepdf; el contrato sintético es 202600000926.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
import zlib

import numpy as np
import pikepdf
import pytest
from pikepdf import Array, Dictionary, Name

from legereocr.ingesta import pdf

RECT = b"0.2 g 72 72 300 400 re f\n"


@pytest.fixture(autouse=True)
def _medidas_limpias():
    pdf._MEDIDAS_FUERA_DE_PDFIUM.clear()
    yield
    pdf._MEDIDAS_FUERA_DE_PDFIUM.clear()


def _pdf_anotaciones(ruta, referencias: int, paginas: int = 4):
    """Todas las páginas comparten un /Annots con ``referencias`` a la MISMA anotación (un cuadro azul)."""
    with pikepdf.new() as doc:
        ap = doc.make_stream(b"0 0 1 rg 0 0 40 40 re f")
        ap.Type, ap.Subtype, ap.BBox = Name.XObject, Name.Form, Array([0, 0, 40, 40])
        anotacion = doc.make_indirect(Dictionary(Type=Name.Annot, Subtype=Name.Square,
                                                 Rect=Array([400, 600, 440, 640]), AP=Dictionary(N=ap)))
        compartido = doc.make_indirect(Array([anotacion] * referencias))
        for _ in range(paginas):
            doc.add_blank_page(page_size=(612, 792))
        for pagina in doc.pages:
            pagina.obj.Contents = doc.make_stream(RECT)
            pagina.obj.Annots = compartido
        doc.save(ruta)
    return ruta


def _azul(imagen) -> int:
    """Píxeles del cuadro azul de la anotación (BGR)."""
    return int(((imagen[..., 0] > 200) & (imagen[..., 1] < 60) & (imagen[..., 2] < 60)).sum())


# ----------------------------------------------------------------------------------- anotaciones

def test_anotaciones_bajo_el_tope_se_dibujan(tmp_path):
    ruta = _pdf_anotaciones(tmp_path / "pocas.pdf", referencias=3)
    paginas = list(pdf.iterar_paginas_pdf(ruta))
    assert all(_azul(p.imagen) > 1000 for p in paginas)          # control: la anotación se ve
    assert pdf._medidas_documento(ruta, 0).sin_anotaciones == set()


def test_anotaciones_sobre_el_tope_se_ignoran(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(pdf, "_MAX_ANOTACIONES_PAGINA", 50)
    ruta = _pdf_anotaciones(tmp_path / "muchas.pdf", referencias=200)
    with caplog.at_level(logging.WARNING, logger=pdf.__name__):
        paginas = list(pdf.iterar_paginas_pdf(ruta))
    assert len(paginas) == 4
    for p in paginas:                         # la página sigue (a OCR), sin las anotaciones
        assert p.imagen is not None and _azul(p.imagen) == 0
        assert p.imagen[100:2000:50, 100:1200:50].min() < 128      # el contenido sí se dibuja
    assert pdf._medidas_documento(ruta, 0).sin_anotaciones == {0, 1, 2, 3}
    assert sum("anotaciones desmesuradas" in r.getMessage() for r in caplog.records) == 1


def test_anotaciones_agotan_el_presupuesto_del_documento(tmp_path, monkeypatch):
    """40 referencias por página caben en una página (40 KiB) pero no en el documento (tope 64 KiB)."""
    monkeypatch.setenv("LEGERE_MAX_CONTENIDO_PAGINA", str(64 * 1024))
    monkeypatch.setenv("LEGERE_MAX_RAZON_CONTENIDO", "1")
    ruta = _pdf_anotaciones(tmp_path / "doc.pdf", referencias=40)
    paginas = list(pdf.iterar_paginas_pdf(ruta))
    assert [_azul(p.imagen) > 1000 for p in paginas] == [True, False, False, False]
    assert pdf._medidas_documento(ruta, 0).sin_anotaciones == {1, 2, 3}


def test_annots_compartido_de_cien_mil_referencias_acotado(tmp_path, monkeypatch):
    """Antes: QPDF tardaba ~27 s solo en abrir (``getAllPages``) y pdfium ~5 s por página dibujándolas."""
    ruta = _pdf_anotaciones(tmp_path / "hostil.pdf", referencias=100_000, paginas=8)
    dibujadas = []
    original = pdf.dibujar_anotaciones
    monkeypatch.setattr(pdf, "dibujar_anotaciones", lambda *a: dibujadas.append(original(*a)) or dibujadas[-1])
    t0 = time.monotonic()
    paginas = list(pdf.iterar_paginas_pdf(ruta))
    duracion = time.monotonic() - t0
    assert len(paginas) == 8 and all(p.imagen is not None for p in paginas)
    assert dibujadas == [False] * 8
    assert duracion < 20, f"{duracion:.1f} s"


def test_qpdf_no_recorre_el_arbol_con_getallpages(tmp_path, monkeypatch):
    """La medición enumera las páginas sin ``pdf.pages`` (que analiza las anotaciones de todo el documento)."""
    ruta = _pdf_anotaciones(tmp_path / "a.pdf", referencias=3, paginas=3)
    abiertos = []
    original = pikepdf.open

    def abrir(*args, **kwargs):
        abiertos.append(kwargs.get("inherit_page_attributes", True))
        return original(*args, **kwargs)

    monkeypatch.setattr(pikepdf, "open", abrir)
    list(pdf.iterar_paginas_pdf(ruta))
    assert abiertos and not any(abiertos)


def test_paginas_qpdf_en_el_orden_de_pdfium_y_sin_ciclos(tmp_path):
    with pikepdf.new() as doc:
        for k in range(5):
            doc.add_blank_page(page_size=(100 + k, 100))
        raiz = doc.Root.Pages
        intermedio = doc.make_indirect(Dictionary(Type=Name.Pages, Count=2, Parent=raiz,
                                                  Kids=Array([raiz.Kids[1], raiz.Kids[2]])))
        intermedio.Kids.append(intermedio)                     # ciclo: se visita una vez
        raiz.Kids = Array([raiz.Kids[0], intermedio, raiz.Kids[3], raiz.Kids[4]])
        doc.save(tmp_path / "arbol.pdf")
    with pikepdf.open(tmp_path / "arbol.pdf", inherit_page_attributes=False) as doc:
        anchos = [float(p.MediaBox[2]) for p in pdf._paginas_qpdf(doc, 100)]
    assert anchos == [100, 101, 102, 103, 104]


# ---------------------------------------------------------------- una apertura de pdfium por ventana

def _pdf_recursos_compartidos(ruta, fuentes: int, paginas: int):
    """Páginas a OCR (sin texto) que comparten un /Resources con muchas fuentes directas."""
    with pikepdf.new() as doc:
        recursos = doc.make_indirect(Dictionary(Font=Dictionary({
            f"/F{k}": Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)
            for k in range(fuentes)})))
        for _ in range(paginas):
            doc.add_blank_page(page_size=(612, 792))
        for k, pagina in enumerate(doc.pages):
            pagina.obj.Contents = doc.make_stream(b"0.2 g 72 %d 300 200 re f\n" % (100 + 10 * k))
            pagina.obj.Resources = recursos
        doc.save(ruta)
    return ruta


@pytest.fixture
def ventana(monkeypatch):
    """La compuerta dice «reabrir es caro»: ventana de 32 páginas con la copia en memoria."""
    monkeypatch.setattr(pdf, "_reabrir_es_caro", lambda *a: True)


def _contar_aperturas(monkeypatch):
    aperturas = []
    original = pdf._abrir
    monkeypatch.setattr(pdf, "_abrir", lambda *a, **k: aperturas.append(a[2:] or k) or original(*a, **k))
    return aperturas


def test_recursos_compartidos_una_apertura_y_bitmaps_identicos(tmp_path, monkeypatch):
    ruta = _pdf_recursos_compartidos(tmp_path / "r.pdf", fuentes=20_000, paginas=6)
    aperturas = _contar_aperturas(monkeypatch)
    paginas = list(pdf.iterar_paginas_pdf(ruta))
    assert len(aperturas) == 1 + 1                  # validación + UNA para las 6 páginas de OCR (antes 1 + 6)
    assert pdf._DOCS_ITERADORES == {} and pdf._POR_CERRAR == []
    for p in paginas:                               # idénticos al render reabriendo por ruta
        aparte = pdf._renderizar_por_ruta(str(ruta), p.indice, pdf._calcular_zoom(0, 612, 792)[0])
        assert np.array_equal(p.imagen, aparte)


def test_documento_barato_reabre_por_lote_sin_retener_copia(tmp_path, monkeypatch):
    """Compuerta: sin nada caro medido, cada lote reabre por archivo (sin el +0.2 GB de la ventana)."""
    ruta = _pdf_recursos_compartidos(tmp_path / "b.pdf", fuentes=1, paginas=5)
    aperturas = _contar_aperturas(monkeypatch)
    generador = pdf.iterar_paginas_pdf(ruta, dpi=30)
    next(generador)
    assert pdf._DOCS_ITERADORES == {}               # nada abierto ni copiado entre un yield y el siguiente
    assert len(list(generador)) == 4
    assert len(aperturas) == 1 + 5 and all(a == (None,) or not a for a in aperturas[1:])


def test_ventana_reabre_cada_32_paginas(tmp_path, monkeypatch, ventana):
    ruta = _pdf_recursos_compartidos(tmp_path / "v.pdf", fuentes=1, paginas=40)
    aperturas = _contar_aperturas(monkeypatch)
    assert len(list(pdf.iterar_paginas_pdf(ruta, dpi=30))) == 40
    assert len(aperturas) == 1 + 2


def test_objstm_inflable_se_infla_una_vez_por_ventana(tmp_path, monkeypatch):
    """Catálogo, árbol y páginas dentro de un flujo de objetos con 32 MB de relleno (Flate: ~32 KB)."""
    n = 6
    objetos = {1: b"<< /Type /Catalog /Pages 2 0 R >>",
               2: b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % (3 + k) for k in range(n)) + b"] /Count 6 >>"}
    for k in range(n):
        objetos[3 + k] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 9 0 R >>"
    cabecera, cuerpo = [], b""
    for num, datos in objetos.items():
        cabecera.append(b"%d %d" % (num, len(cuerpo)))
        cuerpo += datos + b"\n"
    cab = b" ".join(cabecera) + b"\n"
    comprimido = zlib.compress(cab + cuerpo + b" " * (32 << 20), 9)
    salida = bytearray(b"%PDF-1.7\n")
    desplazamientos = {9: len(salida)}
    salida += b"9 0 obj\n<< /Length %d >>\nstream\n%s\nendstream\nendobj\n" % (len(RECT), RECT)
    desplazamientos[10] = len(salida)
    salida += (b"10 0 obj\n<< /Type /ObjStm /N %d /First %d /Filter /FlateDecode /Length %d >>\nstream\n"
               % (len(objetos), len(cab), len(comprimido)) + comprimido + b"\nendstream\nendobj\n")
    desplazamientos[11] = len(salida)
    filas = [b"\x00\x00\x00\x00\xff\xff"]
    for num in range(1, 12):
        filas.append(b"\x02" + (10).to_bytes(4, "big") + bytes([num - 1]) if num in objetos
                     else b"\x01" + desplazamientos[num].to_bytes(4, "big") + b"\x00")
    xref = b"".join(filas)
    salida += (b"11 0 obj\n<< /Type /XRef /Size 12 /W [1 4 1] /Root 1 0 R /Length %d >>\nstream\n" % len(xref)
               + xref + b"\nendstream\nendobj\nstartxref\n%d\n%%%%EOF\n" % desplazamientos[11])
    ruta = tmp_path / "objstm.pdf"
    ruta.write_bytes(bytes(salida))
    aperturas = _contar_aperturas(monkeypatch)
    paginas = list(pdf.iterar_paginas_pdf(ruta))
    assert len(paginas) == n and all(p.imagen is not None for p in paginas)
    assert len(aperturas) == 1 + 1                  # antes: 1 + 6 inflados de 32 MB


# ------------------------------------------------------ ciclo de vida del documento de la sesión

def test_abandonado_en_ciclo_con_el_candado_tomado_se_cierra_despues(tmp_path, ventana):
    ruta = _pdf_recursos_compartidos(tmp_path / "c.pdf", fuentes=1, paginas=4)
    generador = pdf.iterar_paginas_pdf(ruta)
    next(generador)
    assert len(pdf._DOCS_ITERADORES) == 1
    ciclo = [generador]
    ciclo.append(ciclo)
    del generador, ciclo
    with pdf._BLOQUEO_PDFIUM:                       # el gc lo finaliza en este hilo, con el candado tomado
        gc.collect()
        assert pdf._DOCS_ITERADORES == {} and len(pdf._POR_CERRAR) == 1
    os.remove(ruta)                                 # en memoria: el archivo no quedó abierto
    with pdf._BLOQUEO_PDFIUM:
        pdf._cerrar_pendientes()
    assert pdf._POR_CERRAR == []


def test_cerrar_con_el_candado_en_otro_hilo_no_espera_y_difiere(tmp_path, ventana):
    ruta = _pdf_recursos_compartidos(tmp_path / "h.pdf", fuentes=1, paginas=4)
    generador = pdf.iterar_paginas_pdf(ruta)
    next(generador)
    tomado, soltar = threading.Event(), threading.Event()

    def otro_hilo():
        with pdf._BLOQUEO_PDFIUM:
            tomado.set()
            soltar.wait(5)

    hilo = threading.Thread(target=otro_hilo, daemon=True)
    hilo.start()
    tomado.wait(5)
    t0 = time.monotonic()
    generador.close()
    duracion = time.monotonic() - t0
    soltar.set()
    hilo.join(5)
    assert duracion < 1.0
    assert pdf._DOCS_ITERADORES == {} and len(pdf._POR_CERRAR) == 1
    list(pdf.iterar_paginas_pdf(ruta))              # la siguiente entrada a pdfium lo cierra
    assert pdf._POR_CERRAR == [] and pdf._DOCS_ITERADORES == {}


def test_cerrar_sin_contencion_cierra_en_el_acto(tmp_path, ventana):
    ruta = _pdf_recursos_compartidos(tmp_path / "s.pdf", fuentes=1, paginas=4)
    generador = pdf.iterar_paginas_pdf(ruta)
    next(generador)
    generador.close()
    assert pdf._DOCS_ITERADORES == {} and pdf._POR_CERRAR == []


def test_error_del_consumidor_cierra_el_documento(tmp_path, ventana):
    ruta = _pdf_recursos_compartidos(tmp_path / "e.pdf", fuentes=1, paginas=4)
    generador = pdf.iterar_paginas_pdf(ruta)
    next(generador)
    with pytest.raises(ValueError):
        generador.throw(ValueError("fallo del consumidor"))
    assert pdf._DOCS_ITERADORES == {} and pdf._POR_CERRAR == []


def test_archivo_grande_vuelve_a_abrir_por_lote_sin_retener_el_archivo(tmp_path, ventana, monkeypatch):
    monkeypatch.setattr(pdf, "_MAX_BYTES_EN_MEMORIA", 100)
    ruta = _pdf_recursos_compartidos(tmp_path / "g.pdf", fuentes=1, paginas=3)
    aperturas = _contar_aperturas(monkeypatch)
    generador = pdf.iterar_paginas_pdf(ruta)
    next(generador)
    assert pdf._DOCS_ITERADORES == {}               # por ruta: no cruza el yield
    assert len(list(generador)) == 2
    assert len(aperturas) == 1 + 3
