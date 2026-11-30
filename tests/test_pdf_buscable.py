"""Tests del PDF buscable modo fiel: mapeo de coordenadas puro e integración.

Sin modelos ONNX: ``Documento`` sintético construido a mano + PDF origen
sintético de pikepdf (o imágenes PIL). La verdad geométrica de los tests de
``mapear_caja`` se construye con un transformador DIRECTO independiente que
replica el pipeline (render pt→px, rotación horaria, expansión de lienzo del
deskew como ``pre.geometria.rotar_sin_recorte``); los tests de integración
validan que el content stream (Tm/Td/Tz/cm) deja los caracteres exactamente
donde ``mapear_caja`` dice, extrayéndolos con pypdfium2.
"""

import hashlib
import logging
import math
import re

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
import pytest

from legereocr.salidas.pdf_buscable import _num, mapear_caja, pdf_buscable
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

# ------------------------------ constructores --------------------------------


def crear_pdf_origen(ruta, n_paginas=1, tamano=(612.0, 792.0), rotate=None):
    """PDF sintético con un rectángulo negro visible por página."""
    pdf = pikepdf.new()
    for _ in range(n_paginas):
        pagina = pdf.add_blank_page(page_size=tamano)
        pagina.contents_add(pikepdf.Stream(pdf, b"q 0 0 0 rg 100 500 200 100 re f Q"))
        if rotate is not None:
            pagina.obj.Rotate = rotate
    pdf.save(ruta)
    pdf.close()


def hacer_linea(palabras_def, y0, y1):
    """Línea horizontal con palabras [(texto, x0, x1)] compartiendo y0..y1 (px)."""
    palabras = [Palabra(texto=t, caja=(x0, y0, x1, y1), confianza=0.95)
                for t, x0, x1 in palabras_def]
    caja = (min(p.caja[0] for p in palabras), y0,
            max(p.caja[2] for p in palabras), y1)
    return Linea(texto=" ".join(t for t, _, _ in palabras_def), caja=caja,
                 confianza=0.95, palabras=palabras)


def hacer_pagina(lineas, ancho_px, alto_px, dpi=144, ancho_pt=612.0,
                 alto_pt=792.0, rotacion=0, deskew=0.0, indice=0,
                 origen_texto="ocr", diagnostico_extra=None):
    diagnostico = {"dpi_efectivo": dpi, "ancho_pt": ancho_pt, "alto_pt": alto_pt}
    diagnostico.update(diagnostico_extra or {})
    return Pagina(indice=indice, ancho=ancho_px, alto=alto_px, lineas=lineas,
                  transformacion=Transformacion(rotacion=rotacion,
                                                deskew_grados=deskew),
                  origen_texto=origen_texto, diagnostico=diagnostico)


def hacer_documento(paginas, ruta="doc.pdf"):
    return Documento(paginas=paginas, ruta=ruta, version_pipeline="test")


# ------------------- transformador directo (verdad del mapeo) ----------------


def forward_punto(x_pt, y_pt, dpi, ancho_pt, alto_pt, rotacion, deskew):
    """pt PDF (Y arriba) → px de la imagen corregida, replicando el pipeline.

    Devuelve ((x, y), (ancho_corregido, alto_corregido)). La expansión de
    lienzo del deskew replica ``pre.geometria.rotar_sin_recorte`` (ceil).
    """
    f = dpi / 72.0
    x, y = x_pt * f, (alto_pt - y_pt) * f
    wr, hr = ancho_pt * f, alto_pt * f
    if rotacion == 90:
        x, y, w0, h0 = hr - y, x, hr, wr
    elif rotacion == 180:
        x, y, w0, h0 = wr - x, hr - y, wr, hr
    elif rotacion == 270:
        x, y, w0, h0 = y, wr - x, hr, wr
    else:
        w0, h0 = wr, hr
    if deskew:
        rad = math.radians(deskew)
        c, s = math.cos(rad), math.sin(rad)
        w1 = math.ceil(h0 * abs(s) + w0 * abs(c))
        h1 = math.ceil(h0 * abs(c) + w0 * abs(s))
        dx, dy = x - w0 / 2.0, y - h0 / 2.0
        x = c * dx + s * dy + w1 / 2.0
        y = -s * dx + c * dy + h1 / 2.0
    else:
        w1, h1 = round(w0), round(h0)
    return (x, y), (int(w1), int(h1))


def forward_caja(rect_pt, dpi, ancho_pt, alto_pt, rotacion, deskew):
    """Envolvente px de las 4 esquinas de un rect pt mapeadas hacia delante."""
    x0, y0, x1, y1 = rect_pt
    puntos = []
    for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        (x, y), dims = forward_punto(px, py, dpi, ancho_pt, alto_pt, rotacion, deskew)
        puntos.append((x, y))
    xs, ys = [p[0] for p in puntos], [p[1] for p in puntos]
    return (min(xs), min(ys), max(xs), max(ys)), dims


# ------------------------------ extracción pdfium ----------------------------


def extraer_pagina(ruta, indice=0):
    """(texto por carácter, cajas loose (l,b,r,t)) de una página con pypdfium2."""
    doc = pdfium.PdfDocument(str(ruta))
    try:
        textpage = doc[indice].get_textpage()
        n = textpage.count_chars()
        texto = "".join(chr(pdfium_raw.FPDFText_GetUnicode(textpage, i))
                        for i in range(n))
        cajas = [textpage.get_charbox(i, loose=True) for i in range(n)]
        return texto, cajas
    finally:
        doc.close()


def envolvente_palabra(texto, cajas, palabra):
    """Envolvente (x0,y0,x1,y1) de los caracteres de la primera ocurrencia."""
    i = texto.index(palabra)
    grupo = cajas[i:i + len(palabra)]
    return (min(c[0] for c in grupo), min(c[1] for c in grupo),
            max(c[2] for c in grupo), max(c[3] for c in grupo))


def renderizar(ruta, indice=0, escala=2.0):
    doc = pdfium.PdfDocument(str(ruta))
    try:
        return doc[indice].render(scale=escala).to_numpy().copy()
    finally:
        doc.close()


def assert_caja_cerca(resultado, esperada, tol):
    for r, e in zip(resultado, esperada):
        assert abs(r - e) <= tol, (f"caja {resultado} difiere de {esperada} "
                                   f"en más de {tol}")


# ----------------------------- mapear_caja puro ------------------------------


def test_mapear_caja_identidad():
    # dpi 144: 1 px = 0.5 pt; página carta 612x792 → imagen 1224x1584
    pagina = hacer_pagina([], 1224, 1584)
    resultado = mapear_caja((100.0, 200.0, 300.0, 250.0), pagina)
    assert_caja_cerca(resultado, (50.0, 667.0, 150.0, 692.0), 1e-6)


def test_mapear_caja_deriva_dpi_de_los_pt():
    pagina = hacer_pagina([], 1224, 1584, dpi=0)   # sin dpi_efectivo: 72·px/pt
    resultado = mapear_caja((100.0, 200.0, 300.0, 250.0), pagina)
    assert_caja_cerca(resultado, (50.0, 667.0, 150.0, 692.0), 1e-6)


def test_mapear_caja_rotacion_90_pura():
    rect_pt = (50.0, 600.0, 150.0, 612.0)
    caja_px, (w1, h1) = forward_caja(rect_pt, 144, 612.0, 792.0, 90, 0.0)
    pagina = hacer_pagina([], w1, h1, rotacion=90)
    assert_caja_cerca(mapear_caja(caja_px, pagina), rect_pt, 0.01)


@pytest.mark.parametrize("rotacion", [180, 270])
def test_mapear_caja_otras_rotaciones(rotacion):
    rect_pt = (50.0, 600.0, 150.0, 612.0)
    caja_px, (w1, h1) = forward_caja(rect_pt, 144, 612.0, 792.0, rotacion, 0.0)
    pagina = hacer_pagina([], w1, h1, rotacion=rotacion)
    assert_caja_cerca(mapear_caja(caja_px, pagina), rect_pt, 0.01)


def test_mapear_caja_rotacion_90_y_deskew_punto():
    # punto degenerado: el viaje de ida y vuelta cierra salvo el ceil del lienzo
    punto_pt = (150.0, 700.0)
    (x, y), (w1, h1) = forward_punto(*punto_pt, 144, 612.0, 792.0, 90, 2.0)
    pagina = hacer_pagina([], w1, h1, rotacion=90, deskew=2.0)
    resultado = mapear_caja((x, y, x, y), pagina)
    assert_caja_cerca(resultado, (punto_pt[0], punto_pt[1],
                                  punto_pt[0], punto_pt[1]), 1.0)


def test_mapear_caja_rotacion_90_y_deskew_caja():
    # la envolvente directa de un rect rotado, invertida, devuelve el rect
    # inflado simétricamente en 2·sin·cos·(lado opuesto): centro y dimensiones
    # deben cuadrar con esa geometría exacta
    rect_pt = (100.0, 600.0, 112.0, 720.0)      # texto vertical de 12 x 120 pt
    caja_px, (w1, h1) = forward_caja(rect_pt, 144, 612.0, 792.0, 90, 2.0)
    pagina = hacer_pagina([], w1, h1, rotacion=90, deskew=2.0)
    resultado = mapear_caja(caja_px, pagina)

    rad = math.radians(2.0)
    inflado = 2.0 * math.sin(rad) * math.cos(rad)
    ancho_esperado = (rect_pt[2] - rect_pt[0]) + inflado * (rect_pt[3] - rect_pt[1])
    alto_esperado = (rect_pt[3] - rect_pt[1]) + inflado * (rect_pt[2] - rect_pt[0])
    centro = ((resultado[0] + resultado[2]) / 2, (resultado[1] + resultado[3]) / 2)
    centro_esperado = ((rect_pt[0] + rect_pt[2]) / 2, (rect_pt[1] + rect_pt[3]) / 2)
    assert abs(centro[0] - centro_esperado[0]) <= 1.0
    assert abs(centro[1] - centro_esperado[1]) <= 1.0
    assert abs((resultado[2] - resultado[0]) - ancho_esperado) <= 1.5
    assert abs((resultado[3] - resultado[1]) - alto_esperado) <= 1.5


def test_mapear_caja_rotacion_invalida():
    pagina = hacer_pagina([], 100, 100)
    pagina.transformacion.rotacion = 45
    with pytest.raises(ValueError):
        mapear_caja((0, 0, 10, 10), pagina)


# ------------------------------- integración ---------------------------------


@pytest.fixture
def pdf_origen(tmp_path):
    ruta = tmp_path / "origen.pdf"
    crear_pdf_origen(ruta)
    return ruta


def test_texto_extraible_exacto_con_tildes(pdf_origen, tmp_path):
    linea1 = hacer_linea([("Contrato", 144, 344), ("número", 360, 480),
                          ("2026", 496, 560)], 200, 224)
    linea2 = hacer_linea([("JURISDICCIÓN", 144, 504), ("año", 520, 600)], 260, 284)
    doc = hacer_documento([hacer_pagina([linea1, linea2], 1224, 1584)])
    salida = tmp_path / "salida.pdf"

    pdf_buscable(doc, pdf_origen, salida)

    with pikepdf.open(salida) as pdf:        # el PDF de salida abre limpio
        assert len(pdf.pages) == 1
    texto, _ = extraer_pagina(salida)
    assert "Contrato número 2026" in texto
    assert "JURISDICCIÓN año" in texto


def test_cajas_de_caracteres_donde_el_documento_dice(pdf_origen, tmp_path):
    palabras = [("Contrato", 144, 344), ("número", 360, 480), ("2026", 496, 560)]
    linea = hacer_linea(palabras, 200, 224)        # alto 24 px = 12 pt
    pagina = hacer_pagina([linea], 1224, 1584)
    doc = hacer_documento([pagina])
    salida = tmp_path / "salida.pdf"

    pdf_buscable(doc, pdf_origen, salida)

    texto, cajas = extraer_pagina(salida)
    tolerancia = 0.15 * 12.0                       # 15 % de la altura de línea
    # verdad calculada a mano para la primera palabra (dpi 144: px·0.5)
    assert_caja_cerca(envolvente_palabra(texto, cajas, "Contrato"),
                      (72.0, 680.0, 172.0, 692.0), tolerancia)
    for texto_palabra, x0, x1 in palabras:
        esperada = mapear_caja((x0, 200.0, x1, 224.0), pagina)
        resultado = envolvente_palabra(texto, cajas, texto_palabra)
        assert_caja_cerca(resultado, esperada, tolerancia)


def test_overlay_con_rotacion_90_y_deskew(pdf_origen, tmp_path):
    # página corregida: render 1224x1584 → rot 90 horaria (1584x1224) →
    # deskew 2° con expansión de lienzo (1626x1279)
    _, (w1, h1) = forward_punto(0.0, 0.0, 144, 612.0, 792.0, 90, 2.0)
    palabras = [("única", 200, 330), ("instancia", 350, 580)]
    linea = hacer_linea(palabras, 300, 324)        # alto 24 px → tamaño 12 pt
    pagina = hacer_pagina([linea], w1, h1, rotacion=90, deskew=2.0)
    doc = hacer_documento([pagina])
    salida = tmp_path / "salida.pdf"

    pdf_buscable(doc, pdf_origen, salida)

    texto, cajas = extraer_pagina(salida)
    assert "única instancia" in texto
    tolerancia = 0.15 * 12.0
    for texto_palabra, x0, x1 in palabras:
        esperada = mapear_caja((x0, 300.0, x1, 324.0), pagina)
        resultado = envolvente_palabra(texto, cajas, texto_palabra)
        assert_caja_cerca(resultado, esperada, tolerancia)


def test_render_identico_antes_y_despues(pdf_origen, tmp_path):
    linea = hacer_linea([("INVISIBLE", 200, 600), ("total", 640, 800)], 700, 760)
    doc = hacer_documento([hacer_pagina([linea], 1224, 1584)])
    salida = tmp_path / "salida.pdf"

    antes = renderizar(pdf_origen)
    pdf_buscable(doc, pdf_origen, salida)
    despues = renderizar(salida)

    assert antes.shape == despues.shape
    diferencia = np.abs(antes.astype(np.int16) - despues.astype(np.int16))
    assert int(diferencia.max()) <= 2


def test_paginas_nativas_y_con_error_quedan_intactas(tmp_path):
    origen = tmp_path / "origen3.pdf"
    crear_pdf_origen(origen, n_paginas=3)
    with pikepdf.open(origen) as pdf:
        contenidos_antes = [_bytes_contenido(p) for p in pdf.pages]

    nativa = Pagina(indice=0, ancho=1224, alto=1584,
                    lineas=[Linea("texto nativo que ya existe", (0, 0, 0, 0),
                                  1.0, [], 0)],
                    transformacion=Transformacion(), origen_texto="nativo",
                    diagnostico={"dpi_efectivo": 144, "ancho_pt": 612.0,
                                 "alto_pt": 792.0})
    con_error = Pagina(indice=1, ancho=0, alto=0, lineas=[],
                       transformacion=Transformacion(),
                       diagnostico={"error": "ValueError: rota"})
    ocr = hacer_pagina([hacer_linea([("hola", 100, 200)], 100, 124)],
                       1224, 1584, indice=2)
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([nativa, con_error, ocr]), origen, salida)

    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 3
        assert _bytes_contenido(pdf.pages[0]) == contenidos_antes[0]
        assert _bytes_contenido(pdf.pages[1]) == contenidos_antes[1]
        assert _bytes_contenido(pdf.pages[2]) != contenidos_antes[2]
    texto0, _ = extraer_pagina(salida, 0)
    texto2, _ = extraer_pagina(salida, 2)
    assert texto0 == ""
    assert "hola" in texto2


def _bytes_contenido(pagina_pdf):
    contenidos = pagina_pdf.obj.Contents
    if isinstance(contenidos, pikepdf.Array):
        return b"".join(c.read_bytes() for c in contenidos)
    return contenidos.read_bytes()


def test_pdf_origen_con_rotate_90(tmp_path):
    # página de usuario 612x792 con /Rotate 90 → visual 792x612: el content
    # stream debe compensar con la matriz cm (espacio visual → usuario)
    origen = tmp_path / "rotado.pdf"
    crear_pdf_origen(origen, rotate=90)
    # visual 792x612 a 144 dpi → imagen corregida 1584x1224
    linea = hacer_linea([("girada", 200, 400)], 300, 324)
    pagina = hacer_pagina([linea], 1584, 1224, ancho_pt=792.0, alto_pt=612.0)
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida)

    texto, cajas = extraer_pagina(salida)
    assert "girada" in texto
    # visual: x 100..200, y 450..462  →  usuario: xu = 612 - yv, yu = xv
    esperada_usuario = (612.0 - 462.0, 100.0, 612.0 - 450.0, 200.0)
    assert_caja_cerca(envolvente_palabra(texto, cajas, "girada"),
                      esperada_usuario, 0.15 * 12.0)


def test_palabra_fuera_del_bmp_se_omite_con_warning(pdf_origen, tmp_path, caplog):
    linea = hacer_linea([("válida", 100, 300), ("emoji\U0001F600", 320, 420)],
                        200, 224)
    doc = hacer_documento([hacer_pagina([linea], 1224, 1584)])
    salida = tmp_path / "salida.pdf"

    with caplog.at_level(logging.WARNING, logger="legereocr.salidas.pdf_buscable"):
        pdf_buscable(doc, pdf_origen, salida)

    assert any("BMP" in registro.message for registro in caplog.records)
    texto, _ = extraer_pagina(salida)
    assert "válida" in texto
    assert "emoji" not in texto


def test_linea_sin_palabras_usa_el_texto_completo(pdf_origen, tmp_path):
    linea = Linea(texto="renglón sin posiciones", caja=(144.0, 200.0, 944.0, 224.0),
                  confianza=0.9, palabras=[])
    pagina = hacer_pagina([linea], 1224, 1584)
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina]), pdf_origen, salida)

    texto, cajas = extraer_pagina(salida)
    assert "renglón sin posiciones" in texto
    assert_caja_cerca(envolvente_palabra(texto, cajas, "renglón sin posiciones"),
                      mapear_caja(linea.caja, pagina), 0.15 * 12.0)


def test_linea_fusionada_pone_cada_palabra_en_su_renglon(pdf_origen, tmp_path):
    # post.fusionar (des-guionado) concatena en una Linea palabras de DOS
    # renglones físicos: cada palabra debe aterrizar en su renglón (ty del Td)
    # y el tamaño debe ser la altura de palabra, no la de la caja unión
    arriba = Palabra("contra-", (144.0, 200.0, 344.0, 224.0), 0.9)
    abajo = Palabra("tista", (144.0, 260.0, 280.0, 284.0), 0.9)
    linea = Linea(texto="contra- tista", caja=(144.0, 200.0, 344.0, 284.0),
                  confianza=0.9, palabras=[arriba, abajo])
    pagina = hacer_pagina([linea], 1224, 1584)
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina]), pdf_origen, salida)

    texto, cajas = extraer_pagina(salida)
    tolerancia = 0.15 * 12.0
    # pdfium detecta el guion en el salto de renglón y lo extrae como U+0002
    # (marcador de des-guionado): se verifica la geometría de los 6 primeros
    # caracteres ("contra"), que cubren 6/7 del ancho de la caja de palabra
    caja_arriba = mapear_caja(arriba.caja, pagina)
    seis_septimos = caja_arriba[0] + (caja_arriba[2] - caja_arriba[0]) * 6 / 7
    assert_caja_cerca(envolvente_palabra(texto, cajas, "contra"),
                      (caja_arriba[0], caja_arriba[1], seis_septimos,
                       caja_arriba[3]), tolerancia)
    assert_caja_cerca(envolvente_palabra(texto, cajas, "tista"),
                      mapear_caja(abajo.caja, pagina), tolerancia)


def _stream_anadido(ruta, indice=0):
    """Último content stream de la página (la capa OCR añadida), como texto."""
    with pikepdf.open(ruta) as pdf:
        contenidos = pdf.pages[indice].obj.Contents
        ultimo = (contenidos[-1] if isinstance(contenidos, pikepdf.Array)
                  else contenidos)
        return ultimo.read_bytes().decode("latin-1")


def test_cajas_no_finitas_se_descartan_sin_corromper(pdf_origen, tmp_path, caplog):
    # una caja NaN/inf emitiría tokens 'nan'/'inf' (números PDF inválidos) y
    # los visores descartarían la línea ENTERA, palabras sanas incluidas
    nan, inf = float("nan"), float("inf")
    lineas = [
        hacer_linea([("control", 50, 150), ("ok1", 160, 300)], 50, 70),
        Linea(texto="nanx ok2", caja=(50.0, 100.0, 300.0, 120.0), confianza=0.9,
              palabras=[Palabra("nanx", (nan, 100.0, 150.0, 120.0), 0.9),
                        Palabra("ok2", (160.0, 100.0, 300.0, 120.0), 0.9)]),
        Linea(texto="infx ok3", caja=(50.0, 150.0, 300.0, 170.0), confianza=0.9,
              palabras=[Palabra("infx", (50.0, 150.0, inf, 170.0), 0.9),
                        Palabra("ok3", (160.0, 150.0, 300.0, 170.0), 0.9)]),
        Linea(texto="toda", caja=(nan, 200.0, 300.0, 220.0), confianza=0.9,
              palabras=[Palabra("toda", (50.0, 200.0, 100.0, 220.0), 0.9)]),
    ]
    doc = hacer_documento([hacer_pagina(lineas, 1224, 1584)])
    salida = tmp_path / "salida.pdf"

    with caplog.at_level(logging.WARNING, logger="legereocr.salidas.pdf_buscable"):
        pdf_buscable(doc, pdf_origen, salida)

    assert any("finita" in registro.message for registro in caplog.records)
    sin_hex = re.sub(r"<[0-9a-fA-F\s]*>", "<>", _stream_anadido(salida))
    assert not re.findall(r"\b(?:nan|inf)\b", sin_hex, re.IGNORECASE)
    with pikepdf.open(salida) as pdf:
        pikepdf.parse_content_stream(pdf.pages[0])     # el stream parsea limpio
    texto, _ = extraer_pagina(salida)
    for sana in ("control", "ok1", "ok2", "ok3"):
        assert sana in texto
    for degenerada in ("nanx", "infx", "toda"):
        assert degenerada not in texto


def test_surrogate_suelto_se_omite_sin_reventar(pdf_origen, tmp_path, caplog):
    # un surrogate suelto no es codificable a UTF-16BE: la palabra se omite
    # con warning en vez de tumbar el documento entero con UnicodeEncodeError
    linea = hacer_linea([("antes", 100, 200), ("mal\ud800o", 220, 300),
                         ("despues", 320, 460)], 200, 224)
    doc = hacer_documento([hacer_pagina([linea], 1224, 1584)])
    salida = tmp_path / "salida.pdf"

    with caplog.at_level(logging.WARNING, logger="legereocr.salidas.pdf_buscable"):
        pdf_buscable(doc, pdf_origen, salida)

    assert any("surrogate" in registro.message for registro in caplog.records)
    texto, _ = extraer_pagina(salida)
    assert "antes" in texto and "despues" in texto
    assert "mal" not in texto


def test_num_no_finito_emite_cero():
    assert _num(float("nan")) == "0"
    assert _num(float("inf")) == "0"
    assert _num(float("-inf")) == "0"


@pytest.mark.parametrize("contenido", [
    # el cm queda DEBAJO del último q sin cerrar: un único Q restauraría CTM x2
    b"q 2 0 0 2 0 0 cm q 0 0 0 rg 100 500 50 20 re f",
    # underflow inicial + tres niveles sin cerrar
    b"Q q 2 0 0 2 0 0 cm q q 0 0 0 rg 100 500 50 20 re f",
])
def test_q_desbalanceado_no_desplaza_la_capa(tmp_path, contenido):
    origen = tmp_path / "desbalanceado.pdf"
    pdf = pikepdf.new()
    pagina_pdf = pdf.add_blank_page(page_size=(612.0, 792.0))
    pagina_pdf.contents_add(pikepdf.Stream(pdf, contenido))
    pdf.save(origen)
    pdf.close()
    linea = hacer_linea([("texto", 144, 344)], 200, 224)
    pagina = hacer_pagina([linea], 1224, 1584)
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida)

    texto, cajas = extraer_pagina(salida)
    assert "texto" in texto                # la capa no se perdió fuera de página
    assert_caja_cerca(envolvente_palabra(texto, cajas, "texto"),
                      mapear_caja((144.0, 200.0, 344.0, 224.0), pagina),
                      0.15 * 12.0)


def test_salida_puede_pisar_el_origen(tmp_path):
    origen = tmp_path / "mismo.pdf"
    crear_pdf_origen(origen)
    linea = hacer_linea([("pisado", 100, 300)], 200, 224)
    doc = hacer_documento([hacer_pagina([linea], 1224, 1584)])

    pdf_buscable(doc, origen, origen)

    texto, _ = extraer_pagina(origen)
    assert "pisado" in texto


def test_origen_no_soportado(tmp_path):
    archivo = tmp_path / "raro.docx"
    archivo.write_bytes(b"nada")
    with pytest.raises(ValueError):
        pdf_buscable(hacer_documento([]), archivo, tmp_path / "salida.pdf")


# ------------------------------ origen imagen --------------------------------


def _imagen_con_rectangulo(tamano):
    from PIL import Image, ImageDraw

    imagen = Image.new("RGB", tamano, "white")
    dibujo = ImageDraw.Draw(imagen)
    dibujo.rectangle((50, 50, tamano[0] // 2, tamano[1] // 4), fill="black")
    return imagen


def test_origen_imagen_png(tmp_path):
    origen = tmp_path / "pagina.png"
    _imagen_con_rectangulo((600, 800)).save(origen, dpi=(150, 150))
    # 600x800 px a 150 dpi → página de 288x384 pt
    linea = hacer_linea([("escaneo", 100, 300), ("móvil", 320, 420)], 200, 240)
    pagina = hacer_pagina([linea], 600, 800, dpi=150, ancho_pt=288.0, alto_pt=384.0)
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida)

    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 1
        caja = [float(v) for v in pdf.pages[0].mediabox]
        assert abs(caja[2] - 288.0) <= 0.6 and abs(caja[3] - 384.0) <= 0.6
    texto, cajas = extraer_pagina(salida)
    assert "escaneo móvil" in texto
    tolerancia = 0.15 * (40.0 * 72.0 / 150.0)      # 15 % de la altura de línea
    assert_caja_cerca(envolvente_palabra(texto, cajas, "escaneo"),
                      mapear_caja((100.0, 200.0, 300.0, 240.0), pagina), tolerancia)


@pytest.mark.parametrize("modo", ["RGB", "L"])
def test_origen_jpeg_passthrough_byte_a_byte(tmp_path, modo):
    # modo fiel de verdad: el stream /DCTDecode del PDF ES el archivo original
    origen = tmp_path / "escaneo.jpg"
    imagen = _imagen_con_rectangulo((600, 800))
    if modo == "L":
        imagen = imagen.convert("L")
    imagen.save(origen, format="JPEG", quality=85, dpi=(150, 150))
    linea = hacer_linea([("factura", 100, 300)], 200, 240)
    pagina = hacer_pagina([linea], 600, 800, dpi=150, ancho_pt=288.0, alto_pt=384.0)
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida)

    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 1
        caja = [float(v) for v in pdf.pages[0].mediabox]
        assert abs(caja[2] - 288.0) <= 0.02 and abs(caja[3] - 384.0) <= 0.02
        imagenes = [v for v in pdf.pages[0].obj.Resources.XObject.values()
                    if v.get("/Subtype") == pikepdf.Name("/Image")]
        assert len(imagenes) == 1
        assert imagenes[0].Filter == pikepdf.Name("/DCTDecode")
        crudo = bytes(imagenes[0].read_raw_bytes())
        assert hashlib.sha256(crudo).hexdigest() == \
            hashlib.sha256(origen.read_bytes()).hexdigest()
    texto, cajas = extraer_pagina(salida)
    assert "factura" in texto
    tolerancia = 0.15 * (40.0 * 72.0 / 150.0)
    assert_caja_cerca(envolvente_palabra(texto, cajas, "factura"),
                      mapear_caja((100.0, 200.0, 300.0, 240.0), pagina), tolerancia)
    assert renderizar(salida).min() < 100          # el rectángulo negro se pinta


def test_origen_jpeg_con_rotacion_exif_usa_la_pagina_visual(tmp_path):
    # con rotación EXIF no hay passthrough: el frame transpuesto (los px sobre
    # los que está el doc) define la página y el texto cae donde el doc dice
    from PIL import Image

    origen = tmp_path / "girada.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6                               # 90° horario al mostrar
    _imagen_con_rectangulo((600, 400)).save(origen, format="JPEG", quality=85,
                                            dpi=(100, 100), exif=exif)
    # la ingesta entrega 400x600 px (transpuesta); dpi 100 → página 288x432 pt
    linea = hacer_linea([("vertical", 50, 250)], 100, 140)
    pagina = hacer_pagina([linea], 400, 600, dpi=100, ancho_pt=288.0, alto_pt=432.0)
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida)

    with pikepdf.open(salida) as pdf:
        caja = [float(v) for v in pdf.pages[0].mediabox]
        assert abs(caja[2] - 288.0) <= 0.6 and abs(caja[3] - 432.0) <= 0.6
    texto, cajas = extraer_pagina(salida)
    assert "vertical" in texto
    tolerancia = 0.15 * (40.0 * 72.0 / 100.0)
    assert_caja_cerca(envolvente_palabra(texto, cajas, "vertical"),
                      mapear_caja((50.0, 100.0, 250.0, 140.0), pagina), tolerancia)


def test_salida_no_puede_pisar_una_imagen_de_origen(tmp_path):
    origen = tmp_path / "unica.png"
    _imagen_con_rectangulo((300, 200)).save(origen, dpi=(150, 150))
    bytes_originales = origen.read_bytes()
    linea = hacer_linea([("hola", 50, 150)], 50, 80)
    doc = hacer_documento([hacer_pagina([linea], 300, 200, dpi=150,
                                        ancho_pt=144.0, alto_pt=96.0)])

    with pytest.raises(ValueError, match="jamás se sobrescribe"):
        pdf_buscable(doc, origen, origen)

    assert origen.read_bytes() == bytes_originales     # la imagen sigue intacta


def test_origen_imagen_reescalada_pagina_original_y_hittest(imagen_gigante, tmp_path):
    """Imagen de 31.7 MPx con tope de carga: el PDF embebe el archivo ORIGINAL
    byte a byte, la página mide el tamaño físico ORIGINAL y el hit-test cuadra
    aunque las cajas vivan en los px REDUCIDOS (el dpi_efectivo del diagnóstico
    ya incorpora escala_carga, así que el factor px→pt la deshace)."""
    # números exactos de la ingesta con tope 3200: 6600x4800 a 300 dpi →
    # dpi de trabajo 145, escala 145/300, imagen de trabajo 3190x2320
    escala = 145 / 300
    palabras = [("palabra", 1450, 2030), ("gigante", 2100, 2700)]
    linea = hacer_linea(palabras, 1160, 1276)        # px de la imagen REDUCIDA
    pagina = hacer_pagina([linea], 3190, 2320, dpi=145, ancho_pt=1584.0,
                          alto_pt=1152.0,
                          diagnostico_extra={"escala_carga": escala})
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina]), imagen_gigante, salida)

    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 1
        caja = [float(v) for v in pdf.pages[0].mediabox]
        # página del tamaño ORIGINAL (1584x1152 pt), no el de la imagen de trabajo
        assert abs(caja[2] - 1584.0) <= 0.05 and abs(caja[3] - 1152.0) <= 0.05
        imagenes_pdf = [v for v in pdf.pages[0].obj.Resources.XObject.values()
                        if v.get("/Subtype") == pikepdf.Name("/Image")]
        assert len(imagenes_pdf) == 1                # passthrough intacto
        crudo = bytes(imagenes_pdf[0].read_raw_bytes())
        assert hashlib.sha256(crudo).hexdigest() == \
            hashlib.sha256(imagen_gigante.read_bytes()).hexdigest()

    texto, cajas = extraer_pagina(salida)
    assert "palabra gigante" in texto
    alto_linea_pt = (1276 - 1160) * 72.0 / 145       # 57.6 pt
    tolerancia = 0.15 * alto_linea_pt
    # verdad calculada a mano: px_reducidos · 72 / dpi_trabajo y volteo Y
    assert_caja_cerca(envolvente_palabra(texto, cajas, "palabra"),
                      (720.0, 1152.0 - 633.6, 1008.0, 1152.0 - 576.0), tolerancia)
    for texto_palabra, x0, x1 in palabras:
        esperada = mapear_caja((x0, 1160.0, x1, 1276.0), pagina)
        assert_caja_cerca(envolvente_palabra(texto, cajas, texto_palabra),
                          esperada, tolerancia)


def test_origen_imagen_escala_carga_sin_pt_en_diagnostico(tmp_path):
    """Sin ancho_pt/alto_pt el mapeo de escala deshace escala_carga explícito
    (dpi_efectivo/escala_carga): la página conserva el tamaño original."""
    origen = tmp_path / "reducida.png"
    _imagen_con_rectangulo((600, 800)).save(origen, dpi=(150, 150))
    # doc como si la ingesta hubiera reducido a la mitad (trabajo 300x400 a 75 dpi)
    linea = hacer_linea([("mitad", 50, 150)], 100, 120)
    pagina = Pagina(indice=0, ancho=300, alto=400, lineas=[linea],
                    transformacion=Transformacion(), origen_texto="ocr",
                    diagnostico={"dpi_efectivo": 75, "escala_carga": 0.5})
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida)

    with pikepdf.open(salida) as pdf:
        caja = [float(v) for v in pdf.pages[0].mediabox]
        assert abs(caja[2] - 288.0) <= 0.6 and abs(caja[3] - 384.0) <= 0.6
    texto, cajas = extraer_pagina(salida)
    assert "mitad" in texto
    tolerancia = 0.15 * (20 * 72.0 / 75)
    assert_caja_cerca(envolvente_palabra(texto, cajas, "mitad"),
                      mapear_caja((50.0, 100.0, 150.0, 120.0), pagina), tolerancia)


def test_origen_tiff_multipagina(tmp_path):
    origen = tmp_path / "doble.tif"
    primero = _imagen_con_rectangulo((400, 300))
    segundo = _imagen_con_rectangulo((500, 350))
    primero.save(origen, save_all=True, append_images=[segundo], dpi=(100, 100))

    pagina0 = hacer_pagina([hacer_linea([("uno", 50, 150)], 100, 130)],
                           400, 300, dpi=100, ancho_pt=288.0, alto_pt=216.0,
                           indice=0)
    pagina1 = hacer_pagina([hacer_linea([("dos", 60, 160)], 120, 150)],
                           500, 350, dpi=100, ancho_pt=360.0, alto_pt=252.0,
                           indice=1)
    salida = tmp_path / "salida.pdf"

    pdf_buscable(hacer_documento([pagina0, pagina1]), origen, salida)

    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 2
    texto0, _ = extraer_pagina(salida, 0)
    texto1, _ = extraer_pagina(salida, 1)
    assert "uno" in texto0
    assert "dos" in texto1
