"""Figuras en el PDF transcrito: post-proceso de detección (puro) e incrustación.

El post-proceso (guarda de página entera + dedup IoU) se prueba con
``RegionLayout`` sintéticos, sin ONNX. La incrustación se prueba con un
``Documento`` a mano + una imagen numpy, releyendo el PDF con pikepdf/pypdfium2.
"""
from __future__ import annotations

import numpy as np
import pikepdf
import pypdfium2 as pdfium

from legereocr.salidas import pdf_transcrito
from legereocr.tablas import Figura, figuras_fuera_de_tablas
from legereocr.tablas import (_postprocesar_figuras, _fusionar_solapadas,
                              _regiones_tabla_visuales, _combinar_visuales)
from legereocr.tablas.detector import RegionLayout
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


# ------------------------------ post-proceso puro ------------------------------


def _region(clase, caja, conf=0.9):
    return RegionLayout(clase=clase, clase_id=0, confianza=conf, caja=caja)


def test_postproceso_descarta_figura_de_pagina_entera():
    """Una 'imagen' que cubre casi toda la página (escaneo mal etiquetado) se cae."""
    pagina_entera = _region("image", (0, 0, 1000, 1000))
    figura_real = _region("chart", (100, 100, 400, 300))
    figuras = _postprocesar_figuras([pagina_entera, figura_real], [], 1000, 1000)
    assert [f.clase for f in figuras] == ["chart"]


def test_postproceso_dedup_por_iou_conserva_la_de_mas_confianza():
    """image y chart sobre casi la misma caja (NMS por-clase): queda una sola."""
    a = _region("image", (100, 100, 400, 400), conf=0.95)
    b = _region("chart", (105, 105, 405, 405), conf=0.80)   # IoU alto con a
    figuras = _postprocesar_figuras([b, a], [], 1000, 1000)
    assert len(figuras) == 1
    assert figuras[0].clase == "image" and figuras[0].confianza == 0.95


def test_postproceso_ordena_por_lectura():
    abajo = _region("image", (100, 500, 300, 700))
    arriba = _region("seal", (100, 100, 300, 300))
    figuras = _postprocesar_figuras([abajo, arriba], [], 1000, 1000)
    assert [f.clase for f in figuras] == ["seal", "image"]   # (y, x)


def test_postproceso_arbitro_de_texto_descarta_texto_mal_etiquetado():
    """Una 'image' mayormente cubierta por una región de texto MÁS confiable
    es texto mal etiquetado: se descarta (la guarda que hace seguro el umbral bajo)."""
    falsa = _region("image", (100, 100, 500, 300), conf=0.32)
    texto = _region("text", (90, 90, 520, 320), conf=0.45)    # cubre la 'image'
    assert _postprocesar_figuras([falsa, texto], [], 1000, 1000) == []
    # pero una FIRMA (image) que el texto NO cubre sí pasa, aun a baja confianza
    firma = _region("image", (600, 600, 900, 800), conf=0.32)
    figuras = _postprocesar_figuras([firma, texto], [], 1000, 1000)
    assert [f.clase for f in figuras] == ["image"]


def test_postproceso_descarta_region_con_mucho_texto_ocr():
    """Un cuerpo de formulario etiquetado 'image' NO se rasteriza: tiene mucho
    texto OCR dentro (la guarda decisiva — protege la transcripción)."""
    cuerpo = _region("image", (100, 100, 900, 900), conf=0.4)
    # 20 palabras esparcidas dentro de la región (> _MAX_PALABRAS_FIGURA = 12)
    palabras = [(150 + i * 30, 150, 170 + i * 30, 180) for i in range(20)]
    assert _postprocesar_figuras([cuerpo], palabras, 1000, 1000) == []
    # un logo con 3 palabras (su nombre estilizado) SÍ pasa
    logo = _region("image", (100, 100, 300, 250), conf=0.4)
    pocas = [(120, 120, 160, 150), (170, 120, 210, 150), (220, 120, 260, 150)]
    assert len(_postprocesar_figuras([logo], pocas, 1000, 1000)) == 1


def test_postproceso_respeta_el_umbral():
    """Por debajo del umbral la figura no entra; por encima sí."""
    debil = _region("seal", (100, 100, 300, 300), conf=0.20)
    fuerte = _region("seal", (100, 100, 300, 300), conf=0.40)
    assert _postprocesar_figuras([debil], [], 1000, 1000, 0.3) == []
    assert len(_postprocesar_figuras([fuerte], [], 1000, 1000, 0.3)) == 1


def test_figura_solapada_con_tabla_la_gana_la_tabla():
    """Una región detectada como image Y como table: se descarta como figura."""
    sobre_tabla = Figura("image", 0.9, (110, 110, 380, 380))
    aparte = Figura("chart", 0.8, (600, 100, 800, 300))
    fuera = figuras_fuera_de_tablas([sobre_tabla, aparte],
                                    [(100, 100, 400, 400)])
    assert [f.clase for f in fuera] == ["chart"]


# --------------------- regiones visuales (tablas/firmas a imagen) --------------


def test_fusionar_solapadas_une_anidadas_y_respeta_disjuntas():
    cajas = [(100, 100, 500, 500), (200, 200, 400, 400),    # anidada en la 1ª
             (600, 600, 800, 800)]                          # disjunta
    fus = _fusionar_solapadas(cajas)
    assert (100, 100, 500, 500) in fus and (600, 600, 800, 800) in fus
    assert len(fus) == 2


def test_regiones_tabla_visuales_fusiona_acota_y_excluye_limpias():
    regs = [_region("table", (100, 100, 900, 1100), conf=0.4),
            _region("table", (120, 500, 880, 1090), conf=0.35)]   # solapa la 1ª
    # fusionadas → una sola caja, bajo el tope de tamaño (página 2000x3000)
    vis = _regiones_tabla_visuales(regs, 3000, 2000, 0.3, [])
    assert len(vis) == 1 and vis[0].clase == "table"
    # excluida si solapa una tabla LIMPIA ya reconstruida
    vis2 = _regiones_tabla_visuales(regs, 3000, 2000, 0.3, [(90, 90, 920, 1120)])
    assert vis2 == []
    # descartada si cubre casi toda la página (> tope)
    enorme = [_region("table", (0, 0, 1950, 2900), conf=0.5)]
    assert _regiones_tabla_visuales(enorme, 3000, 2000, 0.3, []) == []


def test_combinar_visuales_descarta_contenida():
    grande = Figura("table", 0.0, (100, 100, 900, 900))
    dentro = Figura("image", 0.9, (200, 200, 400, 400))     # contenida en 'grande'
    aparte = Figura("seal", 0.8, (1000, 100, 1200, 300))
    out = _combinar_visuales([dentro, aparte], [grande])
    clases = {f.clase for f in out}
    assert clases == {"table", "seal"}                      # la contenida se cae


# ------------------------------ incrustación en el PDF -------------------------


def _linea(texto, caja):
    return Linea(texto=texto, caja=caja, confianza=0.95,
                 palabras=[Palabra(texto=texto, caja=caja, confianza=0.95)])


def _doc_con_figura(figuras):
    pagina = Pagina(indice=0, ancho=600, alto=400,
                    lineas=[_linea("LOGO INTERNO", (80, 90, 220, 140)),
                            _linea("texto normal", (300, 300, 500, 350))],
                    transformacion=Transformacion(),
                    diagnostico={"dpi_efectivo": 150.0}, bloques=[])
    pagina.figuras = figuras
    return Documento(paginas=[pagina], ruta="x", version_pipeline="test")


def test_figura_se_incrusta_y_suprime_su_texto(tmp_path):
    """Con imagen + figura: el recorte va como XObject y el texto DENTRO se omite."""
    img = np.full((400, 600, 3), 200, np.uint8)
    img[50:200, 50:250] = (10, 20, 200)          # algo de color en la figura
    doc = _doc_con_figura([Figura("image", 0.9, (50, 50, 250, 200))])
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida, imagenes={0: img})

    with pikepdf.open(str(salida)) as pdf:
        contenido = bytes(pdf.pages[0].Contents.read_bytes())
        recursos = pdf.pages[0].Resources
        assert "/XObject" in recursos
        xobj = recursos.XObject["/Fig0"]
        assert str(xobj.Subtype) == "/Image"
        assert str(xobj.Filter) == "/DCTDecode"
    assert b"/Fig0 Do" in contenido

    texto = pdfium.PdfDocument(str(salida))[0].get_textpage().get_text_bounded()
    assert "texto normal" in texto               # fuera de la figura: se conserva
    assert "LOGO INTERNO" not in texto           # dentro de la figura: se omite


def test_sin_imagen_la_figura_se_ignora(tmp_path):
    """Sin la imagen no hay recorte posible: el texto NO se suprime (compat)."""
    doc = _doc_con_figura([Figura("image", 0.9, (50, 50, 250, 200))])
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)                   # sin imagenes

    with pikepdf.open(str(salida)) as pdf:
        assert "/XObject" not in pdf.pages[0].Resources
    texto = pdfium.PdfDocument(str(salida))[0].get_textpage().get_text_bounded()
    assert "LOGO INTERNO" in texto and "texto normal" in texto


# ------------- S06: color del logo, firma garabateada, espaciado -------------


def _imagenes_de(ruta) -> dict:
    """``{nombre: (espacio de color, media por canal RGB)}`` de los XObject de imagen."""
    salida = {}
    with pikepdf.open(str(ruta)) as pdf:
        xobj = pdf.pages[0].Resources.get("/XObject", {})
        for nombre in xobj.keys():
            pim = pikepdf.PdfImage(xobj[nombre])
            rgb = np.asarray(pim.as_pil_image().convert("RGB"), dtype=float)
            salida[str(nombre)] = (str(xobj[nombre].ColorSpace),
                                   rgb.reshape(-1, 3).mean(axis=0))
    return salida


def test_logo_conserva_el_color_de_la_imagen_original(tmp_path):
    """El recorte del logo se reinserta en RGB con su color (no en gris)."""
    img = np.full((400, 600, 3), 255, np.uint8)
    img[50:200, 50:250] = (0, 0, 255)            # BGR: rojo puro
    doc = _doc_con_figura([Figura("image", 0.9, (50, 50, 250, 200))])
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida, imagenes={0: img})
    espacio, media = _imagenes_de(salida)["/Fig0"]
    assert espacio == "/DeviceRGB"
    assert media[0] > 200 and media[1] < 60 and media[2] < 60   # rojo, no gris


def _pagina_con_firma(con_figura_layout: bool):
    """Página 1700x2200 con un renglón OCR y un garabato de tinta sin texto."""
    import cv2

    img = np.full((2200, 1700, 3), 255, np.uint8)
    cv2.putText(img, "ACTA", (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
    x, ys = 300, [1650, 1590, 1710, 1600, 1700, 1620, 1690, 1610, 1680, 1640]
    pts = []
    for y in ys:
        x += 45
        pts.append((x, y))
    cv2.polylines(img, [np.array(pts, np.int32)], False, (120, 0, 0), 6)
    pagina = Pagina(indice=0, ancho=1700, alto=2200,
                    lineas=[_linea("ACTA", (150, 240, 330, 310))],
                    transformacion=Transformacion(),
                    diagnostico={"dpi_efectivo": 200.0}, bloques=[])
    pagina.figuras = []
    return Documento(paginas=[pagina], ruta="x", version_pipeline="test"), img


def test_firma_garabateada_se_reinserta_como_imagen(tmp_path):
    """Tinta sin texto reconocible (firma a mano) se detecta y va como imagen."""
    doc, img = _pagina_con_firma(False)
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida, imagenes={0: img})
    imagenes = _imagenes_de(salida)
    assert imagenes, "la firma debería reinsertarse como imagen"
    espacio, media = next(iter(imagenes.values()))
    assert espacio == "/DeviceRGB" and media[2] > media[0]    # tinta azulada (BGR 120,0,0)
    texto = pdfium.PdfDocument(str(salida))[0].get_textpage().get_text_bounded()
    assert "ACTA" in texto


def test_texto_ocr_no_se_reinserta_como_imagen(tmp_path):
    """Una página de puro texto reconocido NO genera imágenes (sin falsos positivos)."""
    import cv2

    img = np.full((2200, 1700, 3), 255, np.uint8)
    cv2.putText(img, "ACTA", (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
    cv2.line(img, (150, 500), (1500, 500), (0, 0, 0), 3)          # regla de formulario
    cv2.putText(img, "......................", (150, 700),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)       # puntos guía
    doc, _ = _pagina_con_firma(False)
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida, imagenes={0: img})
    assert _imagenes_de(salida) == {}


def test_palabras_pegadas_conservan_el_espacio_al_extraer(tmp_path):
    """Cajas de palabra contiguas (CTC) no deben extraerse como «DEINICIO»."""
    palabras = [Palabra("DE", (100, 100, 140, 150), 0.95),
                Palabra("INICIO", (141, 100, 300, 150), 0.95)]
    linea = Linea(texto="DE INICIO", caja=(100, 100, 300, 150), confianza=0.95,
                  palabras=palabras)
    pagina = Pagina(indice=0, ancho=600, alto=400, lineas=[linea],
                    transformacion=Transformacion(),
                    diagnostico={"dpi_efectivo": 150.0}, bloques=[])
    salida = tmp_path / "t.pdf"
    pdf_transcrito(Documento(paginas=[pagina], ruta="x", version_pipeline="t"), salida)
    texto = pdfium.PdfDocument(str(salida))[0].get_textpage().get_text_range()
    assert "DE INICIO" in texto and "DEINICIO" not in texto
