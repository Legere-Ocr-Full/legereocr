"""Cajas de palabra ajustadas a la tinta (``salidas.geometria_palabras``) y renglones visuales de hOCR/ALTO.

Sin modelos: imágenes sintéticas con rectángulos de tinta de posición conocida y documentos armados a mano.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from legereocr.salidas import geometria_palabras as G
from legereocr.salidas.alto import NS, alto
from legereocr.salidas.hocr import hocr
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

A = "{" + NS + "}"


def _imagen(ancho=600, alto_=200, bloques=()):
    img = np.full((alto_, ancho), 255, np.uint8)
    for x0, y0, x1, y1 in bloques:
        img[y0:y1, x0:x1] = 0
    return img


def test_ajusta_cada_palabra_a_su_tinta():
    # dos palabras de tinta (60-140 x 40-90 y 200-300 x 48-88), con cajas del CTC holgadas y corridas
    img = _imagen(bloques=[(60, 40, 140, 90), (200, 48, 300, 88)])
    ctc = [(40.0, 30.0, 150.0, 110.0), (180.0, 30.0, 330.0, 110.0)]
    nuevas = G.ajustar_linea(img, ctc, (40.0, 30.0, 330.0, 110.0))
    assert [round(v) for v in nuevas[0]] == [60, 40, 140, 90]
    assert [round(v) for v in nuevas[1]] == [200, 48, 300, 88]


def test_tinta_ambigua_conserva_la_caja():
    # sin contraste: no hay tinta que medir
    img = np.full((200, 600), 200, np.uint8)
    ctc = [(40.0, 30.0, 150.0, 110.0)]
    assert G.ajustar_linea(img, ctc, (40.0, 30.0, 150.0, 110.0)) == [(40.0, 30.0, 150.0, 110.0)]


def test_palabra_sin_tinta_conserva_la_caja_y_las_otras_se_ajustan():
    img = _imagen(bloques=[(60, 40, 140, 90)])
    ctc = [(40.0, 30.0, 150.0, 110.0), (300.0, 30.0, 380.0, 110.0)]
    nuevas = G.ajustar_linea(img, ctc, (40.0, 30.0, 380.0, 110.0))
    assert [round(v) for v in nuevas[0]] == [60, 40, 140, 90]
    assert nuevas[1] == ctc[1]


def test_rayas_largas_no_cuentan_como_tinta():
    # regla vertical de tabla pegada a la palabra: no debe ensanchar la caja
    img = _imagen(bloques=[(60, 40, 140, 90), (170, 0, 173, 200)])
    ctc = [(40.0, 30.0, 150.0, 110.0)]
    nuevas = G.ajustar_linea(img, ctc, (40.0, 30.0, 150.0, 110.0))
    assert round(nuevas[0][2]) == 140


def test_palabras_pegadas_se_parten_entre_sus_cajas():
    # una sola mancha de tinta cubre dos palabras del CTC: se corta entre sus cajas
    # letras de 10 px con 2 px de hueco (sin hueco de palabra): una mancha continua, no una raya
    img = _imagen(bloques=[(x, 50, x + 10, 80) for x in range(60, 240, 12)])
    ctc = [(50.0, 30.0, 140.0, 100.0), (160.0, 30.0, 250.0, 100.0)]
    nuevas = G.ajustar_linea(img, ctc, (50.0, 30.0, 250.0, 100.0))
    assert nuevas[0][2] <= nuevas[1][0]
    assert round(nuevas[0][0]) == 60 and round(nuevas[1][2]) == 238


def _doc(tmp_path, lineas, ancho=600, alto_=200, bloques=(), con_imagen=True):
    ruta = tmp_path / "p.png"
    if con_imagen:
        ok, buf = cv2.imencode(".png", _imagen(ancho, alto_, bloques))
        assert ok
        buf.tofile(str(ruta))
    pag = Pagina(indice=0, ancho=ancho, alto=alto_, lineas=lineas, transformacion=Transformacion())
    return Documento(paginas=[pag], ruta=str(ruta), version_pipeline="t")


def _linea(texto, palabras, caja, conf=0.9):
    return Linea(texto=texto, caja=caja,
                 confianza=conf, palabras=[Palabra(t, c, conf) for t, c in palabras])


def test_hocr_ajusta_a_la_tinta_del_archivo_de_origen(tmp_path):
    ln = _linea("uno dos", [("uno", (40.0, 30.0, 150.0, 110.0)), ("dos", (180.0, 30.0, 330.0, 110.0))],
                (40.0, 30.0, 330.0, 110.0))
    doc = _doc(tmp_path, [ln], bloques=[(60, 40, 140, 90), (200, 48, 300, 88)])
    xml = hocr(doc)
    assert 'title="bbox 60 40 140 90; x_wconf 90"' in xml
    assert 'title="bbox 200 48 300 88; x_wconf 90"' in xml
    assert "bbox 60 40 300 90;" in xml          # el renglón es la unión de sus palabras ajustadas


def test_sin_imagen_el_hocr_sale_como_antes(tmp_path):
    ln = _linea("uno dos", [("uno", (40.0, 30.0, 150.0, 110.0)), ("dos", (180.0, 30.0, 330.0, 110.0))],
                (40.0, 30.0, 330.0, 110.0))
    doc = _doc(tmp_path, [ln], con_imagen=False)
    assert 'title="bbox 40 30 150 110; x_wconf 90"' in hocr(doc)


def test_kill_switch_apaga_el_ajuste(tmp_path, monkeypatch):
    ln = _linea("uno", [("uno", (40.0, 30.0, 150.0, 110.0))], (40.0, 30.0, 150.0, 110.0))
    doc = _doc(tmp_path, [ln], bloques=[(60, 40, 140, 90)])
    monkeypatch.setenv("LEGERE_AJUSTE_TINTA", "0")
    assert "bbox 40 30 150 110; x_wconf" in hocr(doc)


def test_imagenes_dadas_tienen_prioridad_sobre_el_archivo(tmp_path):
    ln = _linea("uno", [("uno", (40.0, 30.0, 150.0, 110.0))], (40.0, 30.0, 150.0, 110.0))
    doc = _doc(tmp_path, [ln], con_imagen=False)
    img = _imagen(bloques=[(60, 40, 140, 90)])
    assert "bbox 60 40 140 90; x_wconf" in hocr(doc, {0: img})
    assert 'HPOS="60" VPOS="40" WIDTH="80" HEIGHT="50"' in alto(doc, {0: img})


def test_transformacion_no_invertible_no_ajusta(tmp_path):
    ln = _linea("uno", [("uno", (40.0, 30.0, 150.0, 110.0))], (40.0, 30.0, 150.0, 110.0))
    doc = _doc(tmp_path, [ln], bloques=[(60, 40, 140, 90)])
    doc.paginas[0].transformacion = Transformacion(invertible=False)
    assert "bbox 40 30 150 110; x_wconf" in hocr(doc)


def test_medidas_que_no_cuadran_no_ajustan(tmp_path):
    ln = _linea("uno", [("uno", (40.0, 30.0, 150.0, 110.0))], (40.0, 30.0, 150.0, 110.0))
    doc = _doc(tmp_path, [ln], bloques=[(60, 40, 140, 90)])
    doc.paginas[0].ancho = 900           # el archivo no es la imagen de esta página
    assert "bbox 40 30 150 110; x_wconf" in hocr(doc)


# --------------------------------------------------------------- guiones de fin de renglón


def _doc_con_guion():
    """Línea fusionada por ``post.fusionar``: texto des-guionado, palabras en dos filas, guion en la primera mitad."""
    palabras = [Palabra("la", (10.0, 10.0, 40.0, 30.0), 0.9), Palabra("adminis-", (50.0, 10.0, 170.0, 30.0), 0.8),
                Palabra("tración", (10.0, 40.0, 110.0, 60.0), 0.7), Palabra("pública", (120.0, 40.0, 230.0, 60.0), 0.9)]
    ln = Linea(texto="la administración pública", caja=(10.0, 10.0, 230.0, 60.0), confianza=0.7, palabras=palabras)
    pag = Pagina(indice=0, ancho=300, alto=100, lineas=[ln], transformacion=Transformacion())
    return Documento(paginas=[pag], ruta="/no/existe.png", version_pipeline="t")


def test_hocr_linea_con_guion_sale_en_dos_renglones():
    xml = hocr(_doc_con_guion())
    assert xml.count('class="ocr_line"') == 2
    assert ">adminis-</span>" in xml and ">tración</span>" in xml
    assert 'bbox 10 10 170 30; baseline' in xml and 'bbox 10 40 230 60; baseline' in xml


def test_alto_guion_con_hyp_y_subs():
    raiz = ET.fromstring(alto(_doc_con_guion()))
    lineas = raiz.findall(f".//{A}TextLine")
    assert len(lineas) == 2
    s1 = lineas[0].findall(f"{A}String")
    assert s1[-1].get("CONTENT") == "adminis"
    assert s1[-1].get("SUBS_TYPE") == "HypPart1" and s1[-1].get("SUBS_CONTENT") == "administración"
    hyp = lineas[0].find(f"{A}HYP")
    assert hyp is not None and hyp.get("CONTENT") == "-"
    s2 = lineas[1].findall(f"{A}String")
    assert s2[0].get("CONTENT") == "tración"
    assert s2[0].get("SUBS_TYPE") == "HypPart2" and s2[0].get("SUBS_CONTENT") == "administración"
    # el guion va tras la última String de su renglón y no se solapa con ella
    hx, sx = int(hyp.get("HPOS")), int(s1[-1].get("HPOS")) + int(s1[-1].get("WIDTH"))
    assert hx >= sx


def test_alto_sp_con_ancho_real_entre_palabras():
    raiz = ET.fromstring(alto(_doc_con_guion()))
    sp = raiz.findall(f".//{A}SP")
    assert sp and all(int(e.get("WIDTH")) > 0 for e in sp)
    primera = raiz.findall(f".//{A}TextLine")[0]
    hijos = [h.tag.replace(A, "") for h in primera]
    assert hijos == ["String", "SP", "String", "HYP"]
    s = primera.findall(f"{A}String")
    assert int(sp[0].get("HPOS")) == int(s[0].get("HPOS")) + int(s[0].get("WIDTH"))
    assert int(sp[0].get("WIDTH")) == int(s[1].get("HPOS")) - int(sp[0].get("HPOS"))


def test_linea_normal_no_marca_guiones():
    ln = _linea("a-b c", [("a-b", (10.0, 10.0, 60.0, 30.0)), ("c", (70.0, 10.0, 90.0, 30.0))], (10.0, 10.0, 90.0, 30.0))
    pag = Pagina(indice=0, ancho=200, alto=100, lineas=[ln], transformacion=Transformacion())
    xml = alto(Documento(paginas=[pag], ruta="/no/existe.png", version_pipeline="t"))
    assert "HYP" not in xml and "SUBS_TYPE" not in xml


def test_renglones_ajustados_devuelve_los_dos_renglones_de_un_guion():
    pag = _doc_con_guion().paginas[0]
    filas = G.renglones_ajustados(pag.lineas[0], pag, None)
    assert len(filas) == 2
    assert filas[0].guion_final and filas[1].segunda_mitad
    assert filas[0].entera == filas[1].entera == "administración"
    assert re.fullmatch(r"\d+", str(filas[0].caja[0]))


# --------------------------------------------------------------- unión de trozos y espacio original


def _linea_en(texto, caja):
    return Linea(texto=texto, caja=caja, confianza=0.9, palabras=[Palabra(texto, caja, 0.9)])


def test_trozos_de_la_misma_linea_base_se_unen_en_un_renglon():
    pag = Pagina(indice=0, ancho=600, alto=200, transformacion=Transformacion(), lineas=[
        _linea_en("dejar", (10.0, 20.0, 90.0, 40.0)), _linea_en("constancia", (110.0, 21.0, 230.0, 41.0)),
        _linea_en("abajo", (10.0, 100.0, 90.0, 120.0))])
    xml = hocr(Documento(paginas=[pag], ruta="/no/existe.png", version_pipeline="t"))
    assert xml.count('class="ocr_line"') == 2
    assert "bbox 10 20 230 41; baseline" in xml


def test_no_une_por_encima_del_hueco_ni_cruza_una_raya_vertical():
    lejos = Pagina(indice=0, ancho=600, alto=200, transformacion=Transformacion(), lineas=[
        _linea_en("a", (10.0, 20.0, 90.0, 40.0)), _linea_en("b", (400.0, 20.0, 480.0, 40.0))])
    assert hocr(Documento(paginas=[lejos], ruta="/no/existe.png", version_pipeline="t")).count('class="ocr_line"') == 2
    img = _imagen(bloques=[(10, 20, 90, 40), (130, 20, 210, 40), (108, 0, 111, 200)])
    cerca = Pagina(indice=0, ancho=600, alto=200, transformacion=Transformacion(), lineas=[
        _linea_en("a", (10.0, 20.0, 90.0, 40.0)), _linea_en("b", (130.0, 20.0, 210.0, 40.0))])
    assert hocr(Documento(paginas=[cerca], ruta="/no/existe.png", version_pipeline="t"), {0: img}).count('class="ocr_line"') == 2


def test_mapa_a_original_invierte_el_giro_de_90():
    t = Transformacion(rotacion=90)
    pag = Pagina(indice=0, ancho=200, alto=300, transformacion=t, lineas=[])
    m = G.mapa_a_original(pag)
    assert m is not None and (m.ancho, m.alto) == (300, 200)
    cx0, cy0, cx1, cy1 = m.caja((0.0, 0.0, 50.0, 20.0))
    assert round(cx1 - cx0) == 20 and round(cy1 - cy0) == 50


def test_espacio_original_cambia_la_caja_de_pagina_en_hocr():
    pag = Pagina(indice=0, ancho=200, alto=300, transformacion=Transformacion(rotacion=90),
                 lineas=[_linea_en("x", (0.0, 0.0, 50.0, 20.0))])
    doc = Documento(paginas=[pag], ruta="/no/existe.png", version_pipeline="t")
    assert "bbox 0 0 300 200" in hocr(doc, espacio="original")
    assert "bbox 0 0 200 300" in hocr(doc, espacio="corregida")
    assert "bbox 0 0 300 200" in hocr(doc)
