"""Lector clásico de gráficos: números, calibración, barras, sectores y rechazo. Sin modelos: las
imágenes se dibujan con OpenCV y el OCR se simula con líneas sintéticas."""
from __future__ import annotations

import math
import subprocess
import sys

import cv2
import numpy as np
import pytest

from legereocr.graficos import leer_grafico
from legereocr.graficos.calibracion import calibrar
from legereocr.graficos.numeros import candidatos


def _ln(texto, cx, cy, ancho=None, alto=12):
    ancho = ancho or 7 * len(texto)
    return {"texto": texto, "caja": [cx - ancho / 2, cy - alto / 2, cx + ancho / 2, cy + alto / 2], "palabras": []}


def _barras(valores, nombres, tope=100.0, mostrar_ticks=True, impresos=False, escala_ticks=(0, 25, 50, 75, 100)):
    """Gráfico de barras verticales: eje y de 40 (valor 0) a 40+200 px; barras azules."""
    h, w = 300, 60 + 70 * len(valores)
    img = np.full((h, w, 3), 255, np.uint8)
    y0, alto = 250, 200.0                    # y del cero y alto en px del rango [0, tope]
    lineas = []
    for t in escala_ticks:
        y = y0 - alto * t / tope
        cv2.line(img, (46, int(y)), (50, int(y)), (0, 0, 0), 1)
        if mostrar_ticks:
            lineas.append(_ln(str(t), 30, y, 20))
    for i, (v, n) in enumerate(zip(valores, nombres)):
        x = 70 + 70 * i
        top = y0 - alto * v / tope
        cv2.rectangle(img, (x, int(round(top))), (x + 44, y0 - 1), (180, 100, 30), -1)
        lineas.append(_ln(n, x + 22, y0 + 14, 8 * len(n)))
        if impresos:
            lineas.append(_ln(f"{v:g}", x + 22, top - 10, 7 * len(f"{v:g}")))
    cv2.line(img, (50, 20), (50, y0), (0, 0, 0), 1)
    cv2.line(img, (50, y0), (w - 10, y0), (0, 0, 0), 1)
    return img, lineas


def test_candidatos_lee_formatos_es_y_en():
    assert candidatos("1.234,5") == [1234.5]
    assert candidatos("12,5 %") == [12.5]
    assert -3.0 in candidatos("-3")                               # el guion delante puede ser basura del OCR
    assert candidatos("100 -") == [100.0]                          # marca del eje leída como texto
    assert candidatos("8.176.2") == [8176.2]                       # el OCR cambió la coma por punto
    assert candidatos("1.500", "es") == [1500.0] and candidatos("1.500", "en") == [1.5]
    assert candidatos("1,500", "en") == [1500.0] and candidatos("1,5") == [1.5]
    assert sorted(candidatos("1.500")) == [1.5, 1500.0]          # ambiguo: miles | decimal
    assert candidatos("0.250") == [0.25]
    assert candidatos("1 500") == [1500.0]
    assert candidatos("Enero") == [] and candidatos("") == [] and candidatos("1,") == []


def test_calibrar_recupera_la_recta_y_rechaza_una_marca_mala():
    # posición = 2 * valor + 10, con una marca leída mal (OCR) que no cuadra
    marcas = [(10.0, "0"), (60.0, "25"), (110.0, "50"), (160.0, "75"), (130.0, "999")]
    cal = calibrar([(p, candidatos(t)) for p, t in marcas])
    assert cal is not None and cal.inliers == 4 and not cal.log
    assert cal.valor(210.0) == pytest.approx(100.0, abs=0.2)
    assert cal.pos(40.0) == pytest.approx(90.0, abs=0.2)


def test_calibrar_desambigua_miles_con_el_resto_del_eje():
    marcas = [(0.0, "0"), (50.0, "1.000"), (100.0, "2.000"), (150.0, "3.000")]
    cal = calibrar([(p, candidatos(t, "es")) for p, t in marcas])
    assert cal is not None and cal.valor(100.0) == pytest.approx(2000.0, rel=0.01)


def test_calibrar_detecta_escala_logaritmica():
    marcas = [(0.0, "1"), (60.0, "10"), (120.0, "100"), (180.0, "1000")]
    cal = calibrar([(p, candidatos(t)) for p, t in marcas])
    assert cal is not None and cal.log and cal.valor(90.0) == pytest.approx(31.6, rel=0.02)


def test_barras_verticales_con_eje():
    vals = [80.0, 35.0, 60.0, 20.0]
    nombres = ["Norte", "Sur", "Centro", "Oriente"]
    img, lineas = _barras(vals, nombres)
    g = leer_grafico(img, lineas)
    assert g.tipo == "barras_v" and g.modo == "simple" and g.escala == "lineal"
    tab = {c: v for c, _, v in g.tabla()}
    assert set(tab) == set(nombres)
    for n, v in zip(nombres, vals):
        assert tab[n] == pytest.approx(v, abs=1.5)
    assert all(not v.dudoso for v in g.valores)


def test_barras_con_valores_impresos_verifica_y_prefiere_el_impreso():
    vals = [80.0, 35.0, 60.0]
    img, lineas = _barras(vals, ["A", "B", "C"], impresos=True)
    g = leer_grafico(img, lineas)
    assert [v.origen for v in g.valores] == ["impreso"] * 3
    assert sorted(v for _, _, v in g.tabla()) == sorted(vals)


def test_impreso_que_no_cuadra_con_eje_validado_emite_lo_medido_con_nota():
    img, lineas = _barras([80.0, 35.0, 60.0], ["A", "B", "C"], impresos=True)
    for ln in lineas:
        if ln["texto"] == "35":
            ln["texto"] = "95"                       # una mala lectura del OCR; los otros dos impresos cuadran
    g = leer_grafico(img, lineas)
    b = [v for v in g.valores if v.categoria == "B"][0]
    assert b.origen == "medido" and b.valor == pytest.approx(35.0, abs=1.5) and "no cuadra" in b.nota
    assert not b.dudoso                              # el eje (5 marcas) y los otros impresos lo respaldan


def test_impreso_que_no_cuadra_sin_respaldo_sale_dudoso_y_no_se_emite():
    img, lineas = _barras([80.0, 35.0, 60.0], ["A", "B", "C"], impresos=True, escala_ticks=(0, 100))
    for ln in lineas:
        if ln["texto"] in ("35", "80"):
            ln["texto"] = {"35": "95", "80": "20"}[ln["texto"]]
    g = leer_grafico(img, lineas)
    assert {v.categoria for v in g.valores if v.dudoso} == {"A", "B"}
    assert {c for c, _, _ in g.tabla()} == {"C"}
    assert {c for c, _, _ in g.tabla(incluir_dudosos=True)} == {"A", "B", "C"}


def test_sin_escala_no_inventa_valores():
    img, lineas = _barras([80.0, 35.0, 60.0], ["A", "B", "C"], mostrar_ticks=False)
    g = leer_grafico(img, lineas)
    assert g.tipo == "barras_v" and g.tabla() == [] and g.avisos


def test_barras_sin_eje_con_impresos_calibran_con_ellos():
    img, lineas = _barras([80.0, 40.0, 60.0], ["A", "B", "C"], mostrar_ticks=False, impresos=True)
    g = leer_grafico(img, lineas)
    assert g.escala == "impresos" and sorted(v for _, _, v in g.tabla()) == [40.0, 60.0, 80.0]


def test_sectores_porcentajes_por_angulo():
    img = np.full((300, 420, 3), 255, np.uint8)
    cx, cy, r = 140, 150, 100
    pct = [50.0, 30.0, 20.0]
    colores = [(180, 100, 30), (60, 160, 40), (40, 40, 200)]
    ini = -90.0
    for p, c in zip(pct, colores):
        fin = ini + 3.6 * p
        cv2.ellipse(img, (cx, cy), (r, r), 0, ini, fin, c, -1, cv2.LINE_AA)
        ini = fin
    lineas = []
    for i, (nom, c) in enumerate(zip(["Uno", "Dos", "Tres"], colores)):
        y = 100 + 30 * i
        cv2.rectangle(img, (280, y - 5), (300, y + 5), c, -1)
        lineas.append(_ln(nom, 330, y, 30))
    g = leer_grafico(img, lineas)
    assert g.tipo == "sectores"
    tab = {c: v for c, _, v in g.tabla()}
    for nom, p in zip(["Uno", "Dos", "Tres"], pct):
        assert tab[nom] == pytest.approx(p, abs=1.5)
    assert sum(tab.values()) == pytest.approx(100.0, abs=0.5)


def test_imagen_sin_grafico_no_lanza_y_no_emite():
    ruido = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    g = leer_grafico(ruido, [])
    assert g.tabla() == []
    g2 = leer_grafico(np.full((10, 10, 3), 255, np.uint8), [])
    assert g2.tipo == "desconocido" and g2.tabla() == []


def test_import_legereocr_no_carga_graficos():
    salida = subprocess.run([sys.executable, "-I", "-c",
                             "import sys, legereocr; print('legereocr.graficos' in sys.modules)"],
                            capture_output=True, text=True, check=True, timeout=120).stdout.strip()
    assert salida == "False"


def test_recorte_por_caja_ignora_lineas_de_fuera():
    img, lineas = _barras([80.0, 35.0, 60.0], ["A", "B", "C"])
    h, w = img.shape[:2]
    pagina = np.full((h + 100, w + 100, 3), 255, np.uint8)
    pagina[50:50 + h, 40:40 + w] = img
    mov = [{**ln, "caja": [ln["caja"][0] + 40, ln["caja"][1] + 50, ln["caja"][2] + 40, ln["caja"][3] + 50]}
           for ln in lineas]
    mov.append(_ln("Texto ajeno 12345", 20, 20, 120))
    g = leer_grafico(pagina, mov, caja=(40, 50, 40 + w, 50 + h))
    assert math.isclose(g.tabla()[0][2], 80.0, abs_tol=1.5) or len(g.tabla()) == 3
    assert {c for c, _, _ in g.tabla()} == {"A", "B", "C"}


def test_iconos_alineados_en_la_pagina_no_son_barras():
    img, lineas = _barras([80.0, 35.0, 60.0], ["A", "B", "C"], impresos=True)
    h, w = img.shape[:2]
    ancho = np.full((h, w + 40, 3), 255, np.uint8)
    ancho[:, :w] = img
    for k in range(4):                                   # columna de iconos grises a la derecha
        cv2.rectangle(ancho, (w + 12, 30 + 40 * k), (w + 30, 48 + 40 * k), (200, 190, 185), -1)
    g = leer_grafico(ancho, lineas)
    assert g.tipo == "barras_v" and g.modo == "simple"
    assert sorted(v for _, _, v in g.tabla()) == [35.0, 60.0, 80.0]


def test_numero_con_espacio_de_miles_no_se_parte_en_dos_marcas():
    from legereocr.graficos.etiquetas import etiquetas_de
    ln = {"texto": "10 000", "caja": [0, 0, 60, 12],
          "palabras": [{"texto": "10", "caja": [0, 0, 16, 12]}, {"texto": "000", "caja": [34, 0, 60, 12]}]}
    assert [e.texto for e in etiquetas_de([ln])] == ["10 000"]
    assert etiquetas_de([ln])[0].valores == [10000.0]


def test_sectores_con_rotulo_de_nombre_y_porcentaje_sin_leyenda():
    img = np.full((300, 520, 3), 255, np.uint8)
    cx, cy, r = 260, 150, 100
    pct = [60.0, 30.0, 10.0]
    colores = [(180, 100, 30), (60, 160, 40), (40, 40, 200)]
    ini = -90.0
    for p, c in zip(pct, colores):
        fin = ini + 3.6 * p
        cv2.ellipse(img, (cx, cy), (r, r), 0, ini, fin, c, -1, cv2.LINE_AA)
        ini = fin
    lineas = [_ln("Alfa 60%", 420, 190, 70), _ln("Beta 30%", 150, 60, 70), _ln("Gama 10%", 380, 60, 70)]
    g = leer_grafico(img, lineas)
    tab = {c: v for c, _, v in g.tabla()}
    assert g.tipo == "sectores" and tab == {"Alfa": 60.0, "Beta": 30.0, "Gama": 10.0}
