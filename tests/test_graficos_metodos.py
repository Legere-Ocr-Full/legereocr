"""Pruebas del nivel 0 y del oráculo clásico del banco de gráficos (benchmark/graficos)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("matplotlib")  # el generador del banco dibuja con matplotlib (fuera de los extras de la suite)
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "benchmark" / "graficos"))

import clasica  # noqa: E402
import generar as G  # noqa: E402
import nivel0  # noqa: E402
import puntuar as P  # noqa: E402


def _medir():
    """medir.py del banco por ruta: otros benchmarks tienen un medir.py homónimo en sys.modules."""
    import importlib.util
    esp = importlib.util.spec_from_file_location("graficos_medir", RAIZ / "benchmark" / "graficos" / "medir.py")
    m = importlib.util.module_from_spec(esp)
    esp.loader.exec_module(m)
    return m


def _linea(texto, x0, y0, x1, y1):
    return {"texto": texto, "caja": [x0, y0, x1, y1], "conf": 0.9, "palabras": []}


def test_nivel0_barras_con_valores():
    ocr = {"lineas": [
        _linea("Ventas", 100, 10, 160, 30),
        _linea("100", 20, 50, 50, 70), _linea("50", 30, 120, 50, 140), _linea("0", 40, 190, 50, 210),
        _linea("12", 100, 80, 130, 100), _linea("30", 200, 130, 230, 150), _linea("45", 300, 60, 330, 80),
        _linea("Norte", 100, 220, 140, 240), _linea("Sur", 200, 220, 240, 240), _linea("Este", 300, 220, 340, 240),
    ]}
    r = nivel0.extraer(ocr)
    assert r["disposicion"] == "vertical"
    assert P.rms_f1([tuple(c) for c in r["tabla"]],
                    [("Norte", "", 12.0), ("Sur", "", 30.0), ("Este", "", 45.0)]) > 0.99


def test_nivel0_sin_valores_devuelve_vacio():
    ocr = {"lineas": [_linea("100", 20, 50, 50, 70), _linea("50", 30, 120, 50, 140), _linea("0", 40, 190, 50, 210),
                      _linea("Norte", 100, 220, 140, 240), _linea("Sur", 200, 220, 240, 240)]}
    assert nivel0.extraer(ocr)["tabla"] == []


def test_clasica_lee_barras_limpias():
    for i in range(40):
        e = G.especificar(i, 5)
        if e["tipo"] == "barras":
            e["degradacion"] = "ninguna"
            break
    img, geo = G.dibujar(e)
    e.update({"geometria": geo, "par_degradacion": {"giro": 0.0, "escala": 1.0, "jpeg": 0, "ruido": 0.0}})
    e["tabla"] = G.tabla_verdad(e)
    pred = [tuple(c) for c in clasica.leer(img, e)]
    assert P.rms_f1(pred, [tuple(c) for c in e["tabla"]]) > 0.95


def test_parsear_markdown_chart2table():
    medir = _medir()
    t = " | Ejecutado | Gastos\nCafé | 15.3103 | 7.9667\nCacao | 5.8463 | 16.0445"
    assert medir.parsear_markdown(t) == [["Café", "Ejecutado", 15.3103], ["Café", "Gastos", 7.9667],
                                         ["Cacao", "Ejecutado", 5.8463], ["Cacao", "Gastos", 16.0445]]
    t2 = "| | A |\n| --- | --- |\n| x | 3 |\n| y | 4 |"
    assert [c[2] for c in medir.parsear_markdown(t2)] == [3.0, 4.0]


def test_mejor_escala():
    medir = _medir()
    ver = [("a", "", 1500.0), ("b", "", 800.0)]
    assert P.rms_f1(medir.mejor_escala([("a", "", 1.5), ("b", "", 0.8)], ver), ver) > 0.99
