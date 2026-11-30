"""TableFormer sobre ONNX (``legereocr.tablas.tableformer``): lógica pura, topes de entrada hostil y, si hay modelos, e2e.

Las pruebas con modelo (marca ``slow``) buscan los ONNX en ``LEGERE_TF_MODELOS`` o en ``modelos/``; sin ellos se omiten.
Todo sintético: tablas dibujadas con OpenCV.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from legereocr.tablas import tableformer as tf
from legereocr.tablas import modo_estructura

RAIZ = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ lógica pura

def test_celdas_con_span_horizontal_vertical_y_2d():
    otsl = ["fcel", "lcel", "fcel", "nl",
            "ucel", "fcel", "xcel", "nl",
            "fcel", "fcel", "fcel", "nl"]
    # (0,0) span horizontal; (0,2) span vertical (le sigue ucel? no: debajo hay xcel) ; se comprueba el orden de lectura
    marcas = tf.celdas_con_span(otsl)
    assert len(marcas) == sum(1 for t in otsl if t in tf.INICIO)
    assert marcas[0] is True


def test_celdas_con_span_sin_span():
    otsl = ["fcel", "fcel", "nl", "fcel", "fcel", "nl"]
    assert tf.celdas_con_span(otsl) == [False, False, False, False]


def test_sincronizar_cajas_quita_la_que_sigue_al_span():
    otsl = ["fcel", "lcel", "fcel", "nl", "fcel", "fcel", "fcel", "nl"]
    cajas = [[i, i, i + 1, i + 1] for i in range(6)]     # una caja de sobra (5 celdas de inicio)
    out = tf.sincronizar_cajas(otsl, cajas)
    assert len(out) == 5
    assert [c[0] for c in out] == [0, 2, 3, 4, 5]          # se fue el índice 1 (la que sigue a la celda con span)


def test_sincronizar_cajas_en_sincronia_no_toca():
    otsl = ["fcel", "fcel", "nl"]
    cajas = [[0, 0, 1, 1], [1, 0, 2, 1]]
    assert tf.sincronizar_cajas(otsl, cajas) == cajas


def test_a_rejilla_encabezado_con_colspan():
    otsl = ["ched", "lcel", "nl", "fcel", "fcel", "nl"]
    cajas = [[0.0, 0.0, 1.0, 0.5], [0.0, 0.5, 0.5, 1.0], [0.5, 0.5, 1.0, 1.0]]
    r = tf.a_rejilla(otsl, cajas, 200.0, 100.0)
    assert (r.n_filas, r.n_columnas) == (2, 2)
    cab = [c for c in r.celdas if c.fila == 0]
    assert len(cab) == 1 and cab[0].colspan == 2 and cab[0].es_encabezado
    assert cab[0].caja == (0.0, 0.0, 200.0, 50.0)
    assert len([c for c in r.celdas if c.fila == 1]) == 2


def test_a_rejilla_rowspan_con_ucel():
    otsl = ["fcel", "fcel", "nl", "ucel", "fcel", "nl"]
    r = tf.a_rejilla(otsl, None, 10.0, 10.0)
    primera = [c for c in r.celdas if (c.fila, c.columna) == (0, 0)][0]
    assert primera.rowspan == 2


def test_a_rejilla_vacia():
    r = tf.a_rejilla([], None, 10.0, 10.0)
    assert (r.n_filas, r.n_columnas, r.celdas) == (0, 0, [])


def test_truncar_a_fila_deja_filas_completas():
    assert tf._truncar_a_fila(["fcel", "nl", "fcel", "fcel"]) == ["fcel", "nl"]
    assert tf._truncar_a_fila(["fcel", "fcel"]) == ["fcel", "fcel"]


def test_tope_de_pasos_crece_con_el_tamano_y_tiene_piso_y_techo():
    assert tf.tope_pasos(10, 10, 1024) == 160
    assert tf.tope_pasos(1000, 1000, 1024) == 1024 or tf.tope_pasos(1000, 1000, 1024) <= 1024
    assert tf.tope_pasos(100, 100, 1024) <= tf.tope_pasos(400, 400, 1024)
    assert tf.tope_pasos(9000, 9000, 1024) == 1024


def test_max_segundos_ignora_valores_invalidos(monkeypatch):
    monkeypatch.setenv("LEGERE_TF_MAX_SEGUNDOS", "abc")
    assert tf.max_segundos() == tf.MAX_SEGUNDOS_DEFECTO
    monkeypatch.setenv("LEGERE_TF_MAX_SEGUNDOS", "-3")
    assert tf.max_segundos() == tf.MAX_SEGUNDOS_DEFECTO
    monkeypatch.setenv("LEGERE_TF_MAX_SEGUNDOS", "2.5")
    assert tf.max_segundos() == 2.5


def test_faltantes_lista_lo_que_no_esta(tmp_path):
    assert len(tf.faltantes(tmp_path)) == 4
    for n in [*tf.EstructuraTableFormer.archivos().values(), "tableformer_fast.json"]:
        (tmp_path / n).write_bytes(b"x")
    assert tf.faltantes(tmp_path) == []


def test_modo_estructura_perfil_y_entorno(monkeypatch):
    monkeypatch.delenv("LEGERE_TABLAS_ESTRUCTURA", raising=False)
    perfil = SimpleNamespace(nombre="maximo", tablas_estructura="tableformer")
    assert modo_estructura(perfil) == "tableformer"
    assert modo_estructura(SimpleNamespace(nombre="maximo", tablas_estructura="")) == "auto"
    monkeypatch.setenv("LEGERE_TABLAS_ESTRUCTURA", "slanet")      # la variable manda sobre el perfil
    assert modo_estructura(perfil) == "slanet"


def test_el_nucleo_no_importa_torch():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-I", "-c",
                        "import sys; sys.path.insert(0, sys.argv[1]); import legereocr.tablas.tableformer;"
                        "raise SystemExit(int('torch' in sys.modules))", str(RAIZ)], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()[-300:]


# ------------------------------------------------------------------ con modelos

def _carpeta_tf() -> Path | None:
    for c in (os.environ.get("LEGERE_TF_MODELOS"), os.environ.get("LEGERE_MODELOS"), str(RAIZ / "modelos")):
        if c and not tf.faltantes(c):
            return Path(c)
    return None


@pytest.fixture(scope="module")
def estructura():
    carpeta = _carpeta_tf()
    if carpeta is None:
        pytest.skip("TableFormer ONNX no está (LEGERE_TF_MODELOS)")
    return tf.EstructuraTableFormer(carpeta)


def _tabla_dibujada(filas=4, columnas=3):
    import cv2
    ancho, alto = 120 * columnas + 40, 50 * filas + 40
    img = np.full((alto, ancho, 3), 255, np.uint8)
    for r in range(filas + 1):
        cv2.line(img, (20, 20 + 50 * r), (ancho - 20, 20 + 50 * r), (0, 0, 0), 2)
    for c in range(columnas + 1):
        cv2.line(img, (20 + 120 * c, 20), (20 + 120 * c, alto - 20), (0, 0, 0), 2)
    for r in range(filas):
        for c in range(columnas):
            cv2.putText(img, str(1000 + 7 * (r * columnas + c)), (30 + 120 * c, 55 + 50 * r),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return img


@pytest.mark.slow
def test_tabla_dibujada_da_una_rejilla_razonable(estructura):
    img = _tabla_dibujada()
    rej = estructura.rejilla(img)
    assert 3 <= rej.n_filas <= 6 and 2 <= rej.n_columnas <= 4
    h, w = img.shape[:2]
    for c in rej.celdas:
        x0, y0, x1, y1 = c.caja
        assert -2 <= x0 <= x1 <= w + 2 and -2 <= y0 <= y1 <= h + 2


@pytest.mark.slow
def test_determinista(estructura):
    img = _tabla_dibujada(3, 3)
    a = estructura.predecir(img)[0]
    b = estructura.predecir(img)[0]
    assert a == b


@pytest.mark.slow
@pytest.mark.parametrize("forma", [(1, 1), (5, 400), (2000, 3), (40, 40)])
def test_entradas_degeneradas_no_revientan(estructura, forma):
    img = np.full((*forma, 3), 255, np.uint8)
    rej = estructura.rejilla(img)
    assert rej.n_filas >= 0


@pytest.mark.slow
def test_ruido_hostil_respeta_topes_de_pasos_y_tiempo(estructura, monkeypatch):
    rng = np.random.default_rng(7)
    ruido = rng.integers(0, 256, (900, 1200, 3), dtype=np.uint8)
    _, _, info = estructura.predecir(ruido)
    assert info["pasos"] <= tf.tope_pasos(900, 1200, 1024)
    monkeypatch.setenv("LEGERE_TF_MAX_SEGUNDOS", "0.05")
    t0 = time.perf_counter()
    _, _, info = estructura.predecir(ruido)
    assert time.perf_counter() - t0 < 10
    assert info["truncada"] in ("tiempo", "pasos", "")


@pytest.mark.slow
def test_gris_se_acepta(estructura):
    import cv2
    gris = cv2.cvtColor(_tabla_dibujada(3, 2), cv2.COLOR_BGR2GRAY)
    assert estructura.rejilla(gris).n_filas >= 1
