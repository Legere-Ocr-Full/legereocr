"""Reglas finas de las tablas escaneadas: orden de palabras en la celda y modos 3/4 de ``LEGERE_TABLAS_REGLAS_FINAS``."""
import numpy as np
import pytest

from legereocr.salidas.estructura_tabla import (CeldaVisual, _repartir_palabras, construir_tablas,
                                                construir_tablas_afinadas, mascaras_lineas)
from legereocr.tipos import Linea, Palabra

FILAS, COLS = 5, 3
ANCHO_C, ALTO_F = 150, 56
X0, Y0 = 100, 100


def _escaneo():
    """Página con una rejilla de reglas grises de 1 px (200) y «texto» negro: Otsu pierde las reglas."""
    img = np.full((600, 800, 3), 255, np.uint8)
    for f in range(FILAS + 1):
        img[Y0 + f * ALTO_F, X0:X0 + COLS * ANCHO_C + 1] = 200
    for c in range(COLS + 1):
        img[Y0:Y0 + FILAS * ALTO_F + 1, X0 + c * ANCHO_C] = 200
    palabras, lineas = [], []
    for f in range(FILAS):
        for c in range(COLS):
            caja = (X0 + c * ANCHO_C + 20.0, Y0 + f * ALTO_F + 20.0, X0 + c * ANCHO_C + 100.0, Y0 + f * ALTO_F + 36.0)
            for x in range(int(caja[0]), int(caja[2]) - 4, 8):          # trazos de letra: cortos, no son reglas
                img[int(caja[1]) + 3:int(caja[1]) + 13, x:x + 4] = 0
            p = Palabra(texto=f"p{f}{c}", caja=caja, confianza=0.99)
            palabras.append(p)
            lineas.append(Linea(texto=p.texto, caja=caja, confianza=0.99, palabras=[p]))
    return img, palabras, lineas


def test_palabras_de_la_celda_van_por_renglon_y_de_izquierda_a_derecha():
    """«norte india»: «india» tiene el borde superior más alto (ascendente) y no debe pasar delante."""
    celda = CeldaVisual(caja=(0.0, 0.0, 200.0, 40.0), fila=0, columna=0)
    palabras = [Palabra(texto="norte", caja=(5.0, 12.0, 45.0, 28.0), confianza=0.9),
                Palabra(texto="india", caja=(55.0, 8.0, 95.0, 28.0), confianza=0.9)]
    _repartir_palabras([celda], palabras)
    assert celda.texto() == "norte india"


def test_modo_3_ve_las_reglas_grises_que_otsu_pierde(monkeypatch):
    img, palabras, _ = _escaneo()
    monkeypatch.setenv("LEGERE_TABLAS_REGLAS_FINAS", "0")
    h0, v0 = mascaras_lineas(img, palabras)
    monkeypatch.setenv("LEGERE_TABLAS_REGLAS_FINAS", "3")
    h3, v3 = mascaras_lineas(img, palabras)
    assert int(h3.sum()) > 5 * max(1, int(h0.sum()))
    assert int(v3.sum()) > 5 * max(1, int(v0.sum()))


@pytest.mark.parametrize("modo", ["0", "4"])
def test_modo_4_solo_actua_en_el_ayudante(monkeypatch, modo):
    """``construir_tablas`` a secas ignora el modo 4 (igual que el defecto); el ayudante lo aplica."""
    img, palabras, lineas = _escaneo()
    monkeypatch.setenv("LEGERE_TABLAS_REGLAS_FINAS", modo)
    simples = construir_tablas(img, palabras)
    assert not simples or max(t.n_filas for t in simples) < FILAS


def test_modo_4_acepta_la_rejilla_fina_que_ajusta_al_ocr(monkeypatch):
    img, palabras, lineas = _escaneo()
    monkeypatch.setenv("LEGERE_TABLAS_REGLAS_FINAS", "4")
    region = (X0, Y0, X0 + COLS * ANCHO_C, Y0 + FILAS * ALTO_F)
    # nueva (sin rejilla de defecto): solo entra si SLANet la corrobora con una región
    sin, uso_sin = construir_tablas_afinadas(img, palabras, lineas, regiones=[])
    assert not uso_sin
    con, uso = construir_tablas_afinadas(img, palabras, lineas, regiones=[region])
    assert uso
    mejor = max(con, key=lambda t: len(t.celdas))
    assert (mejor.n_filas, mejor.n_columnas) == (FILAS, COLS)
    assert [c.texto() for c in mejor.celdas if c.fila == 0] == ["p00", "p01", "p02"] or len(mejor.celdas) == FILAS * COLS


def test_modo_apagado_no_cambia_nada(monkeypatch):
    img, palabras, lineas = _escaneo()
    monkeypatch.delenv("LEGERE_TABLAS_REGLAS_FINAS", raising=False)
    tablas, uso = construir_tablas_afinadas(img, palabras, lineas, regiones=[(0, 0, 800, 600)])
    assert not uso
    assert [t.caja for t in tablas] == [t.caja for t in construir_tablas(img, palabras)]
