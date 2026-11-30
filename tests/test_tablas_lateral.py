"""Tablas giradas en página derecha (ítem 19): detección de la región y mapa inverso exacto del giro."""
import numpy as np
import pytest

from legereocr.tablas import Celda, Tabla, lateral
from legereocr.tipos import Linea


def _linea(x0, y0, x1, y1, texto="dato"):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.9, palabras=[])


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_caja_a_original_invierte_rot90(k):
    alto, ancho = 40, 70
    img = np.zeros((alto, ancho))
    img[5:12, 20:50] = 1
    girada = np.rot90(img, k)
    ys, xs = np.where(girada > 0)
    caja = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    assert lateral.caja_a_original(caja, k, ancho, alto) == (20.0, 5.0, 50.0, 12.0)
    assert lateral.caja_a_original(caja, k, ancho, alto, (100, 200)) == (120.0, 205.0, 150.0, 212.0)


def test_region_girada_exige_mayoria_vertical_y_minimo():
    verticales = [_linea(100 + 20 * i, 100, 115 + 20 * i, 400) for i in range(8)]
    assert lateral.region_girada(verticales, (0, 0, 1000, 1000))[0]
    assert not lateral.region_girada(verticales[:3], (0, 0, 1000, 1000))[0]            # poca evidencia
    horizontales = [_linea(100, 100 + 30 * i, 600, 120 + 30 * i) for i in range(10)]
    assert not lateral.region_girada(horizontales + verticales, (0, 0, 1000, 1000))[0]  # prosa derecha domina
    assert not lateral.region_girada(verticales, (2000, 2000, 3000, 3000))[0]           # fuera de la región


def test_tabla_a_pagina_mapea_region_y_celdas_sin_mutar_el_original():
    celda = Celda(fila=0, columna=0, rowspan=1, colspan=1, caja=(0.0, 0.0, 10.0, 5.0), texto="x",
                  confianza=1.0, conf_estructura=1.0, conf_ocr=1.0)
    tabla = Tabla(region=(0.0, 0.0, 30.0, 20.0), confianza_region=1.0, n_filas=1, n_columnas=1, celdas=[celda],
                  encabezados=["a"], registros=[{"a": "x"}])
    # recorte original 20 de ancho x 30 de alto, girado con k=1 (queda 30 x 20)
    sal = lateral.tabla_a_pagina(tabla, 1, 20, 30, (5.0, 7.0))
    assert sal.region == (5.0, 7.0, 25.0, 37.0)
    assert sal.celdas[0].caja == (20.0 - 5.0 + 5.0, 7.0, 20.0 + 5.0, 17.0)
    assert sal.verificacion["girada"] == {"k": 1}
    assert tabla.celdas[0].caja == (0.0, 0.0, 10.0, 5.0) and "girada" not in tabla.verificacion


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("LEGERE_TABLAS_GIRO", "0")
    assert not lateral.activo()
    monkeypatch.delenv("LEGERE_TABLAS_GIRO")
    assert lateral.activo()


def test_region_girada_rechaza_cabeceras_verticales_con_masa_horizontal():
    """Tabla DERECHA de pocas filas: muchas cabeceras verticales cortas, pero el cuerpo (largo) es horizontal."""
    cabeceras = [_linea(100 + 20 * i, 100, 115 + 20 * i, 200, "Total") for i in range(9)]
    cuerpo = [_linea(100, 220, 400, 240, "Rubro con descripcion larga del gasto presupuestado")]
    assert not lateral.region_girada(cabeceras + cuerpo, (0, 0, 1000, 1000))[0]
    assert lateral.region_girada(cabeceras, (0, 0, 1000, 1000))[0]


def test_lectura_girada_coherente():
    antes = [Linea(texto="dato", caja=(0, 0, 10, 100), confianza=0.98, palabras=[]) for _ in range(8)]
    buena = [Linea(texto="dato", caja=(0, 0, 100, 10), confianza=0.97, palabras=[]) for _ in range(8)]
    mala = [Linea(texto="dato", caja=(0, 0, 100, 10), confianza=0.65, palabras=[]) for _ in range(8)]
    de_lado = [Linea(texto="dato", caja=(0, 0, 10, 100), confianza=0.98, palabras=[]) for _ in range(8)]
    assert lateral.lectura_girada_coherente(antes, buena)
    assert not lateral.lectura_girada_coherente(antes, mala)       # la confianza se desploma
    assert not lateral.lectura_girada_coherente(antes, de_lado)    # el giro no deja el texto horizontal
    assert not lateral.lectura_girada_coherente(antes, [])
