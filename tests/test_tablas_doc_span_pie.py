"""Un span de SLANet sobre columnas vacías se encoge a la columna del texto; la última fila recortada recupera su texto."""
from types import SimpleNamespace

from legereocr.salidas import tablas_doc
from legereocr.tipos import Linea, Palabra

FX = [0, 100, 200, 300, 400, 500]


def _celda(fila, col, cs, caja, texto=""):
    return SimpleNamespace(fila=fila, columna=col, rowspan=1, colspan=cs, caja=caja, texto=texto,
                           confianza=0.9, es_encabezado=False)


def _linea(texto, x0, y0, x1, y1):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.9,
                 palabras=[Palabra(texto=texto, caja=(x0, y0, x1, y1), confianza=0.9)])


def _tabla(celdas, region_abajo):
    return SimpleNamespace(celdas=celdas, n_filas=max(c.fila for c in celdas) + 1, n_columnas=5, dudosa=False,
                           region=(0, 0, 500, region_abajo))


def _base():
    celdas = [_celda(0, k, 1, (FX[k], 0, FX[k + 1], 50), f"h{k}") for k in range(5)]
    celdas += [_celda(1, k, 1, (FX[k], 50, FX[k + 1], 100), f"d{k}") for k in range(5)]
    return celdas


def test_span_sobre_columnas_vacias_se_encoge_a_la_del_texto():
    celdas = _base() + [_celda(2, 0, 4, (0, 100, 400, 150), "Subtotal"), _celda(2, 4, 1, (400, 100, 500, 150), "$ 1")]
    lineas = [_linea("Subtotal", 320, 110, 380, 140), _linea("$ 1", 420, 110, 480, 140)]
    td = tablas_doc._desde_nivel3(_tabla(celdas, 150), lineas, None)
    rot = next(c for c in td.celdas if c.texto == "Subtotal")
    assert (rot.columna, rot.colspan) == (3, 1)
    assert rot.caja[0] == FX[3] and rot.caja[2] == FX[4]


def test_titulo_que_abarca_toda_la_tabla_no_se_toca():
    celdas = [_celda(0, 0, 5, (0, 0, 500, 50), "Titulo")] + [_celda(1, k, 1, (FX[k], 50, FX[k + 1], 100), "x") for k in range(5)]
    td = tablas_doc._desde_nivel3(_tabla(celdas, 100), [_linea("Titulo", 220, 10, 280, 40)], None)
    assert next(c for c in td.celdas if c.texto == "Titulo").colspan == 5


def test_span_con_texto_que_cruza_fronteras_no_se_toca():
    celdas = _base() + [_celda(2, 0, 4, (0, 100, 400, 150), "Nota larga"), _celda(2, 4, 1, (400, 100, 500, 150), "")]
    td = tablas_doc._desde_nivel3(_tabla(celdas, 150), [_linea("Nota larga", 150, 110, 250, 140)], None)
    assert next(c for c in td.celdas if c.texto == "Nota larga").colspan == 4


def test_ultima_fila_recortada_recoge_su_texto():
    celdas = _base() + [_celda(2, 3, 1, (300, 100, 400, 116), "TOTAL"), _celda(2, 4, 1, (400, 100, 500, 116), "$ 9")]
    lineas = [_linea("TOTAL", 320, 108, 380, 150), _linea("$ 9", 420, 108, 480, 150)]
    td = tablas_doc._desde_nivel3(_tabla(celdas, 116), lineas, None)
    c = next(c for c in td.celdas if c.texto == "TOTAL")
    assert c.caja[3] >= 150 and any(ln.palabras for ln in c.lineas)
    assert td.fronteras_y[-1] >= 150
