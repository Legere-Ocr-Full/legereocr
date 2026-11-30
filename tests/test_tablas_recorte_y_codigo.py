"""Dos regresiones de tablas con geometría de un certificado presupuestal escaneado (texto inventado).

1. Una rejilla de líneas reales que cubre solo el centro de la región de la tabla (dejó fuera las columnas de los
   bordes) no puede ganarle a SLANet, que sí cubre toda la región: recortaba la tabla.
2. Un código partido en dos renglones dentro de una celda («...008.» / «02») no es una fila nueva aunque las demás
   celdas de la fila también traigan dos renglones alineados.
"""
from legereocr.salidas.estructura_tabla import CeldaVisual, TablaVisual
from legereocr.tablas import Celda, Tabla
from legereocr.tablas.consenso import combinar
from legereocr.tablas.cruce import PalabraEnTabla
from legereocr.tablas.estructura import CeldaEstructura
from legereocr.tablas.filas import partir_filas
from legereocr.tipos import Linea, Palabra

REGION = (300.0, 1230.0, 2090.0, 1940.0)
ANCHOS = [0, 340, 560, 720, 880, 1040, 1300, 1500, 1700, 1790]      # 9 columnas, de 300 a 2090 (offset)
TEXTOS = ["OBJ A", "DESCRIPCION B", "UNIDAD", "FUENTE", "SECTOR", "INDICADOR", "CODIGO", "CPC", "VALOR"]
FILAS_Y = [1230.0, 1320.0, 1890.0, 1940.0]


def _x(c):
    return 300.0 + ANCHOS[c]


def _lineas():
    """Encabezado de una línea por columna; fila alta con renglones apilados en cada columna (cuántos varía) y total."""
    salida = []

    def poner(t, c, y0, y1):
        caja = (_x(c) + 8.0, y0, _x(c + 1) - 8.0, y1)
        salida.append(Linea(texto=t, caja=caja, confianza=0.99,
                            palabras=[Palabra(texto=t, caja=caja, confianza=0.99)]))

    for c in range(9):
        poner(TEXTOS[c], c, 1250.0, 1290.0)
    renglones = [4, 14, 2, 2, 2, 7, 12, 3, 1]
    for c, n in enumerate(renglones):
        for i in range(n):
            poner(f"dato{c}{i}", c, 1340.0 + 38.0 * i, 1370.0 + 38.0 * i)
    poner("TOTAL", 7, 1900.0, 1930.0)
    poner("monto", 8, 1900.0, 1930.0)
    return salida


def _slanet():
    celdas = [Celda(fila=f, columna=c, rowspan=1, colspan=1,
                    caja=(_x(c), FILAS_Y[f], _x(c + 1), FILAS_Y[f + 1]), texto=f"s{f}{c}", confianza=0.9,
                    conf_estructura=0.9, conf_ocr=0.9, es_encabezado=f == 0)
              for f in range(3) for c in range(9)]
    return Tabla(region=REGION, confianza_region=0.95, n_filas=3, n_columnas=9, celdas=celdas,
                 encabezados=TEXTOS, registros=[], dudosa=False, motivo_dudosa="",
                 verificacion={"confianza_estructura": 0.9})


def _visual_central():
    """Las líneas reales solo cierran las columnas 2..7 y dos filas: rejilla de 2x5 con huecos."""
    x0, x1 = _x(2), _x(7)
    celdas = []
    for f in range(2):
        for c in range(5):
            if f == 1 and c in (0, 2, 3):
                continue
            caja = (_x(2 + c), FILAS_Y[f], _x(3 + c), FILAS_Y[f + 1] if f == 0 else 1890.0)
            celdas.append(CeldaVisual(caja=caja, fila=f, columna=c,
                                      palabras=[Palabra(texto=f"v{f}{c}", caja=caja, confianza=0.99)]))
    return TablaVisual(caja=(x0, 1240.0, x1, 1890.0), n_filas=2, n_columnas=5, celdas=celdas,
                       fronteras_x=[_x(2 + i) for i in range(6)], fronteras_y=[1240.0, 1320.0, 1890.0])


def test_rejilla_de_lineas_que_deja_fuera_las_columnas_de_los_bordes_no_recorta_la_tabla():
    finales = combinar([_slanet()], [_visual_central()], _lineas())
    assert len(finales) == 1
    assert finales[0].region == REGION and finales[0].n_columnas == 9


def test_rejilla_de_lineas_que_cubre_la_tabla_sigue_pudiendo_ganar():
    """La guarda no apaga el consenso: con las líneas dentro de la rejilla de líneas, esta sigue siendo elegible."""
    lineas = [l for l in _lineas() if _x(2) <= l.caja[0] and l.caja[2] <= _x(7)]
    finales = combinar([_slanet()], [_visual_central()], lineas)
    assert len(finales) == 1 and finales[0].n_columnas == 5


# ----------------------------------------------------------------------------- código partido en dos renglones
def _p(texto, y0, y1, x0, linea, ancho=50.0):
    return PalabraEnTabla(texto, (x0, y0, x0 + ancho, y1), 0.99, linea)


def _fila(primero_codigo, segundo_codigo):
    celdas = [CeldaEstructura(fila=0, columna=c, caja=(c * 200.0, 0, c * 200.0 + 200.0, 100)) for c in range(4)]
    cajas = [c.caja for c in celdas]
    por = [
        [_p(primero_codigo, 10, 40, 5.0, 0), _p(segundo_codigo, 50, 80, 5.0, 1, 20.0)],
        [_p("Servicios", 12, 42, 205.0, 2), _p("generales", 52, 82, 205.0, 3)],
        [_p("22", 11, 41, 405.0, 4), _p("EDUCACION", 51, 81, 405.0, 5)],
        [_p("1.3.1", 10, 40, 605.0, 6), _p("RETIROS", 50, 80, 605.0, 7)],
    ]
    return celdas, cajas, por, 1


def test_codigo_partido_en_dos_renglones_no_se_parte_en_dos_filas():
    celdas, cajas, por, n = partir_filas(*_fila("2.3.2.008.", "02"))
    assert n == 1 and len(celdas) == 4


def test_codigo_con_guion_al_final_y_continuacion_numerica_no_se_parte():
    assert partir_filas(*_fila("2.3.2.008-", "02-17"))[3] == 1


def test_renglones_alineados_sin_continuacion_de_codigo_se_siguen_partiendo():
    celdas, cajas, por, n = partir_filas(*_fila("ITEM A", "ITEM B"))
    assert n == 2 and len(celdas) == 8


def test_rejilla_de_lineas_que_separa_tablas_contiguas_no_se_descarta_por_recorte():
    """Si SLANet cubre entera OTRA tabla de líneas (fundió dos tablas), la guarda de recorte no actúa."""
    otra = TablaVisual(caja=(300.0, 1900.0, 2090.0, 1935.0), n_filas=1, n_columnas=1,
                       celdas=[CeldaVisual(caja=(300.0, 1900.0, 2090.0, 1935.0), fila=0, columna=0,
                                           palabras=[Palabra(texto="x", caja=(310.0, 1905.0, 400.0, 1930.0),
                                                             confianza=0.99)])],
                       fronteras_x=[300.0, 2090.0], fronteras_y=[1900.0, 1935.0])
    finales = combinar([_slanet()], [_visual_central(), otra], _lineas())
    assert not any(t.n_columnas == 9 for t in finales)
