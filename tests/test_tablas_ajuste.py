"""Desempate de una discrepancia entre motores por el ajuste de cada rejilla al OCR (``tablas.ajuste``)."""
from legereocr.salidas.estructura_tabla import CeldaVisual, TablaVisual
from legereocr.tablas import Celda, Tabla
from legereocr.tablas.ajuste import ajuste
from legereocr.tablas.consenso import combinar
from legereocr.tipos import Linea, Palabra

REGION = (0.0, 0.0, 300.0, 330.0)
FILAS = 10
ALTO = 30.0


def _lineas():
    """10 renglones x 3 columnas, cada texto una línea del OCR (como DBNet en una tabla)."""
    salida = []
    for f in range(FILAS):
        for c in range(3):
            caja = (c * 100 + 5.0, f * ALTO + 6.0, c * 100 + 95.0, f * ALTO + 24.0)
            salida.append(Linea(texto=f"t{f}{c}", caja=caja, confianza=0.99,
                                palabras=[Palabra(texto=f"t{f}{c}", caja=caja, confianza=0.99)]))
    return salida


def _visual_fundida():
    """Líneas reales solo vieron la cabecera y un recuadro enorme con TODAS las filas dentro."""
    celdas = [CeldaVisual(caja=(c * 100.0, 0.0, c * 100.0 + 100, ALTO), fila=0, columna=c) for c in range(3)]
    celdas.append(CeldaVisual(caja=(0.0, ALTO, 300.0, 330.0), fila=1, columna=0, colspan=3))
    for c in celdas:
        c.palabras = [Palabra(texto="x", caja=c.caja, confianza=0.99)]
    return TablaVisual(caja=REGION, n_filas=2, n_columnas=3, celdas=celdas,
                       fronteras_x=[0, 100, 200, 300], fronteras_y=[0, ALTO, 330])


def _slanet_bien():
    celdas = [Celda(fila=f, columna=c, rowspan=1, colspan=1,
                    caja=(c * 100.0, f * ALTO, c * 100.0 + 100, f * ALTO + ALTO), texto=f"t{f}{c}",
                    confianza=0.9, conf_estructura=0.9, conf_ocr=0.9, es_encabezado=f == 0)
              for f in range(FILAS) for c in range(3)]
    return Tabla(region=REGION, confianza_region=0.8, n_filas=FILAS, n_columnas=3, celdas=celdas,
                 encabezados=["a", "b", "c"], registros=[], dudosa=False, motivo_dudosa="",
                 verificacion={"confianza_estructura": 0.9})


def test_ajuste_premia_la_rejilla_que_parte_las_filas():
    lineas = _lineas()
    assert ajuste(_slanet_bien().celdas, lineas, REGION) > 0.9
    assert ajuste(_visual_fundida().celdas, lineas, REGION) < 0.4


def test_discrepancia_elige_la_rejilla_que_ajusta_al_ocr():
    finales = combinar([_slanet_bien()], [_visual_fundida()], _lineas())
    assert len(finales) == 1
    assert (finales[0].n_filas, finales[0].n_columnas) == (FILAS, 3)
    assert finales[0].dudosa and "sin consenso" in finales[0].motivo_dudosa


def test_sin_lineas_o_con_kill_switch_se_conserva_el_criterio_anterior(monkeypatch):
    anterior = combinar([_slanet_bien()], [_visual_fundida()])
    assert anterior[0].n_filas == 2                      # sin OCR a mano gana la de mayor calidad interna (líneas)
    monkeypatch.setenv("LEGERE_TABLAS_AJUSTE", "0")
    assert combinar([_slanet_bien()], [_visual_fundida()], _lineas())[0].n_filas == 2


def test_columnas_fusionadas_penalizan():
    lineas = _lineas()
    una_col = [Celda(fila=f, columna=0, rowspan=1, colspan=1, caja=(0.0, f * ALTO, 300.0, f * ALTO + ALTO),
                     texto="t", confianza=0.9, conf_estructura=0.9, conf_ocr=0.9, es_encabezado=False)
               for f in range(FILAS)]
    assert ajuste(una_col, lineas, REGION) < ajuste(_slanet_bien().celdas, lineas, REGION)


# ---------------------------------------------------------------- F3: marco de gráfico
from types import SimpleNamespace

from legereocr.salidas.tablas_doc import _sin_marcos_de_grafico


def _marco_de_grafico(columnas=1):
    ancho = 300.0 / columnas
    celdas = [CeldaVisual(caja=(c * ancho, 0.0, c * ancho + ancho, 300.0), fila=0, columna=c) for c in range(columnas)]
    return TablaVisual(caja=(0.0, 0.0, 300.0, 300.0), n_filas=1, n_columnas=columnas, celdas=celdas,
                       fronteras_x=[c * ancho for c in range(columnas + 1)], fronteras_y=[0, 300])


def _ejes():
    """Etiquetas de ejes: valores apilados a la izquierda y fechas a la misma altura abajo."""
    return [Linea(texto=t, caja=c, confianza=0.9, palabras=[])
            for t, c in (("2000", (5.0, 20.0, 45.0, 40.0)), ("1000", (5.0, 120.0, 45.0, 140.0)),
                         ("06/03", (60.0, 270.0, 110.0, 290.0)), ("06/02", (200.0, 270.0, 250.0, 290.0)))]


def test_marco_de_grafico_de_una_columna_no_es_tabla():
    pagina = SimpleNamespace(graficos=[(0.0, 0.0, 310.0, 310.0)], lineas=_ejes())
    assert _sin_marcos_de_grafico([_marco_de_grafico()], pagina) == []


def test_sin_region_de_grafico_o_con_varias_columnas_la_rejilla_se_queda(monkeypatch):
    tv = _marco_de_grafico()
    assert _sin_marcos_de_grafico([tv], SimpleNamespace(graficos=[], lineas=_ejes())) == [tv]
    dos = _marco_de_grafico(columnas=2)
    pagina = SimpleNamespace(graficos=[(0.0, 0.0, 310.0, 310.0)], lineas=_ejes())
    assert _sin_marcos_de_grafico([dos], pagina) == [dos]
    monkeypatch.setenv("LEGERE_TABLAS_GRAFICOS", "0")
    assert _sin_marcos_de_grafico([tv], pagina) == [tv]


def test_una_columna_de_texto_corrido_en_una_figura_no_se_quita():
    parrafo = [Linea(texto=f"renglon {i}", caja=(10.0, 10.0 + 30 * i, 280.0, 30.0 + 30 * i), confianza=0.9,
                     palabras=[]) for i in range(8)]
    pagina = SimpleNamespace(graficos=[(0.0, 0.0, 310.0, 310.0)], lineas=parrafo)
    tv = _marco_de_grafico()
    assert _sin_marcos_de_grafico([tv], pagina) == [tv]


# ---------------------------------------------------------------- I: «16,500» es miles
def test_coma_y_tres_cifras_sin_otra_pista_es_miles():
    from legereocr.salidas.excel import tipar_columna, tipar_valor
    assert tipar_valor("16,500")[0] == 16500
    assert [v for v, _ in tipar_columna(["16,500", "13,000", "4,500", "50,000"])] == [16500, 13000, 4500, 50000]
    assert tipar_valor("$16,500")[0] == 16500
    assert tipar_valor("1,234,567")[0] == 1234567


def test_coma_decimal_y_cero_a_la_izquierda_siguen_siendo_decimales():
    from legereocr.salidas.excel import tipar_columna, tipar_valor
    assert tipar_valor("0,500")[0] == 0.5
    assert tipar_valor("1,5")[0] == 1.5
    assert tipar_valor("16,50")[0] == 16.5
    assert tipar_valor("1.234,500")[0] == 1234.5
    # una columna con decimales es (coma, 2 cifras) manda sobre la coma de tres cifras
    assert [v for v, _ in tipar_columna(["1.234,50", "2,25"])] == [1234.5, 2.25]


# ---------------------------------------------------------------- F4: filas fusionadas
from legereocr.tablas.cruce import PalabraEnTabla
from legereocr.tablas.estructura import CeldaEstructura
from legereocr.tablas.filas import partir_filas


def _p(texto, y0, y1, x0=10.0, linea=0):
    return PalabraEnTabla(texto, (x0, y0, x0 + 50.0, y1), 0.99, linea)


def _rejilla_ticket(izq, der):
    celdas = [CeldaEstructura(fila=0, columna=0, caja=(0, 0, 100, 100)),
              CeldaEstructura(fila=0, columna=1, caja=(100, 0, 200, 100)),
              CeldaEstructura(fila=1, columna=0, caja=(0, 100, 100, 130)),
              CeldaEstructura(fila=1, columna=1, caja=(100, 100, 200, 130))]
    cajas = [c.caja for c in celdas]
    return celdas, cajas, [izq, der, [_p("TOTAL", 105, 125, linea=9)], [_p("45", 105, 125, 110, 10)]], 2


def test_fila_con_dos_lineas_alineadas_entre_columnas_se_parte_en_dos():
    izq = [_p("A", 10, 40, linea=0), _p("B", 50, 80, linea=1)]
    der = [_p("1", 12, 42, 110, 2), _p("2", 52, 82, 110, 3)]
    celdas, cajas, por, n = partir_filas(*_rejilla_ticket(izq, der))
    assert n == 3 and len(celdas) == 6
    assert sorted((c.fila, c.columna) for c in celdas) == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    textos = {(c.fila, c.columna): " ".join(p.texto for p in g) for c, g in zip(celdas, por)}
    assert textos[(0, 0)] == "A" and textos[(1, 0)] == "B" and textos[(1, 1)] == "2" and textos[(2, 0)] == "TOTAL"


def test_parrafo_envuelto_junto_a_una_linea_no_se_parte():
    izq = [_p("A", 10, 40, linea=0), _p("B", 50, 80, linea=1)]
    der = [_p("1", 12, 42, 110, 2)]
    celdas, cajas, por, n = partir_filas(*_rejilla_ticket(izq, der))
    assert n == 2 and len(celdas) == 4


def test_lineas_desalineadas_entre_columnas_no_se_parten():
    izq = [_p("A", 10, 40, linea=0), _p("B", 50, 80, linea=1)]
    der = [_p("1", 30, 60, 110, 2), _p("2", 70, 98, 110, 3)]       # cada una a caballo de dos lineas de la izquierda
    assert partir_filas(*_rejilla_ticket(izq, der))[3] == 2


def test_kill_switch_de_partir_filas(monkeypatch):
    from legereocr.tablas import filas
    monkeypatch.setenv("LEGERE_TABLAS_PARTIR_FILAS", "0")
    assert not filas.activo()


def test_parrafo_envuelto_en_las_dos_columnas_no_se_parte():
    """Respuestas largas que se envuelven a la vez en dos columnas: las líneas están alineadas pero son UNA fila."""
    izq = [PalabraEnTabla("Have you decided which book to", (2.0, 10.0, 96.0, 40.0), 0.99, 0),
           PalabraEnTabla("write about yet?", (2.0, 50.0, 50.0, 80.0), 0.99, 1)]
    der = [PalabraEnTabla("Yes, I have. I've already finished", (102.0, 12.0, 196.0, 42.0), 0.99, 2),
           PalabraEnTabla("it was good.", (102.0, 52.0, 150.0, 82.0), 0.99, 3)]
    assert partir_filas(*_rejilla_ticket(izq, der))[3] == 2


def test_acentos_sueltos_de_formula_no_se_parten():
    """«∼h» sobre «V1 = 0» en tres columnas: líneas alineadas, pero son símbolos y no filas."""
    izq = [PalabraEnTabla("∼h", (2.0, 10.0, 30.0, 35.0), 0.9, 0), PalabraEnTabla("V1 = 0", (2.0, 50.0, 90.0, 80.0), 0.9, 1)]
    der = [PalabraEnTabla("∼h", (102.0, 10.0, 130.0, 35.0), 0.9, 2), PalabraEnTabla("V2 = 0", (102.0, 50.0, 190.0, 80.0), 0.9, 3)]
    assert partir_filas(*_rejilla_ticket(izq, der))[3] == 2


def test_rejilla_que_funde_dos_tablas_del_otro_motor_pierde_aunque_ajuste_mejor():
    # SLANet dibuja una sola tabla sobre dos tablas de líneas: gana la de líneas aunque el ajuste favorezca a SLANet
    otra = TablaVisual(caja=(10.0, 40.0, 290.0, 100.0), n_filas=1, n_columnas=1,
                       celdas=[CeldaVisual(caja=(10.0, 40.0, 290.0, 100.0), fila=0, columna=0)],
                       fronteras_x=[10, 290], fronteras_y=[40, 100])
    finales = combinar([_slanet_bien()], [_visual_fundida(), otra], _lineas())
    assert any(t.n_filas == 2 and t.dudosa for t in finales)
    assert not any(t.n_filas == FILAS for t in finales)
