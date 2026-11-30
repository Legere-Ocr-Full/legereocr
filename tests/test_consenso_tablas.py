"""Consenso de dos motores de estructura (``tablas.consenso``) — reglas puras.

Sin ONNX: se construyen ``TablaVisual`` (motor de líneas) y ``Tabla`` (SLANet)
sintéticas y se verifica la política medida en corpus real (piloto ago 2026):
acuerdo → gana líneas; solo-líneas de calidad → rescatada; rejilla-monstruo →
muere; opinión-ruido → no vuelve dudoso al otro motor; discrepancia real →
dudosa honesta; primera fila numérica → tabla sin encabezados (``col_N``).
"""

import pytest

from legereocr.salidas.estructura_tabla import CeldaVisual, TablaVisual
from legereocr.tablas import Celda, Tabla
from legereocr.tablas.consenso import combinar, consenso_activo, tabla_desde_visual
from legereocr.tipos import Palabra


def _palabra(texto, caja, conf=0.98):
    return Palabra(texto=texto, caja=caja, confianza=conf)


def _visual_regular(x0=100.0, y0=100.0, ancho=300.0, alto=120.0,
                    filas=3, cols=3, textos=None):
    """Rejilla regular filas×cols con una palabra por celda."""
    celdas = []
    dx, dy = ancho / cols, alto / filas
    for f in range(filas):
        for c in range(cols):
            cx0, cy0 = x0 + c * dx, y0 + f * dy
            caja = (cx0, cy0, cx0 + dx, cy0 + dy)
            texto = (textos[f][c] if textos else f"c{f}{c}")
            palabras = ([_palabra(texto, (cx0 + 2, cy0 + 2, cx0 + dx - 2,
                                          cy0 + dy - 2))]
                        if texto else [])
            celdas.append(CeldaVisual(caja=caja, fila=f, columna=c,
                                      palabras=palabras))
    return TablaVisual(caja=(x0, y0, x0 + ancho, y0 + alto), n_filas=filas,
                       n_columnas=cols, celdas=celdas,
                       fronteras_x=[x0 + i * dx for i in range(cols + 1)],
                       fronteras_y=[y0 + i * dy for i in range(filas + 1)])


def _tabla_slanet(region, filas, cols, dudosa=False, conf_estructura=0.9):
    celdas = [Celda(fila=f, columna=c, rowspan=1, colspan=1,
                    caja=region, texto=f"s{f}{c}", confianza=0.9,
                    conf_estructura=0.9, conf_ocr=0.9,
                    es_encabezado=f == 0)
              for f in range(filas) for c in range(cols)]
    return Tabla(region=region, confianza_region=0.8, n_filas=filas,
                 n_columnas=cols, celdas=celdas,
                 encabezados=[f"H{c}" for c in range(cols)],
                 registros=[], dudosa=dudosa,
                 motivo_dudosa="x" if dudosa else "",
                 verificacion={"confianza_estructura": conf_estructura})


def test_acuerdo_gana_lineas_sin_dudosa():
    tv = _visual_regular()
    ts = _tabla_slanet((100, 100, 400, 220), 3, 3)
    finales = combinar([ts], [tv])
    assert len(finales) == 1
    tabla = finales[0]
    assert tabla.verificacion["consenso"] == "ambos"
    assert tabla.verificacion["motor"] == "lineas"
    assert not tabla.dudosa
    assert tabla.n_filas == 3 and tabla.n_columnas == 3


def test_solo_lineas_de_calidad_se_rescata():
    """El layout no vio la tabla (competencia de clases): las líneas la salvan."""
    tv = _visual_regular()
    finales = combinar([], [tv])
    assert len(finales) == 1
    assert finales[0].verificacion["consenso"] == "solo_lineas"
    assert not finales[0].dudosa


def test_rejilla_monstruo_muere():
    """Celdas ralas sobre una rejilla enorme (subrayados/firmas) no pasan."""
    celdas = [CeldaVisual(caja=(100 + c * 30, 100 + f * 20, 120 + c * 30,
                                115 + f * 20), fila=f * 3, columna=c * 3,
                          palabras=[])
              for f in range(4) for c in range(2)]
    monstruo = TablaVisual(caja=(100, 100, 500, 400), n_filas=14, n_columnas=14,
                           celdas=celdas, fronteras_x=[], fronteras_y=[])
    assert combinar([], [monstruo]) == []


def test_opinion_ruido_no_ensucia_slanet():
    """Una rejilla de líneas incoherente NO vuelve dudosa a la tabla SLANet."""
    celdas = [CeldaVisual(caja=(100, 100, 400, 220), fila=0, columna=c,
                          palabras=[])
              for c in range(8)] * 7             # 56 celdas en rejilla 1x8
    ruido = TablaVisual(caja=(100, 100, 400, 220), n_filas=1, n_columnas=8,
                        celdas=celdas, fronteras_x=[], fronteras_y=[])
    ts = _tabla_slanet((100, 100, 400, 220), 2, 3)
    finales = combinar([ts], [ruido])
    assert len(finales) == 1
    assert finales[0] is ts
    assert not finales[0].dudosa
    assert finales[0].verificacion["consenso"] == "solo_slanet"


def test_discrepancia_real_sale_dudosa():
    tv = _visual_regular(filas=5, cols=2)        # rejilla buena 5x2
    ts = _tabla_slanet((100, 100, 400, 220), 2, 6, conf_estructura=0.99)
    finales = combinar([ts], [tv])
    assert len(finales) == 1
    assert finales[0].dudosa
    assert "sin consenso" in finales[0].motivo_dudosa


def test_primera_fila_numerica_no_es_encabezado():
    """Tabla sin fila de cabecera (arranca en datos): registros COMPLETOS."""
    textos = [["GRUPO 1", "obra sur", "$100.200.300,00"],
              ["GRUPO 2", "obra norte", "$200.300.400,00"],
              ["GRUPO 3", "obra centro", "$300.400.500,00"]]
    tv = _visual_regular(filas=3, cols=3, textos=textos)
    tabla = tabla_desde_visual(tv, 0.9, "solo_lineas")
    assert tabla.encabezados == ["col_1", "col_2", "col_3"]
    assert len(tabla.registros) == 3             # NINGÚN registro se esconde
    assert tabla.registros[0]["col_3"] == "$100.200.300,00"


def test_primera_fila_de_palabras_si_es_encabezado():
    textos = [["ITEM", "DETALLE", "VALOR"],
              ["1", "obra sur", "$100.200.300,00"],
              ["2", "obra norte", "$200.300.400,00"]]
    tv = _visual_regular(filas=3, cols=3, textos=textos)
    tabla = tabla_desde_visual(tv, 0.9, "solo_lineas")
    assert tabla.encabezados == ["ITEM", "DETALLE", "VALOR"]
    assert len(tabla.registros) == 2


def test_kill_switch_apaga_consenso(monkeypatch):
    monkeypatch.setenv("LEGERE_TABLAS_CONSENSO", "0")
    assert not consenso_activo()
    monkeypatch.setenv("LEGERE_TABLAS_CONSENSO", "1")
    assert consenso_activo()
    monkeypatch.delenv("LEGERE_TABLAS_CONSENSO")
    assert consenso_activo()


def test_markdown_y_csv_de_tabla_visual_funcionan():
    """La Tabla derivada de líneas usa las MISMAS serializaciones del nivel 3."""
    textos = [["ITEM", "VALOR"], ["1", "$100"], ["2", "$200"]]
    tv = _visual_regular(filas=3, cols=2, textos=textos)
    tabla = tabla_desde_visual(tv, 0.9, "ambos")
    md = tabla.markdown()
    assert "| ITEM | VALOR |" in md and "| 1 | $100 |" in md
    assert "ITEM,VALOR" in tabla.csv()


def test_consenso_auto_se_apaga_en_fondo_no_blanco(monkeypatch):
    import numpy as np
    monkeypatch.delenv("LEGERE_TABLAS_CONSENSO", raising=False)
    blanca = np.full((200, 300, 3), 255, np.uint8)
    gris = np.full((200, 300, 3), 225, np.uint8)
    assert consenso_activo(gris)            # defecto: siempre encendido
    monkeypatch.setenv("LEGERE_TABLAS_CONSENSO", "auto")
    assert consenso_activo(blanca)
    assert not consenso_activo(gris)
    monkeypatch.setenv("LEGERE_TABLAS_CONSENSO", "1")
    assert consenso_activo(gris)
    monkeypatch.setenv("LEGERE_TABLAS_CONSENSO", "0")
    assert not consenso_activo(blanca)


def test_compuerta_min_celdas_deja_slanet_en_rejilla_chica(monkeypatch):
    from legereocr.tablas.consenso import consenso_min_celdas
    visual = _visual_regular(filas=3, cols=3)          # 9 celdas
    region = visual.caja
    monkeypatch.delenv("LEGERE_TABLAS_CONSENSO_MIN", raising=False)
    assert consenso_min_celdas() == 0
    assert combinar([_tabla_slanet(region, 3, 3)], [visual])[0].verificacion["consenso"] == "ambos"
    monkeypatch.setenv("LEGERE_TABLAS_CONSENSO_MIN", "10")
    assert consenso_min_celdas() == 10
    tabla = combinar([_tabla_slanet(region, 3, 3)], [visual])[0]
    assert tabla.verificacion["consenso"] == "solo_slanet" and tabla.celdas[0].texto == "s00"
    monkeypatch.setenv("LEGERE_TABLAS_CONSENSO_MIN", "9")      # justo en el umbral: sigue el consenso
    assert combinar([_tabla_slanet(region, 3, 3)], [visual])[0].verificacion["consenso"] == "ambos"


def test_compuerta_min_celdas_no_toca_el_rescate_solo_lineas(monkeypatch):
    monkeypatch.setenv("LEGERE_TABLAS_CONSENSO_MIN", "500")
    final = combinar([], [_visual_regular(filas=3, cols=3)])
    assert [t.verificacion["consenso"] for t in final] == ["solo_lineas"]


def test_compuerta_min_celdas_valor_invalido_es_sin_compuerta(monkeypatch):
    from legereocr.tablas.consenso import consenso_min_celdas
    monkeypatch.setenv("LEGERE_TABLAS_CONSENSO_MIN", "abc")
    assert consenso_min_celdas() == 0


def test_arbitro_bandas_lineas_coinciden_con_la_entera(monkeypatch):
    """Bandas dieron 20x3 pero la lectura entera (6x3) coincide con las líneas: con el árbitro, acuerdo; sin él, dudosa."""
    def _caso():
        ts = _tabla_slanet((100, 100, 400, 220), 20, 3)
        ts.verificacion["bandas_entera"] = [6, 3]
        return ts

    monkeypatch.delenv("LEGERE_TABLAS_BANDAS_ARBITRO", raising=False)
    sin = combinar([_caso()], [_visual_regular(filas=6, cols=3)])[0]
    assert sin.dudosa and "sin consenso" in sin.motivo_dudosa
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_ARBITRO", "1")
    con = combinar([_caso()], [_visual_regular(filas=6, cols=3)])[0]
    assert not con.dudosa and con.verificacion["consenso"] == "ambos" and con.n_filas == 6


def test_arbitro_bandas_no_actua_si_las_lineas_no_coinciden_con_la_entera(monkeypatch):
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_ARBITRO", "1")
    ts = _tabla_slanet((100, 100, 400, 220), 20, 3)
    ts.verificacion["bandas_entera"] = [12, 3]
    assert combinar([ts], [_visual_regular(filas=6, cols=3)])[0].dudosa
