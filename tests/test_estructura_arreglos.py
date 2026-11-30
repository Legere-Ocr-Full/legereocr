"""Arreglos de la verificación independiente de Estructura: unión de tablas sin rayas, niveles de título medidos,
compuestos con guion y cabecera de tabla pegada a un párrafo. Todo sintético."""
from __future__ import annotations

from types import SimpleNamespace

from legereocr.post import union_paginas as up
from legereocr.post.titulos import Observacion, construir, ratio_medido
from legereocr.salidas.tablas_doc import CeldaDoc
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

W, H = 1000, 1400


def _linea(texto, x0=100, y0=100, alto=24):
    palabras = [Palabra(t, (x0 + 60 * i, y0, x0 + 60 * i + 50, y0 + alto), 0.99) for i, t in enumerate(texto.split())]
    return Linea(texto=texto, caja=(x0, y0, x0 + 60 * len(palabras), y0 + alto), confianza=0.99, palabras=palabras)


# ------------------------------------------------------------------ unión de tablas sin rayas
def _tabla(filas, y0, xs, consenso):
    celdas = []
    for i, fila in enumerate(filas):
        for j, t in enumerate(fila):
            celdas.append(CeldaDoc(fila=i, columna=j, caja=(xs[j], y0 + i * 40, xs[j + 1], y0 + (i + 1) * 40), texto=t))
    return SimpleNamespace(region=(xs[0], y0, xs[-1], y0 + 40 * len(filas)), n_filas=len(filas), n_columnas=len(xs) - 1,
                           celdas=celdas, verificacion={"consenso": consenso})


def _doc(t1, t2):
    def pag(i, tablas):
        p = Pagina(indice=i, ancho=W, alto=H, lineas=[], transformacion=Transformacion())
        p.tablas = tablas
        return p
    return Documento(paginas=[pag(0, [t1]), pag(1, [t2])], ruta="x.pdf", version_pipeline="t")


def _cuerpo(desde, hasta):
    return [[f"Zona {n}", f"Concepto {n}", f"{n * 1000},50"] for n in range(desde, hasta)]


def test_cabecera_con_texto_de_mas_cuenta_como_repetida():
    assert up._fila_igual(["proyecto alcance Concepto", "Importe"], ["Concepto", "Importe"])
    assert not up._fila_igual(["Zona", "Peso"], ["Concepto", "Importe"])


def test_tablas_sin_rayas_con_otro_numero_de_columnas_se_unen_por_la_forma_de_las_filas():
    # la red de estructura fundió dos columnas en la segunda página: 3 columnas -> 2
    t1 = _tabla([["Zona", "Concepto", "Peso"]] + _cuerpo(1, 13), 1300 - 40 * 13, [100, 300, 600, 900], "solo_slanet")
    t2 = _tabla([[f"Zona {n} Concepto {n}", f"{n * 1000},50"] for n in range(13, 20)], 120, [100, 500, 900], "solo_slanet")
    assert up.analizar(_doc(t1, t2))["tablas"][0]["paginas"] == [0, 1]


def test_con_rayas_otro_numero_de_columnas_sigue_sin_unir():
    t1 = _tabla([["Zona", "Concepto", "Peso"]] + _cuerpo(1, 13), 1300 - 40 * 13, [100, 300, 600, 900], "ambos")
    t2 = _tabla([[f"Zona {n} Concepto {n}", f"{n * 1000},50"] for n in range(13, 20)], 120, [100, 500, 900], "ambos")
    assert up.analizar(_doc(t1, t2))["tablas"] == []


def test_fronteras_que_bailan_se_toleran_solo_sin_rayas():
    cab = [["Zona", "Concepto", "Peso"]]
    for consenso, une in (("solo_slanet", True), ("ambos", False)):
        t1 = _tabla(cab + _cuerpo(1, 13), 1300 - 40 * 13, [100, 300, 600, 900], consenso)
        t2 = _tabla(_cuerpo(13, 20), 120, [100, 390, 690, 900], consenso)
        assert bool(up.analizar(_doc(t1, t2))["tablas"]) is une


# ------------------------------------------------------------------ niveles de título medidos
def test_ratio_medido_deshace_la_compresion_de_la_caja():
    assert abs(ratio_medido(1.0, 1.0) - 1.0) < 1e-9
    assert abs(ratio_medido(1.6, 1.0) - 2.0) < 1e-9
    assert ratio_medido(1.0, 0.0) == 1.0


def test_tres_clases_medidas_con_ruido_dan_tres_niveles():
    # cajas medidas de títulos 2.0 / 1.5 / 1.2 veces el cuerpo, con ruido de ±0.08
    medidas = [1.62, 1.55, 1.30, 1.27, 1.09, 1.10]
    from legereocr.post.titulos import SALTO_CLASE_MEDIDO
    obs = [Observacion(f"T{i}", ratio_medido(m, 1.0)) for i, m in enumerate(medidas)]
    esc = construir(obs, None, SALTO_CLASE_MEDIDO)
    assert [esc.nivel(o.texto, o.ratio) for o in obs] == [1, 1, 2, 2, 3, 3]


# ------------------------------------------------------------------ compuestos con guion
