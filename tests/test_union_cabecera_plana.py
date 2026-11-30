"""Cabecera repetida entre páginas cuando la red de estructura parte las columnas distinto (tablas sin rayas). Sintético."""
from __future__ import annotations

from types import SimpleNamespace

from legereocr.post import union_paginas as up
from legereocr.salidas.tablas_doc import CeldaDoc
from legereocr.tipos import Documento, Pagina, Transformacion

W, H = 1000, 1400


def _tabla(filas, y0, xs, consenso="solo_slanet"):
    celdas = [CeldaDoc(fila=i, columna=j, caja=(xs[j], y0 + i * 40, xs[j + 1], y0 + (i + 1) * 40), texto=t)
              for i, fila in enumerate(filas) for j, t in enumerate(fila)]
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


def _primera(cabecera):
    return _tabla([["Zona", "Concepto", "Peso"]] + _cuerpo(1, 13), 1300 - 40 * 13, [100, 300, 600, 900])


def _segunda(cabecera):
    # 2 columnas: la red fundió las dos primeras
    filas = ([cabecera] if cabecera else []) + [[f"Zona {n} Concepto {n}", f"{n * 1000},50"] for n in range(13, 20)]
    return _tabla(filas, 120, [100, 500, 900])


def test_cabecera_repetida_con_otro_numero_de_columnas_une():
    # «Zona Concepto» + «Peso» (2 columnas) repite «Zona | Concepto | Peso» (3): mismo texto, columnas partidas distinto
    r = up.analizar(_doc(_primera(None), _segunda(["Zona Concepto", "Peso"])))
    assert r["tablas"][0]["paginas"] == [0, 1]
    assert r["tablas"][0]["cabecera_repetida"] is True


def test_cabecera_parecida_pero_distinta_no_basta():
    r = up.analizar(_doc(_primera(None), _segunda(["Zona Concepto neto", "Pesos"])))
    assert r["tablas"] == []


def test_con_rayas_la_cabecera_plana_no_une():
    t1 = _tabla([["Zona", "Concepto", "Peso"]] + _cuerpo(1, 13), 1300 - 40 * 13, [100, 300, 600, 900], "ambos")
    t2 = _tabla([["Zona Concepto", "Peso"]] + [[f"Zona {n} Concepto {n}", f"{n * 1000},50"] for n in range(13, 20)],
                120, [100, 500, 900], "ambos")
    assert up.analizar(_doc(t1, t2))["tablas"] == []
