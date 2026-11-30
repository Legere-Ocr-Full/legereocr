"""Tablas giradas en una página derecha (tabla apaisada, cabecera vertical).

La página entera está derecha (el cuerpo manda: la compuerta de masa de ``motores.giro`` lo respeta) y una REGIÓN
de ella, una tabla impresa de lado, trae casi todas sus líneas verticales. El reconocedor ya las lee de pie (las
tumba y verifica el volteo), pero SLANet recibe el recorte de lado y devuelve una rejilla sin sentido. Aquí se
detecta esa región, se gira su recorte con el mismo verificador de orientación de la página (90 contra 270 por
lectura), se vuelve a leer con líneas horizontales y se extrae la tabla del recorte girado. La geometría se
devuelve al marco de la página con un giro entero exacto (sin escala ni deskew: el recorte sale de la imagen ya
corregida).

Kill-switch: ``LEGERE_TABLAS_GIRO=0``.
"""

from __future__ import annotations
from .. import _entorno

import dataclasses
import os

import numpy as np

RATIO_VERTICAL = 1.5        # alto/ancho de una línea para contarla vertical (el mismo del recorte de línea)
MIN_LINEAS_VERTICALES = 6   # evidencia mínima dentro de la región
FRACCION_VERTICAL_MIN = 0.5  # fracción de líneas de la región que deben ser verticales
MASA_VERTICAL_MIN = 0.85    # fracción de los CARACTERES de la región que están en líneas verticales (verificación giro90b)
MASA_VERTICAL_DESPUES_MAX = 0.15   # tras girar, la región debe quedar casi toda horizontal
CAIDA_CONFIANZA_MAX = 0.05  # la relectura girada no puede leer peor que la original por más de esto


def activo() -> bool:
    return _entorno.booleano("LEGERE_TABLAS_GIRO", True)


def _es_vertical(caja) -> bool:
    ancho = max(float(caja[2]) - float(caja[0]), 1.0)
    return (float(caja[3]) - float(caja[1])) / ancho >= RATIO_VERTICAL


def lineas_de_region(lineas, region) -> list:
    """Líneas cuyo centro cae dentro de ``region`` (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = region
    return [ln for ln in lineas
            if x0 <= (ln.caja[0] + ln.caja[2]) / 2 <= x1 and y0 <= (ln.caja[1] + ln.caja[3]) / 2 <= y1]


def region_girada(lineas, region) -> tuple[bool, int, int]:
    """(¿la región es una tabla de lado?, líneas verticales, líneas totales) según las líneas de la página."""
    dentro = [ln for ln in lineas_de_region(lineas, region) if ln.texto.strip()]
    verticales = sum(_es_vertical(ln.caja) for ln in dentro)
    return (verticales >= MIN_LINEAS_VERTICALES and verticales >= FRACCION_VERTICAL_MIN * len(dentro)
            and masa_vertical(dentro) >= MASA_VERTICAL_MIN, verticales, len(dentro))


def masa_vertical(lineas) -> float:
    """Fracción de los caracteres que están en líneas verticales (una tabla derecha con cabeceras verticales y pocas
    filas pasa la fracción por conteo de líneas, pero su masa de texto sigue siendo horizontal)."""
    total = sum(len(ln.texto.strip()) for ln in lineas)
    if not total:
        return 0.0
    return sum(len(ln.texto.strip()) for ln in lineas if _es_vertical(ln.caja)) / total


def lectura_girada_coherente(antes, despues) -> bool:
    """¿La relectura del recorte girado confirma el giro? Una tabla de lado de verdad queda toda horizontal y se lee
    igual o mejor; un falso disparo (tabla derecha con cabeceras verticales) deja la mayor parte del texto de lado y
    la confianza se desploma (medido: 0.98 → 0.65-0.73 contra una caída máxima de 0.025 en los positivos)."""
    def conf(lns):
        return sum(ln.confianza for ln in lns) / len(lns) if lns else 0.0
    antes = [ln for ln in antes if ln.texto.strip()]
    despues = [ln for ln in despues if ln.texto.strip()]
    if not despues:
        return False
    return (masa_vertical(despues) <= MASA_VERTICAL_DESPUES_MAX
            and conf(despues) >= conf(antes) - CAIDA_CONFIANZA_MAX)


def caja_a_original(caja, k: int, ancho: int, alto: int, desplazamiento=(0.0, 0.0)):
    """Caja (x0, y0, x1, y1) del recorte girado con ``np.rot90(recorte, k)`` → marco del recorte original + desplazamiento.

    ``ancho`` y ``alto`` son los del recorte ORIGINAL (antes de girar).
    """
    x0, y0, x1, y1 = (float(v) for v in caja)
    k %= 4
    puntos = []
    for xr, yr in ((x0, y0), (x1, y1)):
        if k == 0:
            xo, yo = xr, yr
        elif k == 1:
            xo, yo = ancho - yr, xr
        elif k == 2:
            xo, yo = ancho - xr, alto - yr
        else:
            xo, yo = yr, alto - xr
        puntos.append((xo, yo))
    dx, dy = desplazamiento
    return (min(p[0] for p in puntos) + dx, min(p[1] for p in puntos) + dy,
            max(p[0] for p in puntos) + dx, max(p[1] for p in puntos) + dy)


def tabla_a_pagina(tabla, k: int, ancho: int, alto: int, desplazamiento):
    """Copia de ``tabla`` con región y cajas de celda devueltas al marco de la página (giro inverso exacto)."""
    celdas = [dataclasses.replace(c, caja=caja_a_original(c.caja, k, ancho, alto, desplazamiento))
              for c in tabla.celdas]
    verificacion = dict(tabla.verificacion)
    verificacion["girada"] = {"k": k % 4}
    return dataclasses.replace(tabla, region=caja_a_original(tabla.region, k, ancho, alto, desplazamiento),
                               celdas=celdas, verificacion=verificacion)


def celdas_con_texto(tabla) -> int:
    return sum(1 for c in tabla.celdas if c.texto.strip())
