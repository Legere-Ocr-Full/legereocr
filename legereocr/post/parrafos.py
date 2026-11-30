"""Párrafos por geometría y márgenes de página (geometría pura, sin dominio).

``partir_parrafos``: un bloque de texto corrido (líneas contiguas en orden de lectura) suele
traer varios párrafos fundidos, porque la capa relacional agrupa por hueco corto. Aquí se
parten donde el original los separa: hueco vertical mayor que el interlineado del bloque,
sangría de primera línea, o línea previa corta que cierra con puntuación final.

``texto_parrafo``: une las líneas de UN párrafo con desguionado conservador (guion de fin de
línea tras letra + siguiente en minúscula).

``es_margen``: cabeceras, pies y números de página (franja extrema de la página): no son
cuerpo del documento.
"""
from __future__ import annotations

import re
from statistics import median

from legereocr.tipos import Linea
from legereocr.tipos import _unir_renglones as unir_renglones  # una sola regla para todas las salidas

# Un hueco mayor que esta fracción de la altura de línea (y que el interlineado propio del
# bloque) abre párrafo nuevo.
FRACCION_HUECO_PARRAFO = 0.55
# Sangría de primera línea: alturas de línea respecto al borde izquierdo del bloque.
ALTURAS_SANGRIA = 1.2
# Línea previa «corta»: le faltan más de estas alturas para llegar al borde derecho del bloque.
ALTURAS_LINEA_CORTA = 3.0
# Franja superior/inferior de la página donde una línea suelta es cabecera o pie.
FRACCION_MARGEN = 0.055
_FIN_FRASE = (".", "?", "!", ":", ";", "…", "”", "\"")
_RE_NUMERO_PAGINA = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:p[áa]g(?:ina)?\.?\s*)?\d{1,4}(?:\s*(?:/|de|of)\s*\d{1,4})?(?:\s*[-–—])?\s*$",
    re.IGNORECASE)


def _alto(linea: Linea) -> float:
    return linea.caja[3] - linea.caja[1]


def partir_parrafos(lineas: list[Linea]) -> list[list[Linea]]:
    """Parte ``lineas`` (orden de lectura) en párrafos. Sin cambios si hay <= 1 línea."""
    if len(lineas) <= 1:
        return [list(lineas)] if lineas else []
    alto = median(_alto(ln) for ln in lineas)
    if alto <= 0:
        return [list(lineas)]
    izq = median(ln.caja[0] for ln in lineas)
    izq_min = min(ln.caja[0] for ln in lineas)
    der = max(ln.caja[2] for ln in lineas)
    huecos = [b.caja[1] - a.caja[3] for a, b in zip(lineas, lineas[1:])
              if 0 <= b.caja[1] - a.caja[3] < 2 * alto]
    interlineado = median(huecos) if huecos else 0.0
    umbral_hueco = max(FRACCION_HUECO_PARRAFO * alto, interlineado + 0.35 * alto)

    grupos: list[list[Linea]] = [[lineas[0]]]
    for previa, linea in zip(lineas, lineas[1:]):
        hueco = linea.caja[1] - previa.caja[3]
        nuevo = hueco > umbral_hueco
        sangrada = linea.caja[0] - izq_min > ALTURAS_SANGRIA * alto and linea.caja[0] - izq > 0.8 * alto
        if not nuevo and sangrada and previa.caja[0] - izq_min <= ALTURAS_SANGRIA * alto:
            nuevo = True
        if (not nuevo and der - previa.caja[2] > ALTURAS_LINEA_CORTA * alto
                and previa.texto.rstrip().endswith(_FIN_FRASE)):
            nuevo = True
        if nuevo:
            grupos.append([linea])
        else:
            grupos[-1].append(linea)
    return grupos


def texto_parrafo(lineas: list[Linea]) -> str:
    """Texto corrido de las líneas de un párrafo, des-guionado entre renglones."""
    resultado = ""
    for linea in lineas:
        resultado = unir_renglones(resultado, linea.texto.strip())
    return resultado


def es_margen(linea: Linea, alto_pagina: float) -> bool:
    """¿La línea cae entera en la franja superior o inferior de la página (cabecera, pie, folio)?"""
    if alto_pagina <= 0:
        return False
    return (linea.caja[3] <= FRACCION_MARGEN * alto_pagina
            or linea.caja[1] >= (1 - FRACCION_MARGEN) * alto_pagina)


def es_numero_pagina(texto: str) -> bool:
    """¿El texto es solo un folio («12», «- 3 -», «4 / 10»)?"""
    return bool(_RE_NUMERO_PAGINA.match(texto))
