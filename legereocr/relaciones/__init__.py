"""Capa relacional: del texto suelto a bloques y campos relacionados.

Consume el JSON canónico — geometría pura, sin inferencia nueva, sin dominio:

- nivel 1 (``bloques.agrupar``): líneas → ``Bloque`` tipados (parrafo,
  titulo, lista, tabla, campo_formulario);
- nivel 2 (``campos.detectar_campos``): parejas etiqueta → valor (``Campo``);
- nivel 3 (tablas como registros) lo aporta el módulo de tablas: aquí solo
  viaja su campo opcional ``Pagina.tablas`` hacia las salidas.

``extraer`` rellena los campos OPCIONALES ``Pagina.bloques`` y
``Pagina.campos`` (default ``[]`` — contrato congelado intacto).
``Legere.analizar`` lo aplica por defecto tras el pipeline (costo ~ms por
página, puro Python); ``LEGERE_RELACIONES=0`` lo apaga.
"""

from __future__ import annotations

from legereocr.post import lineas_confiables
from legereocr.relaciones.bloques import agrupar
from legereocr.relaciones.campos import detectar_campos
from legereocr.tipos import Documento, Pagina

__all__ = ["agrupar", "de_pagina", "detectar_campos", "extraer", "extraer_pagina"]


def extraer(doc: Documento) -> Documento:
    """Rellena ``bloques`` y ``campos`` de cada página del documento (en sitio).

    Solo considera las líneas CONFIABLES (misma política que ``texto()`` y
    ``layout_texto``: el ruido bajo el umbral no fabrica bloques ni campos);
    las páginas sin geometría útil (nativas, vacías, con error) quedan con
    listas vacías. Devuelve el MISMO ``Documento`` por comodidad de encadenado.
    """
    for pagina in doc.paginas:
        extraer_pagina(pagina)
    return doc


def extraer_pagina(pagina: Pagina) -> Pagina:
    """``extraer`` de una sola página (en sitio); idempotente."""
    pagina.bloques = agrupar(lineas_confiables(pagina), pagina.ancho, pagina.alto)
    pagina.campos = detectar_campos(pagina.bloques)
    return pagina


def de_pagina(pagina: Pagina) -> tuple[list, list]:
    """``(bloques, campos)`` de la página SIN mutarla.

    Si la página ya los trae (``analizar`` con relaciones activas) se
    devuelven tal cual; si no, se calculan al vuelo — así las salidas
    (``markdown``/``estructura``) funcionan también sobre documentos de
    ``iterar`` o con la capa apagada, sin efectos secundarios.
    """
    if pagina.bloques:
        return pagina.bloques, pagina.campos
    bloques = agrupar(lineas_confiables(pagina), pagina.ancho, pagina.alto)
    return bloques, detectar_campos(bloques)
