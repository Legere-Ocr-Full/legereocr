"""Tablas altas por bandas: SLANet redimensiona el recorte a 488 px por el lado mayor, así que una tabla con
decenas de filas llega con filas de pocos píxeles y el modelo las funde o trunca (82 filas verdaderas a 8).

Se parte el recorte en bandas horizontales por los huecos entre renglones de texto del OCR, cada banda con
a lo sumo ``BANDA_FILAS`` renglones; SLANet lee cada una y las rejillas se apilan (filas desplazadas).
``LEGERE_TABLAS_BANDAS``: ``0`` apaga; un entero = renglones por banda (defecto ``BANDA_FILAS``); el umbral para
partir es ``LEGERE_TABLAS_BANDAS_MIN`` (defecto ``FILAS_MIN``). Solo se parte si SLANet leyó menos filas que renglones
hay (``LEGERE_TABLAS_BANDAS_RAZON``), y la lectura por bandas solo reemplaza a la entera si no pierde celdas por fila
(``LEGERE_TABLAS_BANDAS_DENSIDAD``) ni inventa filas y si añade al menos ``LEGERE_TABLAS_BANDAS_GANANCIA`` filas (``acepta``). Medido en ``benchmark/tablas_pagina/``.
"""
from __future__ import annotations
from .. import _entorno

import copy
import os
from collections import Counter

from .estructura import RejillaTabla

BANDA_FILAS = 14
FILAS_MIN = 22
RAZON_FILAS = 1.0
DENSIDAD_MIN = 0.9
GANANCIA_MIN = 5          # filas que las bandas deben añadir a la lectura entera para aceptarse
TOPE_FILAS = 1.1          # las bandas no pueden dar más de 1.1 x renglones de texto filas


def _config() -> tuple[int, int]:
    crudo = os.environ.get("LEGERE_TABLAS_BANDAS", "").strip()
    if crudo == "0":
        return 0, 0
    try:
        banda = int(crudo) if crudo else BANDA_FILAS
        minimo = _entorno.entero("LEGERE_TABLAS_BANDAS_MIN", FILAS_MIN)
    except ValueError:
        return BANDA_FILAS, FILAS_MIN
    return max(2, banda), max(3, minimo)


def renglones(cajas: list[tuple]) -> list[tuple[float, float]]:
    """Renglones de texto (y0, y1) de las cajas de palabras: una palabra pertenece al renglón actual si su
    centro vertical cae dentro de él."""
    res: list[list[float]] = []
    if cajas:
        altos = sorted(c[3] - c[1] for c in cajas)
        tope = 2.0 * altos[len(altos) // 2]
        cajas = [c for c in cajas if c[3] - c[1] <= tope]      # el texto girado encadenaría todos los renglones
    for x0, y0, x1, y1 in sorted(cajas, key=lambda c: (c[1] + c[3]) / 2):
        cy = (y0 + y1) / 2
        if res and cy <= res[-1][1]:
            res[-1][1] = max(res[-1][1], y1)
            res[-1][0] = min(res[-1][0], y0)
        else:
            res.append([y0, y1])
    return [(a, b) for a, b in res]


def razon() -> float:
    """Compuerta: se parte solo si SLANet leyó menos de ``razon`` x renglones de texto (``LEGERE_TABLAS_BANDAS_RAZON``,
    defecto 1.0 = le faltan filas por leer)."""
    try:
        return _entorno.real("LEGERE_TABLAS_BANDAS_RAZON", RAZON_FILAS)
    except ValueError:
        return RAZON_FILAS


def densidad_minima() -> float:
    """``LEGERE_TABLAS_BANDAS_DENSIDAD``: la lectura por bandas solo se acepta si conserva al menos esta fracción de
    celdas por fila de la lectura entera (partir pierde columnas cuando una banda no ve su encabezado). 0 = siempre."""
    try:
        return _entorno.real("LEGERE_TABLAS_BANDAS_DENSIDAD", DENSIDAD_MIN)
    except ValueError:
        return DENSIDAD_MIN


def ganancia_minima() -> int:
    """``LEGERE_TABLAS_BANDAS_GANANCIA``: filas que las bandas deben AÑADIR a la lectura entera para aceptarse
    (defecto ``GANANCIA_MIN`` = 5; ``0`` = sin exigencia). Las bandas solo ayudan cuando SLANet truncó o fundió filas
    en bloque; con ganancias de 1 a 4 filas pierden o empatan en promedio (``benchmark/tablas_pagina/
    RESULTADOS-bandas-ganancia-oct20.md``)."""
    try:
        return _entorno.entero("LEGERE_TABLAS_BANDAS_GANANCIA", GANANCIA_MIN)
    except ValueError:
        return GANANCIA_MIN


def previa_activa() -> bool:
    """``LEGERE_TABLAS_BANDAS_PREVIA=0`` apaga la compuerta previa de ``cortes`` (solo para medir su equivalencia)."""
    return _entorno.booleano("LEGERE_TABLAS_BANDAS_PREVIA", True)


def acepta(entera: RejillaTabla, por_bandas: RejillaTabla, n_renglones: int | None = None) -> bool:
    """La rejilla por bandas reemplaza a la entera si no pierde densidad de celdas por fila ni inventa filas (más
    de ``TOPE_FILAS`` x los renglones de texto)."""
    if n_renglones and por_bandas.n_filas > TOPE_FILAS * n_renglones:
        return False
    if not entera.n_filas or not por_bandas.n_filas:
        return bool(por_bandas.n_filas)
    if por_bandas.n_filas - entera.n_filas < ganancia_minima():
        return False
    return len(por_bandas.celdas) / por_bandas.n_filas >= densidad_minima() * len(entera.celdas) / entera.n_filas


def cortes(cajas_recorte: list[tuple], alto: int, filas_leidas: int | None = None) -> list[int]:
    """Posiciones y de corte (en el recorte) o ``[]`` si la tabla no necesita bandas."""
    banda, minimo = _config()
    if not banda:
        return []
    filas = renglones(cajas_recorte)
    if len(filas) < minimo:
        return []
    if filas_leidas is not None and filas_leidas >= razon() * len(filas):
        return []
    if filas_leidas and previa_activa() and filas_leidas + ganancia_minima() > TOPE_FILAS * len(filas):
        return []      # aceptar exigiría filas_leidas + ganancia filas, más del tope: no puede aceptarse (ver ``acepta``)
    n_bandas = -(-len(filas) // banda)
    por_banda = len(filas) / n_bandas
    res = []
    for k in range(1, n_bandas):
        i = round(k * por_banda)
        res.append(int((filas[i - 1][1] + filas[i][0]) / 2))
    return [y for y in res if 0 < y < alto]


def apilar(rejillas: list[RejillaTabla], desplazamientos_y: list[int]) -> RejillaTabla:
    """Une las rejillas de las bandas (cajas al marco del recorte entero; filas desplazadas)."""
    celdas = []
    fila0 = 0
    for rej, dy in zip(rejillas, desplazamientos_y):
        for c in rej.celdas:
            n = copy.copy(c)
            n.fila += fila0
            n.caja = (c.caja[0], c.caja[1] + dy, c.caja[2], c.caja[3] + dy)
            n.es_encabezado = c.es_encabezado and fila0 == 0
            celdas.append(n)
        fila0 += rej.n_filas
    n_col = max((r.n_columnas for r in rejillas), default=0)
    confs = [r.confianza for r in rejillas if r.n_filas]
    return RejillaTabla(fila0, n_col, celdas, sum(confs) / len(confs) if confs else 0.0)


def columnas_modales(rejillas: list[RejillaTabla]) -> int:
    return Counter(r.n_columnas for r in rejillas if r.n_filas).most_common(1)[0][0] if rejillas else 0
