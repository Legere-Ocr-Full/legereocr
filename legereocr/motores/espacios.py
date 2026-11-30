"""Espacios por geometría de tinta: recupera el espacio que el CTC no emite entre dos caracteres con un hueco ancho.

Contexto (benchmark/espacios): cuando una caja de detección abarca dos columnas (o dos campos separados por un
vacío grande), el CTC pasa de una palabra a la otra con frames «blank» y no emite el carácter espacio; el texto sale
pegado («TOTAL25.000»). Aquí se mide, sobre el recorte ya normalizado (alto 48), el hueco de tinta más ancho entre
cada par de caracteres consecutivos y se inserta un espacio cuando supera ``umbral`` veces el avance medio por
carácter de la línea. Encendido por defecto; ``LEGERE_ESPACIOS=0`` lo apaga (ver docs/CONFIGURACION.md).

Solo actúa entre caracteres latinos (U+0000..U+024F): nunca inserta en escrituras sin espacios (CJK, etc.).
"""
from __future__ import annotations

import logging
import os

import cv2
import numpy as np

_log = logging.getLogger(__name__)

UMBRAL_DEFECTO = 1.5      # hueco de tinta / avance medio por carácter
MAX_LATIN = 0x250


SIGNOS_ANGOSTOS = ",;:º°)"   # el signo casi no ocupa ancho: su espacio real deja menos de 1 avance de hueco
UMBRAL_SIGNO = 0.5        # signo angosto -> letra y «$» -> dígito (nunca entre dígitos: «1,5», «20-30»)


def umbral_espacios() -> float | None:
    """``LEGERE_ESPACIOS``: sin variable o ``1`` = umbral por defecto; ``0``/``off`` = apagado; un número > 0 = umbral propio."""
    crudo = os.environ.get("LEGERE_ESPACIOS", "").strip().lower()
    if crudo in ("0", "off", "no", "false"):
        return None
    if crudo in ("", "1", "on", "si", "true"):
        return UMBRAL_DEFECTO
    try:
        valor = float(crudo)
    except ValueError:
        _log.warning("LEGERE_ESPACIOS=%r ignorada (0, 1 o un umbral > 0): se usa el umbral por defecto", crudo)
        return UMBRAL_DEFECTO
    if not 0 < valor < float("inf"):
        _log.warning("LEGERE_ESPACIOS=%r ignorada (el umbral debe ser > 0): se usa el umbral por defecto", crudo)
        return UMBRAL_DEFECTO
    return valor


def _gris(tensor: np.ndarray, ancho_contenido: int) -> np.ndarray:
    """Tensor del reconocedor (3, 48, ancho_lote), normalizado a [-1, 1], a gris uint8 del contenido real."""
    g = tensor[:, :, :max(int(ancho_contenido), 1)].mean(axis=0) * 0.5 + 0.5
    return np.clip(g * 255.0, 0, 255).astype(np.uint8)


def _corridas_vacias(columna_con_tinta: np.ndarray) -> list[tuple[int, int]]:
    vacia = ~columna_con_tinta
    if not vacia.any():
        return []
    d = np.diff(np.concatenate(([0], vacia.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def indices_a_insertar(caracteres: list[str], ts: np.ndarray, probs: np.ndarray, tensor: np.ndarray,
                       ancho_lote: int, ancho_contenido: int, umbral: float) -> list[int]:
    """Índices ``i`` tras los cuales va un espacio (entre ``caracteres[i]`` y ``caracteres[i+1]``)."""
    n = len(caracteres)
    if n < 2 or len(ts) != n:
        return []
    cx = (np.asarray(ts, dtype=np.float64) + 0.5) * (ancho_lote / max(probs.shape[0], 1))
    no_esp = [i for i, c in enumerate(caracteres) if c != " "]
    if len(no_esp) < 2:
        return []
    pitch = max((cx[no_esp[-1]] - cx[no_esp[0]]) / (len(no_esp) - 1), 1.0)
    gris = _gris(tensor, ancho_contenido)
    if gris.shape[1] < 4:
        return []
    umbral_otsu, _ = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    con_tinta = (gris <= umbral_otsu).sum(axis=0) >= 1
    if not con_tinta.any():
        return []       # recorte en blanco: sin tinta no hay hueco que medir (todo el ancho parecería un hueco)
    xs = np.flatnonzero(con_tinta)
    vacias = [(ini, fin) for ini, fin in _corridas_vacias(con_tinta) if ini > xs[0] and fin <= xs[-1]]   # solo huecos interiores
    if not vacias:
        return []
    out = []
    for i in range(n - 1):
        a, b = caracteres[i], caracteres[i + 1]
        if a == " " or b == " " or ord(a[0]) >= MAX_LATIN or ord(b[0]) >= MAX_LATIN:
            continue
        u = umbral
        if (a in SIGNOS_ANGOSTOS and b.isalpha()) or (a == "$" and b.isdigit()):
            u = min(umbral, UMBRAL_SIGNO)
        x0, x1 = cx[i], cx[i + 1]
        mejor = 0
        for ini, fin in vacias:
            centro = (ini + fin) / 2.0
            if fin > x0 and ini < x1 and x0 - 2 < centro < x1 + 2:
                mejor = max(mejor, fin - ini)
        if mejor / pitch > u:
            out.append(i)
    return out


def insertar_espacios(caracteres: list[str], confianzas: np.ndarray, ts: np.ndarray, probs: np.ndarray,
                      tensor: np.ndarray, ancho_lote: int, ancho_contenido: int,
                      umbral: float) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Devuelve ``(caracteres, confianzas, ts)`` con los espacios añadidos (ts = punto medio entre vecinos)."""
    idx = indices_a_insertar(caracteres, ts, probs, tensor, ancho_lote, ancho_contenido, umbral)
    if not idx:
        return caracteres, confianzas, ts
    marcados = set(idx)
    nc, nf, nt = [], [], []
    for i, c in enumerate(caracteres):
        nc.append(c)
        nf.append(float(confianzas[i]))
        nt.append(float(ts[i]))
        if i in marcados:
            nc.append(" ")
            nf.append(float(min(confianzas[i], confianzas[i + 1])))
            nt.append(float(ts[i] + ts[i + 1]) / 2.0)
    return nc, np.asarray(nf, dtype=np.float64), np.asarray(nt)
