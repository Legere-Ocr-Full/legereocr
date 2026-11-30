"""Rectificación por columnas: deshace el desplazamiento vertical del texto que causa un pliegue.

Un pliegue o abombado mueve el texto verticalmente según la columna ``x`` (las líneas se quiebran en
posiciones fijas y el reconocedor lee basura en el quiebre). Aquí se estima ``dy(x)`` sobre un mapa de
tinta reducido: cada banda de columnas se alinea con el perfil de filas acumulado de las bandas
anteriores ya alineadas (pasos acotados, así la línea se sigue de forma continua) y se aplica con
``cv2.remap`` a la resolución completa. No usa modelos y cuesta décimas de segundo.

Solo se invoca con una señal medida (``motores.lineas_curvas.contar_no_rectas``): una página sin
pliegue nunca pasa por aquí.
"""
from __future__ import annotations

import cv2
import numpy as np

ANCHO_MAPA = 900          # ancho del mapa de tinta de trabajo
ANCHO_BANDA = 12          # columnas del mapa por banda
MEMORIA = 8               # bandas previas que forman la referencia
PASO_MAX = 4.0            # variación máxima de dy entre bandas contiguas (px del mapa)
PASO = 0.5


def _mapa_tinta(img: np.ndarray) -> tuple[np.ndarray, float]:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = ANCHO_MAPA / g.shape[1]
    ch = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    fondo = cv2.medianBlur(ch, 31).astype(np.float32) + 1.0
    n = np.clip(1.0 - ch.astype(np.float32) / fondo, 0, 1)
    n = cv2.GaussianBlur(n, (0, 0), 0.8)
    return (n / max(float(n.max()), 1e-6)).astype(np.float32), f


def estimar_desplazamiento(ink: np.ndarray, ancho_banda: int = ANCHO_BANDA, memoria: int = MEMORIA,
                           paso_max: float = PASO_MAX) -> tuple[np.ndarray, np.ndarray]:
    """``(x_centros, dy)`` en px del mapa: cuánto bajó el texto de cada banda respecto a las anteriores."""
    alto, ancho = ink.shape
    nb = ancho // ancho_banda
    p = ink[:, : nb * ancho_banda].reshape(alto, nb, ancho_banda).sum(2)
    p = p - p.mean(0, keepdims=True)
    tinta = np.abs(p).sum(0)
    umbral = np.percentile(tinta, 25) * 0.5
    cand = np.arange(-paso_max, paso_max + 1e-6, PASO)
    filas = np.arange(alto, dtype=np.float32)
    dy = np.zeros(nb)
    alineadas: list[np.ndarray] = []

    def desplazar(col: np.ndarray, d: float) -> np.ndarray:
        return np.interp(filas - d, filas, col, left=0, right=0)

    for b in range(nb):
        previo = dy[b - 1] if b else 0.0
        if b == 0 or tinta[b] < umbral or not alineadas:
            dy[b] = previo
            if tinta[b] >= umbral:
                alineadas.append(desplazar(p[:, b], previo))
            continue
        ref = np.sum(alineadas[-memoria:], 0)
        valores = [float(np.dot(ref, desplazar(p[:, b], previo + c))) for c in cand]
        dy[b] = previo + cand[int(np.argmax(valores))]
        alineadas.append(desplazar(p[:, b], dy[b]))
    return (np.arange(nb) + 0.5) * ancho_banda, dy


def rectificar_columnas(img: np.ndarray, ancho_banda: int = ANCHO_BANDA, memoria: int = MEMORIA,
                        paso_max: float = PASO_MAX) -> np.ndarray:
    """Devuelve la imagen con cada columna desplazada verticalmente para enderezar las líneas."""
    ink, f = _mapa_tinta(img)
    xs, dy = estimar_desplazamiento(ink, ancho_banda, memoria, paso_max)
    dy = dy - np.median(dy)
    alto, ancho = img.shape[:2]
    x = np.arange(ancho, dtype=np.float32)
    d = (np.interp(x * f, xs, dy) / f).astype(np.float32)
    map_x = np.tile(x, (alto, 1))
    map_y = (np.arange(alto, dtype=np.float32)[:, None] - d[None, :]).astype(np.float32)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
