"""Color y formas: paleta de marcas, rectángulos (barras y muestras de leyenda) y su medida robusta."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_K3 = np.ones((3, 3), np.uint8)


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float
    color: int          # índice en la paleta
    relleno: float      # fracción de la caja cubierta por la máscara

    @property
    def ancho(self) -> float:
        return self.x1 - self.x0

    @property
    def alto(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def umbral_color(img: np.ndarray) -> float:
    """Tolerancia de color según el ruido de la imagen (JPEG fuerte, ruido): 30 limpia, hasta 55."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    ruido = float(np.mean(np.abs(lap) > 6))      # fracción de píxeles con textura
    return float(np.clip(30.0 + 150.0 * max(0.0, ruido - 0.03), 30.0, 55.0))


def paleta(img: np.ndarray, mascara: np.ndarray | None = None, min_frac: float = 0.0015,
           fusion: float = 42.0) -> tuple[list[np.ndarray], list[int]]:
    """Grupos de color por histograma cuantizado y fusión voraz. Devuelve (centros BGR, píxeles) por cantidad
    descendente; el primero suele ser el fondo."""
    px = img.reshape(-1, 3) if mascara is None else img[mascara > 0]
    if len(px) == 0:
        return [], []
    q = px.astype(np.int32) >> 4
    clave = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    cuenta = np.bincount(clave, minlength=4096)
    sumas = np.stack([np.bincount(clave, weights=px[:, c].astype(np.float64), minlength=4096)
                      for c in range(3)], 1)
    centros: list[np.ndarray] = []
    pesos: list[float] = []
    acum: list[np.ndarray] = []
    for b in np.argsort(-cuenta):
        n = cuenta[b]
        if n < max(3, min_frac * len(px)):
            break
        m = sumas[b] / n
        for i, c in enumerate(centros):
            if np.linalg.norm(m - c) < fusion:
                acum[i] += sumas[b]
                pesos[i] += n
                centros[i] = acum[i] / pesos[i]
                break
        else:
            centros.append(m)
            acum.append(sumas[b].copy())
            pesos.append(float(n))
    orden = np.argsort(-np.array(pesos))
    return [centros[i].astype(np.float32) for i in orden], [int(pesos[i]) for i in orden]


def mascara_color(img: np.ndarray, centro: np.ndarray, umbral: float) -> np.ndarray:
    d = np.linalg.norm(img.astype(np.float32) - centro, axis=2)
    return (d < umbral).astype(np.uint8)


def _extremos_robustos(sub: np.ndarray) -> tuple[int, int, int, int]:
    """Caja (x0, y0, x1, y1) del relleno ignorando filas/columnas casi vacías (ruido y bordes)."""
    filas = np.where(sub.mean(axis=1) >= 0.5)[0]
    cols = np.where(sub.mean(axis=0) >= 0.5)[0]
    if filas.size == 0 or cols.size == 0:
        return 0, 0, sub.shape[1], sub.shape[0]
    return int(cols.min()), int(filas.min()), int(cols.max()) + 1, int(filas.max()) + 1


def rectangulos(img: np.ndarray, centros: list[np.ndarray], umbral: float, omitir: set[int],
                area_min: int = 30, relleno_min: float = 0.78, cajas_texto=()) -> list[Rect]:
    """Componentes rectangulares y compactos de cada color de la paleta (sin los índices de ``omitir``).
    ``cajas_texto``: cajas (x0, y0, x1, y1) de rótulos del OCR; el interior de una caja rodeada por un color de
    marca (valor impreso dentro de una barra) cuenta como de ese color, para que el texto no rompa la barra."""
    h, w = img.shape[:2]
    out: list[Rect] = []
    k = 3 if min(h, w) < 280 else 5
    kc = np.ones((k, k), np.uint8)
    # cada píxel es del color de la paleta MÁS cercano (y a menos del umbral): el fondo no se cuela en un color
    # claro vecino ni una barra se parte entre dos colores casi iguales
    dist = np.stack([np.linalg.norm(img.astype(np.float32) - c, axis=2) for c in centros], 0)
    cercano = np.argmin(dist, axis=0)
    dmin = np.min(dist, axis=0)
    for x0, y0, x1, y1 in cajas_texto:
        x0, y0 = max(0, int(x0) - 1), max(0, int(y0) - 1)
        x1, y1 = min(w, int(np.ceil(x1)) + 1), min(h, int(np.ceil(y1)) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        ax0, ay0, ax1, ay1 = max(0, x0 - 3), max(0, y0 - 3), min(w, x1 + 3), min(h, y1 + 3)
        anillo = np.ones((ay1 - ay0, ax1 - ax0), bool)
        anillo[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0] = False
        v = cercano[ay0:ay1, ax0:ax1][anillo & (dmin[ay0:ay1, ax0:ax1] < umbral)]
        if v.size < 0.6 * anillo.sum():
            continue
        k = np.bincount(v, minlength=len(centros))
        if k.max() >= 0.5 * v.size and int(k.argmax()) not in omitir:
            cercano[y0:y1, x0:x1] = int(k.argmax())
            dmin[y0:y1, x0:x1] = 0.0
    for i, c in enumerate(centros):
        if i in omitir:
            continue
        # abrir quita texto y líneas finas; cerrar une los trozos que una rejilla blanca separa dentro de una barra
        m = cv2.morphologyEx(((cercano == i) & (dmin < umbral)).astype(np.uint8), cv2.MORPH_OPEN, _K3)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
        n, etq, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        for k in range(1, n):
            x, y, ww, hh, area = st[k]
            if area < area_min or ww < 3 or hh < 3 or ww * hh > 0.6 * w * h:
                continue
            sub = (etq[y:y + hh, x:x + ww] == k).astype(np.float32)
            ex0, ey0, ex1, ey1 = _extremos_robustos(sub)
            caja = sub[ey0:ey1, ex0:ex1]
            rel = float(caja.mean()) if caja.size else 0.0
            if rel < relleno_min:
                continue
            out.append(Rect(x + ex0, y + ey0, x + ex1, y + ey1, i, rel))
    return out


def depurar(rects: list[Rect], lado_min: float) -> list[Rect]:
    """Quita lo que no puede ser una marca: trozos finos (rejillas, bordes), colores con demasiados trozos (ruido
    de compresión) y rectángulos metidos dentro de otro mayor (manchas dentro de una barra)."""
    rects = [r for r in rects if min(r.ancho, r.alto) >= lado_min]
    por_color: dict[int, int] = {}
    for r in rects:
        por_color[r.color] = por_color.get(r.color, 0) + 1
    rects = [r for r in rects if por_color[r.color] <= 60]
    out = []
    for r in rects:
        area = r.ancho * r.alto
        anidado = False
        for q in rects:
            if q is r or q.ancho * q.alto <= area:
                continue
            ix = min(r.x1, q.x1) - max(r.x0, q.x0)
            iy = min(r.y1, q.y1) - max(r.y0, q.y0)
            if ix > 0 and iy > 0 and ix * iy >= 0.8 * area:
                anidado = True
                break
        if not anidado:
            out.append(r)
    return out
