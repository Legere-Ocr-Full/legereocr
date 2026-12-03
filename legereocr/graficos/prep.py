"""Preparación del recorte de un gráfico para la pasada de OCR de sus rótulos (números de eje, leyenda, categorías)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

LADO_OBJETIVO = 1400            # un gráfico más chico se amplía hasta ~este lado: el texto de eje mide 8-12 px
FACTOR_MAX = 2.5


def tasa_de_motas(img: np.ndarray) -> float:
    """Fracción de píxeles sueltos (sal y pimienta) respecto de la zona casi vacía; ~0 en un gráfico limpio."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fondo = int(np.bincount(g.ravel(), minlength=256).argmax())
    lejos = (np.abs(g.astype(np.int16) - fondo) > 60).astype(np.float32)
    dens = cv2.boxFilter(lejos, -1, (15, 15))
    vacio = dens < 0.05
    if not vacio.any():
        return 0.0
    return float(((lejos > 0) & vacio).sum() / vacio.sum())


def quitar_motas(img: np.ndarray, area_max: int = 2) -> np.ndarray:
    """Quita los píxeles sueltos (componentes de 1-2 px de cada tono, binarizando a 127) cambiándolos por la
    mediana 3x3: el texto de 1 px de trazo se conserva, que una mediana global borraría."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = (g > 127).astype(np.uint8)
    motas = np.zeros(g.shape, bool)
    for v in (0, 1):
        n, etq, st, _ = cv2.connectedComponentsWithStats((b == v).astype(np.uint8), connectivity=8)
        chico = np.zeros(n, bool)
        chico[1:] = st[1:, cv2.CC_STAT_AREA] <= area_max
        motas |= chico[etq]
    out = img.copy()
    med = cv2.medianBlur(img, 3)
    out[motas] = med[motas]
    return out


DENSIDAD_BORDES_MAX = 0.12          # un gráfico real queda muy por debajo (< 3 % de píxeles de borde)


def inclinacion(img: np.ndarray) -> float:
    """Inclinación del gráfico en grados (mediana ponderada de los segmentos largos casi horizontales o
    verticales); 0.0 si no hay con qué estimarla."""
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    bordes = cv2.Canny(g, 60, 160)
    if cv2.countNonZero(bordes) > DENSIDAD_BORDES_MAX * h * w:
        return 0.0                  # ruido o trama: sin rectas que medir, y HoughLinesP tarda segundos sobre ellas
    lin = cv2.HoughLinesP(bordes, 1, math.pi / 1440, threshold=50, minLineLength=int(0.22 * max(h, w)),
                          maxLineGap=4)
    if lin is None:
        return 0.0
    angs, pesos = [], []
    for x1, y1, x2, y2 in lin.reshape(-1, 4):      # OpenCV 4: (N, 1, 4); OpenCV 5: (N, 4)
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        a = (a + 45.0) % 90.0 - 45.0                      # a (-45, 45]: 0 = horizontal o vertical
        if abs(a) <= 6.0:
            angs.append(a)
            pesos.append(math.hypot(x2 - x1, y2 - y1))
    if not angs:
        return 0.0
    o = np.argsort(angs)
    a, p = np.array(angs)[o], np.array(pesos)[o]
    return float(a[np.searchsorted(np.cumsum(p), 0.5 * p.sum())])


@dataclass
class Preparado:
    img: np.ndarray
    factor: float
    matriz_inv: np.ndarray | None          # de la imagen enderezada a la original (2x3), o None
    angulo: float

    def volver(self, caja) -> tuple[float, float, float, float]:
        """Caja de la imagen preparada -> caja en la imagen original (centro por la transformación inversa)."""
        x0, y0, x1, y1 = (float(c) / self.factor for c in caja)
        if self.matriz_inv is None:
            return (x0, y0, x1, y1)
        cx, cy = self.matriz_inv @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.0])
        w, h = x1 - x0, y1 - y0
        return (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))


def preparar_ocr(img: np.ndarray) -> Preparado:
    """Imagen para el OCR de los rótulos: sin motas (mediana 3x3, solo si las hay: borra los trazos de 1 px),
    enderezada (el texto girado se lee mal) y ampliada si es chica."""
    out = img
    if tasa_de_motas(img) > 0.008:
        out = quitar_motas(out)
    ang = inclinacion(out)
    minv = None
    if abs(ang) >= 0.25:
        h, w = out.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        borde = np.concatenate([out[0], out[-1], out[:, 0], out[:, -1]])
        color = tuple(int(v) for v in np.median(borde, axis=0))
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=color)
        minv = cv2.invertAffineTransform(m)
    else:
        ang = 0.0
    lado = max(out.shape[:2])
    f = float(np.clip(LADO_OBJETIVO / max(lado, 1), 1.0, FACTOR_MAX))
    if f > 1.05:
        out = cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    else:
        f = 1.0
    return Preparado(out, f, minv, ang)
