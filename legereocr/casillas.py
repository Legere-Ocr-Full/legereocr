"""Casillas (cuadradas o redondas) y su estado: vacía, marcada (X, visto, relleno) o tachada.

Es una capa de LECTURA sobre la imagen corregida; no cambia el OCR. Genérico: ninguna palabra de
dominio, ningún modelo descargado.

Dos etapas:

1. **Propuestas** (``detectar_casillas``). Se normaliza el fondo (papel desigual) y se binariza; las
   cuadradas salen de los *bordes*, no de los componentes (así una marca que se pasa del borde, o un
   relleno, no las rompe): dos segmentos horizontales de igual largo, a una distancia igual a su largo,
   unidos por dos lados con tinta. Las redondas salen de componentes con anillo (tinta sobre la
   circunferencia, esquinas vacías, trazo fino y aisladas de las letras vecinas). Con las líneas OCR el
   rango de tamaño es relativo a la altura de la línea; sin ellas, 8-80 px.
2. **Estado** (``estado_de_casilla``). Se recorta el INTERIOR (sin el borde), se mide la oscuridad
   respecto al papel y se normaliza por la del borde de la propia casilla; el recorte se lleva a una
   rejilla fija (independiente del tamaño y del dpi) y una red pequeña (pesos en
   ``recursos/casillas_mlp.npz``, entrenada con sintético, solo NumPy) devuelve la probabilidad de
   cada marca. Si la probabilidad máxima no pasa el umbral el estado es ``dudosa``: una casilla mal
   leída es un dato falso con apariencia de certeza, mejor no adivinar.

Estados: ``vacia`` | ``marcada`` | ``tachada`` | ``dudosa``; ``marca`` (``x``, ``visto``, ``relleno``,
``tachon``) dice cómo.

Medición (sintético PIL, ``benchmark/casillas/medir.py``): ver ``docs/DISENO.md``.
"""
from __future__ import annotations
from . import _entorno


import os
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

__all__ = ["Casilla", "detectar_casillas", "estado_de_casilla", "anotar_pagina", "ESTADOS_MARCA"]

_log = logging.getLogger("legereocr.casillas")

ESTADOS_MARCA = ("vacia", "x", "visto", "relleno", "tachon")
_REJILLA = 12                     # lado de la rejilla del interior
_UMBRAL_DUDOSA = 0.62
_MIN_PX, _MAX_PX = 8, 80
_UMBRAL_BAJO = 0.2                 # umbral de tinta para buscar bordes (<= _UMBRAL_TINTA)
_UMBRAL_TINTA = 0.2                # oscuridad mínima (0-1) para que un píxel cuente como tinta
_LO_REL = 0.5                     # mínimo de lado: fracción de la altura mediana de línea OCR


@dataclass(frozen=True)
class Casilla:
    caja: tuple[float, float, float, float]    # px de la imagen corregida (borde incluido)
    forma: str                                 # "cuadrada" | "redonda" | "corchetes" (solo con LEGERE_CASILLAS_V2)
    estado: str                                # "vacia" | "marcada" | "tachada" | "dudosa"
    marca: str                                 # "" | "x" | "visto" | "relleno" | "tachon"
    confianza: float                           # probabilidad de la marca elegida, 0-1

    def a_dict(self) -> dict:
        d = asdict(self)
        d["caja"] = [round(float(v), 1) for v in self.caja]
        d["confianza"] = round(float(self.confianza), 3)
        return d


# ----------------------------------------------------------------------------
# Normalización de la imagen
# ----------------------------------------------------------------------------

def _gris(imagen: np.ndarray) -> np.ndarray:
    if imagen.ndim == 3:
        return cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    return imagen


def _oscuridad(gris: np.ndarray, lado_fondo: int = 41) -> np.ndarray:
    """Oscuridad 0-1 respecto al papel local (el fondo se estima con una dilatación grande)."""
    g = gris.astype(np.float32)
    k = lado_fondo | 1
    fondo = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    fondo = cv2.blur(fondo, (k, k))
    return np.clip(1.0 - g / np.maximum(fondo, 1.0), 0.0, 1.0)


# ----------------------------------------------------------------------------
# Propuestas
# ----------------------------------------------------------------------------

def _segmentos_h(tinta: np.ndarray, largo_min: int = 5):
    """Segmentos horizontales (x0, x1, y0, y1) de la tinta y bloques macizos (alto > 6)."""
    ab = cv2.morphologyEx(tinta, cv2.MORPH_OPEN, np.ones((1, largo_min), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(ab, connectivity=8)
    segs, bloques = [], []
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if w < _MIN_PX or w > _MAX_PX * 1.6:
            continue
        if h <= 0.5 * w:
            segs.append((x, x + w, y, y + h))
        else:
            bloques.append((x, y, x + w, y + h))
    return segs, bloques


def _fraccion_lado(tinta: np.ndarray, x: int, ya: int, yb: int) -> float:
    """Mayor fracción de tinta a lo largo de la columna ``x`` (±1) entre ``ya`` y ``yb``."""
    if yb <= ya:
        return 0.0
    mejor = 0.0
    for xx in (x - 1, x, x + 1):
        if 0 <= xx < tinta.shape[1]:
            mejor = max(mejor, float(tinta[ya:yb, xx].mean()))
    return mejor


def _cuadradas(tinta: np.ndarray, rango) -> list[tuple[int, int, int, int]]:
    segs, bloques = _segmentos_h(tinta)
    if not segs:
        segs = []
    s = np.array(segs, dtype=np.int32).reshape(-1, 4)
    cajas: list[tuple[int, int, int, int]] = []
    lo, hi = rango
    if len(s):
        orden = np.argsort(s[:, 2])
        s = s[orden]
        for i in range(len(s)):
            x0, x1, y0, y1 = s[i]
            w = x1 - x0
            if not (lo <= w <= hi):
                continue
            tol = max(2.0, 0.16 * w)
            cand = np.nonzero((s[:, 3] - y0 >= 0.8 * w) & (s[:, 3] - y0 <= 1.3 * w) & (s[:, 2] > y0 + 0.5 * w)
                              & (np.abs(s[:, 0] - x0) <= tol) & (np.abs(s[:, 1] - x1) <= tol))[0]
            for j in cand:
                bx0, bx1 = min(x0, s[j, 0]), max(x1, s[j, 1])
                by0, by1 = y0, int(s[j, 3])
                ancho, alto = bx1 - bx0, by1 - by0
                if alto <= 0 or not (0.8 <= ancho / alto <= 1.25):
                    continue
                ya, yb = by0 + 1, by1 - 1
                if _fraccion_lado(tinta, int(bx0), ya, yb) >= 0.7 and \
                        _fraccion_lado(tinta, int(bx1) - 1, ya, yb) >= 0.7:
                    cajas.append((int(bx0), int(by0), int(bx1), int(by1)))
                    break
    for (x0, y0, x1, y1) in bloques:           # casilla rellena: bloque macizo cuadrado
        ancho, alto = x1 - x0, y1 - y0
        if lo <= ancho <= hi and 0.85 <= ancho / alto <= 1.18 and \
                float(tinta[y0:y1, x0:x1].mean()) >= 0.8:
            cajas.append((x0, y0, x1, y1))
    return cajas


def _redondas(gris: np.ndarray, tinta: np.ndarray, rango) -> list[tuple[int, int, int, int]]:
    """Círculos con Hough, verificados contra la tinta (anillo fino, esquinas vacías)."""
    lo, hi = rango
    f = min(1.0, 1600.0 / max(gris.shape))           # Hough a ~150 dpi: en 300 dpi tardaba 7 s
    base = cv2.resize(gris, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1.0 else gris
    suave = cv2.GaussianBlur(base, (3, 3), 0)
    cs = cv2.HoughCircles(suave, cv2.HOUGH_GRADIENT, dp=1.0, minDist=max(3.0, lo * f * 0.5), param1=40,
                          param2=7, minRadius=max(4, int(lo * f) // 2), maxRadius=int(hi * f) // 2 + 1)
    if cs is None:
        return []
    cs = cs[0][:400].copy()
    cs /= f
    alto_img, ancho_img = tinta.shape
    grueso = cv2.dilate(tinta, np.ones((3, 3), np.uint8))
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)

    def _muestra(mapa, cx, cy, rr):
        xx = np.rint(cx[:, None, None] + rr[:, :, None] * ca[None, None, :]).astype(int)
        yy = np.rint(cy[:, None, None] + rr[:, :, None] * sa[None, None, :]).astype(int)
        dentro = (xx >= 0) & (xx < ancho_img) & (yy >= 0) & (yy < alto_img)
        v = mapa[np.clip(yy, 0, alto_img - 1), np.clip(xx, 0, ancho_img - 1)]
        return (v.astype(bool) & dentro)

    cx, cy, r = cs[:, 0], cs[:, 1], cs[:, 2]
    desv = np.arange(-0.4, 0.55, 0.05)                         # fracciones del radio de Hough
    rr = r[:, None] * (1.0 + desv[None, :])
    cob = _muestra(grueso, cx, cy, rr).mean(axis=2)            # n x len(desv)
    mejor = cob.max(axis=1)
    # radio exterior de la meseta de cobertura máxima (el anillo, no su cara interna)
    k = (cob.shape[1] - 1) - np.argmax((cob >= mejor[:, None] - 0.02)[:, ::-1], axis=1)
    radio = rr[np.arange(len(cs)), k] - 0.5
    salida = []
    for n in np.nonzero(mejor >= 0.9)[0]:
        c_x, c_y, rad = float(cx[n]), float(cy[n]), float(radio[n])
        if rad < 3:
            continue
        esq = 0
        for sx in (-1, 1):
            for sy in (-1, 1):
                xx, yy = int(round(c_x + sx * rad * 0.80)), int(round(c_y + sy * rad * 0.80))
                esq += int(0 <= xx < ancho_img and 0 <= yy < alto_img and tinta[yy, xx])
        if esq >= 2:
            continue
        s = int(round(2 * rad))
        x0, y0 = int(round(c_x - rad)), int(round(c_y - rad))
        if not (lo <= s <= hi) or x0 < 0 or y0 < 0:
            continue
        seg = tinta[y0:y0 + s + 1, x0:x0 + s + 1]
        yy, xx = np.mgrid[0:seg.shape[0], 0:seg.shape[1]]
        d = np.hypot(xx - rad, yy - rad)
        anillo = (d > rad * 0.55) & (d <= rad + 1.5)
        if anillo.any() and float(seg[anillo].mean()) > 0.62:
            continue
        salida.append((x0, y0, x0 + s, y0 + s))
    return salida


_CORCHETES = False                # False apaga la propuesta de pares «[ ]» y «( )»


_BRAZOS = 0.10                    # desplazamiento mínimo (fracción del ancho) de los extremos hacia el hueco; 0 apaga la regla


def _abre_hacia(tinta: np.ndarray, x: int, y: int, w: int, h: int, lado: int) -> bool:
    """La barra (componente en ``x, y, w, h``) tiene los extremos desplazados hacia el hueco (``lado`` +1: a la
    derecha, la «[» o «(» de la izquierda; -1: la «]» o «)»): las letras rectas («l», «I», «t») no."""
    sub = tinta[y:y + h, x:x + w]
    if sub.size == 0:
        return False
    k = max(1, h // 5)

    def cx(banda):
        xs = np.nonzero(banda.any(axis=0))[0]
        return float(np.mean(xs)) if xs.size else 0.0
    medio = cx(sub[h // 2 - k // 2:h // 2 + k // 2 + 1])
    return lado * (0.5 * (cx(sub[:k]) + cx(sub[h - k:])) - medio) >= _BRAZOS * w


def _corchetes(tinta: np.ndarray, rango) -> list[tuple[int, int, int, int]]:
    """Pares de barras verticales (corchetes o paréntesis) de igual alto, alineadas y separadas ~ su alto."""
    lo, hi = rango
    n, _, st, _ = cv2.connectedComponentsWithStats(tinta, connectivity=8)
    barras = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if _MIN_PX - 1 <= h <= 1.5 * hi and 0.12 <= w / h <= 0.75 and a >= 0.5 * h:
            barras.append((x, y, x + w, y + h, _abre_hacia(tinta, x, y, w, h, 1) if _BRAZOS else True,
                           _abre_hacia(tinta, x, y, w, h, -1) if _BRAZOS else True))
    barras.sort()
    cajas = []
    for i, (ax0, ay0, ax1, ay1, a_der, _a_izq) in enumerate(barras):
        ha = ay1 - ay0
        if not a_der:
            continue
        for bx0, by0, bx1, by1, _b_der, b_izq in barras[i + 1:]:
            if not b_izq:
                continue
            gap = bx0 - ax1
            if gap > 1.6 * ha:
                break
            hb = by1 - by0
            if gap < 0.3 * ha or abs(hb - ha) > 0.2 * ha or abs((by0 + by1) - (ay0 + ay1)) > 0.3 * ha:
                continue
            cajas.append((ax0, min(ay0, by0), bx1, max(ay1, by1)))
    return cajas


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _dentro(a, b) -> bool:
    """``a`` cae (casi) entera dentro de ``b``: el trazo de una marca, no otra casilla."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w > 0 and h > 0 and w * h >= 0.8 * (a[2] - a[0]) * (a[3] - a[1])


def _rango(lineas, ancho_img: int):
    if lineas:
        alturas = [l.caja[3] - l.caja[1] for l in lineas if getattr(l, "caja", None)]
        if alturas:
            lh = float(np.median(alturas))
            return max(_MIN_PX, int(_LO_REL * lh)), min(int(_MAX_PX * 1.6), max(_MIN_PX + 4, int(2.6 * lh)))
    return _MIN_PX, _MAX_PX


# ----------------------------------------------------------------------------
# Estado
# ----------------------------------------------------------------------------

_CLASES = ("no",) + ESTADOS_MARCA          # "no": el candidato no es una casilla (una letra, una celda)
_RED = None
_V2 = _entorno.booleano("LEGERE_CASILLAS_V2", False)
if _V2:   # opt-in: red reentrenada con generador ajeno + corchetes + borde fino (ver benchmark/casillas/RESULTADOS-casillas-oct20.md)
    _UMBRAL_BAJO, _CORCHETES = 0.12, True
_MARGEN = 48


def _red():
    """Pesos de la red pequeña (``recursos/casillas_mlp.npz``); ``None`` si no están."""
    global _RED
    if _RED is None:
        ruta = Path(__file__).resolve().parent / "recursos" / ("casillas_mlp_v2.npz" if _V2 else "casillas_mlp.npz")
        try:
            with np.load(ruta, allow_pickle=False) as z:
                _RED = {k: z[k] for k in z.files}
        except (OSError, ValueError):
            _RED = {}
    return _RED or None


def _interior(osc: np.ndarray, caja, forma: str):
    """Rejilla ``_REJILLA``² del interior normalizada por el borde propio; ``None`` si no cabe."""
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    if forma == "corchetes":
        return _interior_corchetes(osc, x0, y0, x1, y1)
    s = max(x1 - x0, y1 - y0)
    m = 3
    loc = osc[y0 - m + _MARGEN:y1 + m + _MARGEN, x0 - m + _MARGEN:x1 + m + _MARGEN]
    bx0, by0 = m, m
    n = max(1, int(round(0.14 * s)))
    if forma == "cuadrada":
        franja = np.concatenate([loc[by0:by0 + n, bx0:bx0 + s].ravel(), loc[by0 + s - n:by0 + s, bx0:bx0 + s].ravel(),
                                 loc[by0:by0 + s, bx0:bx0 + n].ravel(), loc[by0:by0 + s, bx0 + s - n:bx0 + s].ravel()])
    else:
        yy, xx = np.mgrid[0:loc.shape[0], 0:loc.shape[1]]
        d = np.hypot(xx - (bx0 + s / 2 - 0.5), yy - (by0 + s / 2 - 0.5))
        franja = loc[(d > s / 2 - n - 0.5) & (d <= s / 2 + 0.5)]
    ref = max(float(np.percentile(franja, 85)) if franja.size else 0.5, 0.15)
    grosor = max(1.0, min(0.2 * s, float((franja > 0.5 * ref).mean()) * n + 0.5))
    ins = int(round(max(1.5, grosor + 0.8)))
    r0 = loc[by0 + ins:by0 + s - ins, bx0 + ins:bx0 + s - ins]
    if r0.shape[0] < 3 or r0.shape[1] < 3:
        return None
    rej = cv2.resize(r0, (_REJILLA, _REJILLA), interpolation=cv2.INTER_AREA)
    rej = np.clip(rej / ref, 0.0, 1.5)
    if forma == "redonda":
        yy, xx = np.mgrid[0:_REJILLA, 0:_REJILLA]
        c = (_REJILLA - 1) / 2.0
        rej = rej * (np.hypot(xx - c, yy - c) <= _REJILLA / 2.0)
    return rej.astype(np.float32)


def _interior_corchetes(osc: np.ndarray, x0: int, y0: int, x1: int, y1: int):
    """Rejilla del hueco entre las dos barras, normalizada por la oscuridad de las barras."""
    h = y1 - y0
    barra = max(2, int(round(0.3 * h)))
    if x1 - x0 - 2 * barra < 2:
        return None
    ya, yb = y0 + int(round(0.12 * h)) + _MARGEN, y1 - int(round(0.12 * h)) + _MARGEN
    cx0, cx1 = x0 + _MARGEN, x1 + _MARGEN
    lat = np.concatenate([osc[ya:yb, cx0:cx0 + max(1, barra // 2)].ravel(), osc[ya:yb, cx1 - max(1, barra // 2):cx1].ravel()])
    ref = max(float(np.percentile(lat, 85)) if lat.size else 0.5, 0.15)
    r0 = osc[ya:yb, cx0 + barra:cx1 - barra]
    if r0.shape[0] < 3 or r0.shape[1] < 2:
        return None
    rej = cv2.resize(r0, (_REJILLA, _REJILLA), interpolation=cv2.INTER_AREA)
    return np.clip(rej / ref, 0.0, 1.5).astype(np.float32)


def _escalares(rej: np.ndarray) -> np.ndarray:
    n = _REJILLA
    yy, xx = np.mgrid[0:n, 0:n]
    d1 = np.abs(yy - xx) <= 1
    d2 = np.abs(yy + xx - (n - 1)) <= 1
    cen = (np.abs(yy - (n - 1) / 2) <= 2) & (np.abs(xx - (n - 1) / 2) <= 2)
    fuera = ~(d1 | d2)
    b = (rej > 0.45).astype(np.uint8)
    nc, _, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    mayor = float(st[1:, cv2.CC_STAT_AREA].max()) / (n * n) if nc > 1 else 0.0
    return np.array([
        rej.mean(), float(b.mean()), float(np.percentile(rej, 95)),
        float(rej[d1].mean()), float(rej[d2].mean()), float(rej[cen].mean()), float(rej[fuera].mean()),
        mayor, float(nc - 1) / 6.0,
        float(np.abs(rej - rej[:, ::-1]).mean()), float(np.abs(rej - rej[::-1]).mean()),
        float(rej[: n // 2].mean() - rej[n // 2:].mean()), float(rej[:, : n // 2].mean() - rej[:, n // 2:].mean()),
    ], dtype=np.float32)


_N_ENT = 16
_N_VEC = _REJILLA * _REJILLA + _N_ENT * _N_ENT + 13 + 3


def _vector(osc: np.ndarray, tinta: np.ndarray, caja, forma: str):
    """Vector de entrada de la red: interior, entorno con borde, escalares y vecindad; o ``None``."""
    rej = _interior(osc, caja, forma)
    if rej is None:
        return None
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    if forma == "corchetes":
        w, h = x1 - x0, y1 - y0
    else:
        w = h = max(x1 - x0, y1 - y0)
    s = h
    pad = max(1, int(round(0.2 * s)))
    ox, oy = x0 + _MARGEN, y0 + _MARGEN
    ent = osc[oy - pad:oy + h + pad, ox - pad:ox + w + pad]
    ent = cv2.resize(ent, (_N_ENT, _N_ENT), interpolation=cv2.INTER_AREA)
    ent = np.clip(ent / max(float(ent.max()), 0.2), 0.0, 1.0)
    g = max(2, int(0.4 * s))
    izq = float(tinta[oy:oy + h, ox - g:ox].mean())
    der = float(tinta[oy:oy + h, ox + w:ox + w + g].mean())
    bandera = 1.0 if forma == "redonda" else 0.5 if forma == "corchetes" else 0.0
    return np.concatenate([rej.ravel(), ent.ravel(), _escalares(rej) * 3.0,
                           [bandera, izq * 3.0, der * 3.0]]).astype(np.float32)


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _probabilidades(v: np.ndarray) -> np.ndarray:
    red = _red()
    if red is None:                                  # sin pesos: regla clásica por tinta interior
        t = float(v[_REJILLA * _REJILLA + _N_ENT * _N_ENT + 1]) / 3.0
        p = np.zeros(len(_CLASES), np.float32)
        p[1 if t < 0.06 else 4 if t > 0.6 else 2] = 1.0
        return p
    h = np.maximum(0.0, v @ red["W1"] + red["b1"])
    return _softmax(h @ red["W2"] + red["b2"])


def _con_margen(a: np.ndarray) -> np.ndarray:
    return cv2.copyMakeBorder(a, _MARGEN, _MARGEN, _MARGEN, _MARGEN, cv2.BORDER_CONSTANT, value=0)


def estado_de_casilla(osc: np.ndarray, caja, forma: str = "cuadrada",
                      tinta: np.ndarray | None = None) -> tuple[str, str, float]:
    """``(estado, marca, confianza)`` de la casilla ``caja`` sobre la oscuridad ``osc`` (0-1).

    Con ``estado == "no"`` el candidato no es una casilla. ``osc`` y ``tinta`` son los mapas
    de página SIN margen; aquí se les añade.
    """
    om = _con_margen(osc)
    tm = _con_margen((osc > 0.2).astype(np.uint8) if tinta is None else tinta)
    return _estado(om, tm, caja, forma)


def _estado_de_p(p: np.ndarray) -> tuple[str, str, float]:
    k = int(np.argmax(p))
    conf = float(p[k])
    clase = _CLASES[k]
    if clase == "no":
        return "no", "", conf
    if conf < _UMBRAL_DUDOSA:
        return "dudosa", "" if clase == "vacia" else clase, conf
    if clase == "vacia":
        return "vacia", "", conf
    if clase == "tachon":
        return "tachada", clase, conf
    return "marcada", clase, conf


def _estado(om, tm, caja, forma) -> tuple[str, str, float]:
    v = _vector(om, tm, caja, forma)
    if v is None:
        return "no", "", 1.0
    return _estado_de_p(_probabilidades(v))


def _estado_p(om, tm, caja, forma):
    """Como ``_estado`` pero devuelve también el vector de probabilidades (``None`` si no hay vector)."""
    v = _vector(om, tm, caja, forma)
    if v is None:
        return ("no", "", 1.0), None
    p = _probabilidades(v)
    return _estado_de_p(p), p


def _rescate(p: np.ndarray) -> tuple[str, str, float]:
    """Estado de la mejor clase de casilla cuando la red dudaba entre «no» y ella (sin contar «no»)."""
    q = p.copy()
    q[0] = 0.0
    return _estado_de_p(q / max(float(q.sum()), 1e-9))


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------

def _mapas(imagen: np.ndarray):
    gris = _gris(imagen)
    osc = _oscuridad(gris)
    return gris, osc, (osc > _UMBRAL_TINTA).astype(np.uint8)


def _componentes(tinta: np.ndarray, rango) -> list[tuple[int, int, int, int]]:
    """Cajas de componentes de tinta de forma casi cuadrada (cubren marcas que rompen los bordes)."""
    n, _, st, _ = cv2.connectedComponentsWithStats(tinta, connectivity=8)
    lo, hi = rango
    salida = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if lo <= w <= hi and lo <= h <= hi and 0.78 <= w / h <= 1.28 and area >= 0.3 * (w + h):
            salida.append((int(x), int(y), int(x + w), int(y + h)))
    return salida


_CIERRE = 0                       # >1: cierre morfológico (lado) antes de buscar rectángulos: puentea trazos rotos (escaneo fuerte)
_PLANTILLAS = False               # candidatos por correlación multiescala con un marco cuadrado
_UMBRAL_PLANTILLA = 0.55


def _plantillas(tinta: np.ndarray, rango) -> list[tuple[int, int, int, int]]:
    """Cuadrados por correlación normalizada con un marco de varios tamaños (tolera trazos rotos o gruesos)."""
    lo, hi = rango
    img = tinta.astype(np.float32)
    salida = []
    lado = max(_MIN_PX, int(lo))
    while lado <= hi:
        t = np.zeros((lado + 6, lado + 6), np.float32)
        g = max(1, lado // 10)
        t[3:3 + lado, 3:3 + lado] = 1.0
        t[3 + g:3 + lado - g, 3 + g:3 + lado - g] = 0.0
        r = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.nonzero(r >= _UMBRAL_PLANTILLA)
        for y, x in zip(ys.tolist(), xs.tolist()):
            if r[y, x] >= r[max(0, y - 2):y + 3, max(0, x - 2):x + 3].max():
                salida.append((x + 3, y + 3, x + 3 + lado, y + 3 + lado))
        lado = int(round(lado * 1.2)) + 1
    return salida


_INCLINACIONES: tuple = ()        # grados extra (p. ej. (-1.5, 1.5)): busca rectángulos también en la imagen girada


def _cuadradas_inclinadas(tinta: np.ndarray, rango, ang: float) -> list[tuple[int, int, int, int]]:
    """Rectángulos de la imagen girada ``ang`` grados, devueltos como cajas alineadas centradas donde caen."""
    h, w = tinta.shape
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
    giro = cv2.warpAffine(tinta, m, (w, h), flags=cv2.INTER_NEAREST)
    inv = cv2.invertAffineTransform(m)
    salida = []
    for x0, y0, x1, y1 in _cuadradas(giro, rango):
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        ox, oy = inv[0, 0] * cx + inv[0, 1] * cy + inv[0, 2], inv[1, 0] * cx + inv[1, 1] * cy + inv[1, 2]
        a, b = (x1 - x0) / 2.0, (y1 - y0) / 2.0
        nx0, ny0 = int(round(ox - a)), int(round(oy - b))
        if nx0 >= 0 and ny0 >= 0:
            salida.append((nx0, ny0, nx0 + (x1 - x0), ny0 + (y1 - y0)))
    return salida


def _candidatos_con_origen(gris: np.ndarray, tinta: np.ndarray, lineas=None, osc: np.ndarray | None = None):
    """Propuestas liberales ``(caja, forma, estructural)``: la red descarta las que no son casillas.

    Los bordes (cuadradas, redondas, corchetes) se buscan con un umbral de tinta más bajo (``_UMBRAL_BAJO``):
    una línea fina y borrosa sigue formando un rectángulo, el ruido no. Las componentes usan el umbral normal.
    ``estructural`` es True si la caja salió de dos lados horizontales y dos verticales (un rectángulo de verdad,
    no una letra)."""
    rango = _rango(lineas, gris.shape[1])
    bajo = (osc > _UMBRAL_BAJO).astype(np.uint8) if (osc is not None and _UMBRAL_BAJO < _UMBRAL_TINTA) else tinta
    comp = _componentes(tinta, rango)
    cerrado = cv2.morphologyEx(bajo, cv2.MORPH_CLOSE, np.ones((_CIERRE, _CIERRE), np.uint8)) if _CIERRE > 1 else bajo
    cands = [(c, "cuadrada", True) for c in _cuadradas(cerrado, rango)]
    if _PLANTILLAS:
        cands += [(c, "cuadrada", True) for c in _plantillas(cerrado, rango)]
    for ang in _INCLINACIONES:
        cands += [(c, "cuadrada", True) for c in _cuadradas_inclinadas(cerrado, rango, ang)]
    cands += [(c, "redonda", False) for c in _redondas(gris, bajo, rango)]
    cands += [(c, "cuadrada", False) for c in comp] + [(c, "redonda", False) for c in comp]
    if _CORCHETES:
        cands += [(c, "corchetes", False) for c in _corchetes(bajo, rango)]
    vistos, salida = {}, []
    for c, f, e in cands:
        if (c, f) not in vistos:
            vistos[(c, f)] = len(salida)
            salida.append([c, f, e])
        elif e:
            salida[vistos[(c, f)]][2] = True
    return [tuple(x) for x in salida]


def _candidatos(gris: np.ndarray, tinta: np.ndarray, lineas=None, osc: np.ndarray | None = None):
    """``(caja, forma)`` de ``_candidatos_con_origen``."""
    return [(c, f) for c, f, _ in _candidatos_con_origen(gris, tinta, lineas, osc)]


def _cajas_de_palabras(lineas) -> list:
    """Palabras OCR con texto alfanumérico: ``(caja, confianza)``."""
    cajas = []
    for ln in lineas or []:
        for p in (getattr(ln, "palabras", None) or []):
            if any(ch.isalnum() for ch in p.texto):
                cajas.append((tuple(p.caja), float(getattr(p, "confianza", 1.0) or 0.0),
                              sum(ch.isalnum() for ch in p.texto), p.texto.strip()))
    return cajas


_HUECO_AISLADA = 0.4
_SOLO_ESTRUCTURAL = True           # el override del filtro de palabra vale solo para rectángulos de 4 lados
_CONF_PALABRA = 0.9 if _V2 else 2.0           # confianza con que la red anula el filtro de «parte de palabra»; > 1 = el filtro manda siempre
_LETRAS_DE_MARCA = ("X", "x", "O", "o", "0")      # lo que el OCR lee cuando la casilla trae una X o es un círculo


def _aislada(tinta: np.ndarray, caja) -> bool:
    """Hay un hueco sin tinta a la derecha de ``caja`` de al menos ``_HUECO_AISLADA`` veces su ancho:
    una marca suelta que el OCR pegó a la palabra de al lado, no una letra dentro de ella."""
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    w = max(1, x1 - x0)
    franja = tinta[max(0, y0):max(0, y1), x1 + 2:x1 + 2 + int(_HUECO_AISLADA * w)]
    return franja.size > 0 and not franja.any()


_HUECO_O = 0.6                                    # fracción del ancho de la marca; 0 apaga la regla
_BUSQUEDA_O = 3.0                                 # hasta cuántos anchos se mira a cada lado
_REDONDAS = ("O", "o", "0")


def _hueco_lateral(tinta: np.ndarray, caja, lado: int) -> float:
    """Anchos de marca sin tinta entre ``caja`` y lo más cercano a su izquierda (-1) o derecha (+1)."""
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    w = max(1, x1 - x0)
    alto = y1 - y0
    ya, yb = max(0, y0 + alto // 5), max(0, y1 - alto // 5)
    alcance = int(_BUSQUEDA_O * w)
    if lado < 0:
        franja = tinta[ya:yb, max(0, x0 - 1 - alcance):max(0, x0 - 1)][:, ::-1]
    else:
        franja = tinta[ya:yb, x1 + 2:x1 + 2 + alcance]
    if franja.size == 0:
        return float("inf")
    col = franja.any(axis=0)
    return (int(col.argmax()) if col.any() else alcance) / w


def _o_pegada_al_texto(caja, tinta) -> bool:
    """Una 'O'/'0' suelta con solo un hueco de espacio normal a AMBOS lados está metida en la línea (la
    conjunción 'O', un numeral entre palabras); una casilla redonda deja libre al menos un lado (margen,
    celda, hueco grande hasta su etiqueta)."""
    return max(_hueco_lateral(tinta, caja, -1), _hueco_lateral(tinta, caja, 1)) < _HUECO_O


_FORMA_O = True                                   # False: sin la señal de línea base (solo el hueco)
_TOL_BASE = 0.06                                  # tolerancia de la línea base: fracción de la altura vecina + 0.5 px
_MIN_VECINAS = 3


def _alturas_y_bases(tinta: np.ndarray, caja):
    """Alturas y fondos de los componentes de tinta vecinos (misma línea, a ambos lados), sin los que miden lo
    mismo que la marca (otras casillas de la fila)."""
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    alto, ancho = tinta.shape
    ya, yb = max(0, y0 - h), min(alto, y1 + h)
    xa, xb = max(0, x0 - 8 * w), min(ancho, x1 + 8 * w)
    banda = (tinta[ya:yb, xa:xb] > 0).astype(np.uint8)
    if banda.size == 0:
        return [], []
    n, _, st, _ = cv2.connectedComponentsWithStats(banda, connectivity=8)
    alturas, fondos = [], []
    for i in range(1, n):
        sx, sy, sw, sh, _ = st[i]
        if sx + xa + sw > x0 - 2 and sx + xa < x1 + 2:
            continue                                   # la propia marca
        if sh < 4 or sw < 2 or sh > 3 * h + 10 or (sh >= 0.85 * h and sw >= 0.85 * w):
            continue
        if not (y0 - 0.6 * h <= sy + ya + sh / 2.0 <= y1 + 0.6 * h):
            continue
        alturas.append(sh)
        fondos.append(sy + ya + sh)
    return alturas, fondos


def _apoyada_en_la_linea(caja, tinta) -> bool:
    """La marca se apoya en la línea base de las letras vecinas (la «o» del texto); una casilla o un círculo
    dibujado, más grandes que la altura x, asoman por debajo. Sin vecinas suficientes no hay evidencia y se
    devuelve True (conserva el comportamiento del hueco)."""
    alturas, fondos = _alturas_y_bases(tinta, caja)
    if len(alturas) < _MIN_VECINAS:
        return True
    y1 = float(caja[3])
    return abs(y1 - float(np.median(fondos))) <= _TOL_BASE * float(np.median(alturas)) + 0.5


def _parte_de_palabra(caja, palabras, tinta=None) -> bool:
    """El candidato es texto que el OCR ya leyó: una letra dentro de una palabra (una 'M' inicial) o una
    letra suelta leída con confianza ('y', 'L'). Se conservan la 'X' u 'O' suelta (así lee el OCR una
    casilla marcada o redonda) y la marca que el OCR fundió con el texto contiguo pero que está separada de
    él por un hueco: son casillas que el OCR leyó como letra."""
    cx, cy = (caja[0] + caja[2]) / 2.0, (caja[1] + caja[3]) / 2.0
    w = caja[2] - caja[0]
    for b, conf, n, texto in palabras:
        if not (b[0] <= cx <= b[2] and b[1] <= cy <= b[3]):
            continue
        ancha = (b[2] - b[0]) > 1.6 * w
        if n >= 2 and (ancha or conf >= 0.6):
            if ancha and tinta is not None and caja[0] <= b[0] + 0.3 * w and _aislada(tinta, caja):
                continue
            return True
        if n == 1 and conf >= 0.6 and texto not in _LETRAS_DE_MARCA:
            return True
        if (n == 1 and conf >= 0.6 and _HUECO_O > 0 and texto in _REDONDAS and tinta is not None
                and _o_pegada_al_texto(caja, tinta) and (not _FORMA_O or _apoyada_en_la_linea(caja, tinta))):
            return True
    return False


_ALINEADAS = False                # rescate de candidatos dudosos alineados (misma columna o fila y tamaño) con casillas ya aceptadas
_TEXTO_VECINO = False             # rescate de candidatos dudosos junto a un «Sí» / «No» leído por el OCR
_P_RESCATE = 0.85                 # solo se rescata si la red da a «no» menos que esto
_PALABRAS_OPCION = ("si", "sí", "no", "yes", "n/a", "na")


def _alineada(c, elegidas) -> bool:
    lado = max(c[2] - c[0], c[3] - c[1])
    for e in elegidas:
        l2 = max(e[0][2] - e[0][0], e[0][3] - e[0][1])
        if not (0.75 <= lado / max(l2, 1) <= 1.33):
            continue
        misma_col = abs(c[0] - e[0][0]) <= 0.25 * lado and abs(c[1] - e[0][1]) <= 10 * lado
        misma_fila = abs(c[1] - e[0][1]) <= 0.25 * lado and abs(c[0] - e[0][0]) <= 14 * lado
        if misma_col or misma_fila:
            return True
    return False


def _con_texto_vecino(c, palabras) -> bool:
    lado = max(c[2] - c[0], c[3] - c[1])
    cy = (c[1] + c[3]) / 2.0
    for b, _conf, _n, texto in palabras:
        if texto.strip().lower().strip(".:;,") not in _PALABRAS_OPCION:
            continue
        if not (b[1] - 0.3 * lado <= cy <= b[3] + 0.3 * lado):
            continue
        if -0.5 * lado <= b[0] - c[2] <= 3.0 * lado or -0.5 * lado <= c[0] - b[2] <= 3.0 * lado:
            return True
    return False


def _palabra_segura(c, palabras) -> bool:
    """Palabra larga y segura del OCR que contiene el candidato (no se rescata)."""
    cx, cy = (c[0] + c[2]) / 2.0, (c[1] + c[3]) / 2.0
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] and n >= 3 and conf >= 0.8 for b, conf, n, _t in palabras)


# ----------------------------------------------------------------------------
# Filtros de falsos por contexto (opt-in, LEGERE_CASILLAS_FP=1; ver benchmark/casillas/RESULTADOS-casillasfp-oct20.md)
# ----------------------------------------------------------------------------
_FP = os.environ.get("LEGERE_CASILLAS_FP") in ("1", "2")     # "2" añade las dos reglas con costo de recall (abajo)
_FP_SIN_TINTA = True              # la caja no tiene tinta (solo sombra gris sobre el umbral bajo): mancha de imagen, no trazo
_FP_SOLIDO = (0.38, 0.9)          # (grosor máximo/lado, lado/altura de línea): mancha maciza mayor que una letra (logo, botón); None apaga
_FP_ENTORNO = 0.3                 # fracción de tinta en el anillo de medio lado alrededor de la caja: entorno cargado (ilustración, ruido); 0 apaga
_FP_GRANDE = 2.0                  # lado/altura de línea: una casilla no mide el doble que el texto; 0 apaga
_FP_MARGEN = 0.06                 # fracción superior de la hoja donde no se aceptan casillas (membrete); 0 apaga
_FP_APILADO = 0.3                 # fracción de tinta justo encima y debajo de la caja (letra de una columna de texto o de texto girado); 0 apaga
_FP_COMPONENTE = 4.0 if os.environ.get("LEGERE_CASILLAS_FP") == "2" else 0.0   # >0: la tinta que cruza la caja mide más de N lados (cuadro fundido en tabla); cuesta recall en tablas
_FP_DUDOSA_GRANDE = 1.1 if os.environ.get("LEGERE_CASILLAS_FP") == "2" else 0.0  # >0: estado «dudosa» y lado mayor que N alturas de línea (icono, mancha); 0 apaga


def _grosor_y_entorno(tinta: np.ndarray, caja):
    """(grosor máximo de trazo / lado, tinta en el anillo de medio lado, tamaño del cuerpo de tinta que cruza la caja / lado,
    tinta justo encima y debajo)."""
    h_img, w_img = tinta.shape
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w_img), min(y1, h_img)
    lado = max(x1 - x0, y1 - y0, 1)
    sub = np.ascontiguousarray(tinta[y0:y1, x0:x1])
    grosor = 0.0
    if sub.size and sub.any():
        grosor = float(cv2.distanceTransform(np.pad(sub, 1), cv2.DIST_L2, 3).max()) / lado
    m = max(2, int(0.5 * lado))
    ya, yb, xa, xb = max(0, y0 - m), min(h_img, y1 + m), max(0, x0 - m), min(w_img, x1 + m)
    entorno = tinta[ya:yb, xa:xb].copy()
    entorno[y0 - ya:y1 - ya, x0 - xa:x1 - xa] = 0
    area = entorno.size - sub.size
    anillo = float(entorno.sum()) / area if area > 0 else 0.0
    franjas = np.concatenate([tinta[ya:y0, x0:x1].ravel(), tinta[y1:yb, x0:x1].ravel()])
    apilado = float(franjas.mean()) if franjas.size else 0.0
    cuerpo = 0.0
    if _FP_COMPONENTE > 0:
        m2 = int(2.5 * lado)
        ya, yb, xa, xb = max(0, y0 - m2), min(h_img, y1 + m2), max(0, x0 - m2), min(w_img, x1 + m2)
        n, _, st, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(tinta[ya:yb, xa:xb]), connectivity=8)
        for k in range(1, n):
            sx, sy, sw, sh, _a = st[k]
            if sx < x1 - xa and sx + sw > x0 - xa and sy < y1 - ya and sy + sh > y0 - ya:
                cuerpo = max(cuerpo, max(sw, sh) / lado)
    return grosor, anillo, cuerpo, apilado


def _falso_por_contexto(tinta: np.ndarray, caja, lh: float | None, estado: str = "") -> bool:
    """True si la caja es casi seguro un logo, un icono, una mancha de imagen o ruido y no una casilla."""
    h_img = tinta.shape[0]
    lado = max(caja[2] - caja[0], caja[3] - caja[1], 1.0)
    rel = lado / lh if lh else None
    if _FP_MARGEN > 0 and (caja[1] + caja[3]) / 2.0 / max(h_img, 1) < _FP_MARGEN:
        return True
    if _FP_GRANDE > 0 and rel is not None and rel > _FP_GRANDE:
        return True
    grosor, anillo, cuerpo, apilado = _grosor_y_entorno(tinta, caja)
    if _FP_SIN_TINTA and grosor <= 0.01:
        return True
    if _FP_SOLIDO and rel is not None and grosor > _FP_SOLIDO[0] and rel > _FP_SOLIDO[1]:
        return True
    if _FP_ENTORNO > 0 and anillo > _FP_ENTORNO:
        return True
    if _FP_APILADO > 0 and apilado > _FP_APILADO:
        return True
    if _FP_DUDOSA_GRANDE > 0 and estado == "dudosa" and rel is not None and rel > _FP_DUDOSA_GRANDE:
        return True
    return _FP_COMPONENTE > 0 and cuerpo > _FP_COMPONENTE


_CELDA = 64                       # lado de la celda del índice espacial de cajas elegidas


def detectar_casillas(imagen: np.ndarray, *, lineas=None) -> list[Casilla]:
    """Casillas de ``imagen`` (BGR o gris) con su estado, en orden de lectura."""
    if imagen is None or imagen.size == 0:
        return []
    gris, osc, tinta = _mapas(imagen)
    om, tm = _con_margen(osc), _con_margen(tinta)
    palabras = _cajas_de_palabras(lineas)
    rescatar = _ALINEADAS or _TEXTO_VECINO
    evaluados, dudosos = [], []
    for c, f, estructural in _candidatos_con_origen(gris, tinta, lineas, osc):
        parte = _parte_de_palabra(c, palabras, tinta)
        if parte and (_CONF_PALABRA > 1.0 or (_SOLO_ESTRUCTURAL and not estructural)):
            if rescatar and not _palabra_segura(c, palabras):
                _e, p = _estado_p(om, tm, c, f)
                if p is not None:
                    dudosos.append((c, f, p))
            continue
        (estado, marca, conf), p = _estado_p(om, tm, c, f)
        if parte and (estado in ("no", "dudosa") or conf < _CONF_PALABRA):
            continue                                  # letra del OCR, salvo que la red esté muy segura de la casilla
        if estado != "no":
            evaluados.append((c, f, estado, marca, conf))
        elif rescatar and p is not None:
            dudosos.append((c, f, p))
    evaluados.sort(key=lambda e: -e[4])                 # el más seguro gana entre solapados
    elegidas: list[tuple] = []
    celdas: dict[tuple[int, int], list[tuple]] = {}      # índice espacial: solo las cajas que se tocan pueden solapar
    for e in evaluados:
        x0, y0, x1, y1 = e[0]
        rango_celdas = [(i, j) for i in range(int(x0) // _CELDA, int(x1) // _CELDA + 1)
                        for j in range(int(y0) // _CELDA, int(y1) // _CELDA + 1)]
        if all(_iou(e[0], o[0]) < 0.4 and not _dentro(e[0], o[0]) and not _dentro(o[0], e[0])
               for k in rango_celdas for o in celdas.get(k, ())):
            elegidas.append(e)
            for k in rango_celdas:
                celdas.setdefault(k, []).append(e)
    if _FP and elegidas:
        alturas = [l.caja[3] - l.caja[1] for l in (lineas or []) if getattr(l, "caja", None)]
        lh = float(np.median(alturas)) if alturas else None
        elegidas = [e for e in elegidas if not _falso_por_contexto(tinta, e[0], lh, e[2])]
    dudosos.sort(key=lambda d: float(d[2][0]))
    for c, f, p in dudosos:
        if float(p[0]) >= _P_RESCATE:
            continue
        if not ((_ALINEADAS and _alineada(c, elegidas)) or (_TEXTO_VECINO and _con_texto_vecino(c, palabras))):
            continue
        if any(_iou(c, o[0]) >= 0.4 or _dentro(c, o[0]) or _dentro(o[0], c) for o in elegidas):
            continue
        estado, marca, conf = _rescate(p)
        if estado != "no":
            elegidas.append((c, f, estado, marca, conf))
    salida = [Casilla(tuple(float(v) for v in c), f, estado, marca, conf)
              for c, f, estado, marca, conf in elegidas]
    salida.sort(key=lambda k: (round(k.caja[1] / 10), k.caja[0]))
    return salida


def anotar_pagina(pagina, imagen: np.ndarray) -> None:
    """Rellena ``pagina.diagnostico["casillas"]`` (lista de dicts); un fallo no tumba la página."""
    try:
        cs = detectar_casillas(imagen, lineas=getattr(pagina, "lineas", None))
    except Exception as exc:  # noqa: BLE001
        _log.debug("página %s: casillas omitidas: %s", getattr(pagina, "indice", "?"), exc)
        return
    if cs:
        pagina.diagnostico["casillas"] = [c.a_dict() for c in cs]
