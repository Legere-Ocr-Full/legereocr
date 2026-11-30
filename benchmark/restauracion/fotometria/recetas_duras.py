"""Catálogo de recetas para el oráculo del banco duro (``oraculo.py``): lo que haría una persona con niveles/curvas/canales.

Todas imagen -> imagen (uint8, gris o BGR). Se reutilizan las operaciones de ``cadenas.py`` y se añaden las de color
(canal de máximo contraste, PCA, saturación) y las globales con percentiles más agresivos.
"""
from __future__ import annotations

import cv2
import numpy as np

import cadenas as C


def _g(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def canal_maximo(img):
    """Canal B, G o R con mayor rango papel-tinta (p80 - p0.5 del erosionado)."""
    if img.ndim == 2:
        return img
    mejor, rango = None, -1.0
    for c in cv2.split(img):
        e = cv2.erode(c, np.ones((3, 3), np.uint8))
        r = float(np.percentile(c, 80) - np.percentile(e, 0.5))
        if r > rango:
            mejor, rango = c, r
    return mejor


def pca(img):
    """Primer componente principal de los píxeles BGR (la dirección de mayor varianza = papel vs tinta)."""
    if img.ndim == 2:
        return img
    x = img.reshape(-1, 3).astype(np.float32)
    m = x.mean(0)
    sub = x[:: max(1, len(x) // 200000)] - m
    _, v = np.linalg.eigh(np.cov(sub.T))
    comp = (x - m) @ v[:, -1]
    lo, hi = np.percentile(comp, (0.5, 99.5))
    y = np.clip((comp - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8).reshape(img.shape[:2])
    # orientar: el papel (mayoría) claro
    return y if np.median(y) > 127 else 255 - y


def global_p(img, bajo, alto):
    return C.autoniveles(img, bajo, alto)


def log_ton(img, k=20.0):
    """Curva logarítmica (levanta sombras fuertes) tras estirar."""
    x = np.arange(256, dtype=np.float32) / 255.0
    y = np.log1p(k * x) / np.log1p(k)
    return cv2.LUT(img, np.clip(y * 255.0, 0, 255).astype(np.uint8))


def sauvola_(img, ventana=31, k=0.2):
    from legereocr.pre import recetas as r
    out = r.sauvola(_g(img), ventana=ventana, k=k)
    return out


def adaptativa(img, bloque=41, c=8):
    g = _g(img)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bloque, c)


def tophat(img, k=25):
    """Aplanado por cierre morfológico (fondo = cierre grande); la tinta oscura queda como diferencia."""
    g = _g(img)
    fondo = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return C.autoniveles(cv2.subtract(255, cv2.subtract(fondo, g)), 0.2, 99.8) if False else \
        C.autoniveles(255 - cv2.subtract(fondo, g), 0.2, 99.8)


def ampliar(img, f=1.5):
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)


def _enc(*fs):
    def h(img):
        for f in fs:
            img = f(img)
        return img
    return h


NIV, ANIV, GLOB = C.niveles, C.aplanar_niveles, C.autoniveles

RECETAS = {
    "id": lambda i: i,
    "niv": NIV,
    "aniv": ANIV,
    "glob": GLOB,
    "glob2": lambda i: global_p(i, 2.0, 98.0),
    "glob1": lambda i: global_p(i, 0.1, 99.9),
    "glob_g07": _enc(GLOB, lambda i: C.gamma(i, 0.7)),
    "glob_g05": _enc(GLOB, lambda i: C.gamma(i, 0.5)),
    "glob_g14": _enc(GLOB, lambda i: C.gamma(i, 1.4)),
    "glob_log": _enc(GLOB, log_ton),
    "g05": lambda i: C.gamma(i, 0.5),
    "g20": lambda i: C.gamma(i, 2.0),
    "cl2": lambda i: C.clahe(i, 2.0),
    "cl4": lambda i: C.clahe(i, 4.0),
    "cl8": lambda i: C.clahe(i, 8.0),
    "glob_cl3": _enc(GLOB, lambda i: C.clahe(i, 3.0)),
    "niv_cl2": _enc(NIV, lambda i: C.clahe(i, 2.0)),
    "niv_g14": _enc(NIV, lambda i: C.gamma(i, 1.4)),
    "niv_g07": _enc(NIV, lambda i: C.gamma(i, 0.7)),
    "niv_s6": _enc(NIV, lambda i: C.curva_s(i, 0.6)),
    "niv_af": _enc(NIV, lambda i: C.afilar(i, 0.8)),
    "niv_nlm": _enc(NIV, lambda i: C.nlm(i, 8)),
    "aniv_glob": _enc(ANIV, GLOB),
    "apl_cl4": _enc(C.aplanar, lambda i: C.clahe(i, 4.0)),
    "tophat": tophat,
    "tophat_niv": _enc(tophat, NIV),
    "sauv": sauvola_,
    "niv_sauv": _enc(NIV, sauvola_),
    "adapt": adaptativa,
    "niv_adapt": _enc(NIV, adaptativa),
    "canal": canal_maximo,
    "canal_niv": _enc(canal_maximo, NIV),
    "canal_glob": _enc(canal_maximo, GLOB),
    "pca": pca,
    "pca_niv": _enc(pca, NIV),
    "x15_niv": _enc(ampliar, NIV),
    "niv_x15": _enc(NIV, ampliar),
}
