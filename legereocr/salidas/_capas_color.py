"""Capas de color dentro de un componente de tinta del calco (ilustraciones de varios colores pegados).

El calco da UN color por componente (mediana de su cobertura >= 0.6): una figura con pantalón azul marino y camisa morada
sale entera azul marino. Aquí, los componentes de tinta cuyos píxeles se reparten en varios colores reales se parten por
agrupamiento en CIELAB, y cada color que no es el del componente se calca otra vez (el mismo campo de cobertura,
multiplicado por la pertenencia suavizada al color) y se dibuja ENCIMA con su propio color. El borde exterior no cambia
(sale del mismo nivel 0.5 del mismo campo); solo se añaden formas interiores.
"""
from __future__ import annotations

import numpy as np
import cv2

# Parámetros medidos en ``benchmark/calco/capas_color.py``.
AREA_MIN = 150          # px (cobertura >= 0.6) de un componente para considerarlo
DISPERSION_MIN = 0.12   # fracción de sus píxeles a más de DE_PIXEL de la mediana
DE_PIXEL = 20.0
K = 3
DE_FUSION = 14.0        # centros más cerca que esto (CIELAB) son un mismo color
DE_CAPA = 12.0          # una capa solo se dibuja si su color difiere del del componente al menos esto
AREA_CAPA_MIN = 40      # px
SIGMA_PERT = 1.5
MAX_COMPONENTES = 60
MAX_PX_CAJA = 8_000_000


def _lab(bgr_u8: np.ndarray) -> np.ndarray:
    a = bgr_u8.reshape(-1, 1, 3).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) \
        - np.array([0, 128, 128], np.float32)


def delta_e(bgr_a, bgr_b) -> float:
    a = _lab(np.array([bgr_a], np.uint8))[0]
    b = _lab(np.array([bgr_b], np.uint8))[0]
    return float(np.linalg.norm(a - b))


def capas(img, cov, trazar_fn, nivel: float = 0.5, **opciones_trazo):
    """-> lista de (bgr mediano de la capa, contornos [(k,4,2)] en px de la imagen, padres relativos a esa lista)."""
    alto, ancho = cov.shape
    ink = cov > 0.6
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    orden = [i for i in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1 if st[i, cv2.CC_STAT_AREA] >= AREA_MIN][:MAX_COMPONENTES]
    salida = []
    cv2.setRNGSeed(42)
    for li in orden:
        x, y, w, h, area = (int(v) for v in st[li])
        if w * h > MAX_PX_CAJA:
            continue
        m = lab[y:y + h, x:x + w] == li
        px = img[y:y + h, x:x + w][m]
        lp = _lab(px)
        med = np.median(lp, axis=0)
        if float((np.linalg.norm(lp - med, axis=1) > DE_PIXEL).mean()) < DISPERSION_MIN:
            continue
        muestra = lp if len(lp) <= 4000 else lp[np.linspace(0, len(lp) - 1, 4000).astype(int)]
        k = min(K, len(muestra))
        _, _, cen = cv2.kmeans(muestra, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                               cv2.KMEANS_PP_CENTERS)
        # fusionar centros parecidos
        fin = []
        for c in cen:
            if all(np.linalg.norm(c - f) >= DE_FUSION for f in fin):
                fin.append(c)
        if len(fin) < 2:
            continue
        cen = np.array(fin)
        # pertenencia de TODO el entorno del componente (cobertura > 0.15 cerca de él) al centro más cercano
        mg = 3
        X0, Y0, X1, Y1 = max(x - mg, 0), max(y - mg, 0), min(x + w + mg, ancho), min(y + h + mg, alto)
        reg = img[Y0:Y1, X0:X1]
        lr = _lab(reg).reshape(-1, 3)
        d = np.linalg.norm(lr[:, None, :] - cen[None, :, :], axis=2)
        cls = d.argmin(1).reshape(Y1 - Y0, X1 - X0)
        base_cov = cov[Y0:Y1, X0:X1].copy()
        # solo la zona del componente (dilatado) cuenta: otros componentes vecinos no se tocan
        comp = cv2.dilate((lab[Y0:Y1, X0:X1] == li).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        interior = (lab[Y0:Y1, X0:X1] == li)
        den = cv2.GaussianBlur(interior.astype(np.float32), (0, 0), SIGMA_PERT) + 1e-3
        for ci in range(len(cen)):
            sel = (cls == ci) & interior
            if sel.sum() < AREA_CAPA_MIN:
                continue
            col = np.median(img[Y0:Y1, X0:X1][sel], axis=0)
            if delta_e(col, np.median(px, axis=0)) < DE_CAPA:
                continue
            # convolución normalizada: el borde (mezcla con el papel) toma el color del interior vecino, no el suyo
            pert = cv2.GaussianBlur(sel.astype(np.float32), (0, 0), SIGMA_PERT) / den
            cov_c = np.where(comp, base_cov * np.clip(pert * 1.0, 0, 1), 0).astype(np.float32)
            if (cov_c > nivel).sum() < AREA_CAPA_MIN:
                continue
            sub = trazar_fn(reg, cov=cov_c, **opciones_trazo)
            if not sub.contornos:
                continue
            off = np.array([X0, Y0], np.float32)
            salida.append((tuple(int(v) for v in col), [c + off for c in sub.contornos], list(sub.padres)))
    return salida
