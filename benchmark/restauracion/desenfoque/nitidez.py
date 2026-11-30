r"""H4: medidas de nitidez del TEXTO (sin modelos) para la compuerta de desenfoque y la parada de la deconvolución.

``medidas(gris_u8)`` -> dict con
  ancho_borde   mediana del ancho 10-90 % del borde (px) = rango local / gradiente máximo, en bordes fuertes
  medios        fracción de píxeles junto a los bordes en tonos intermedios (0.2-0.8 de la escala papel-tinta)
  razon_fino    oscuridad mediana del trazo FINO (radio <= 1.5) / oscuridad mediana del GRUESO (radio >= 2.5), en el esqueleto
  pleno         fracción del esqueleto que llega al 85 % de la tinta
  var_esq       desviación de la oscuridad a lo largo del esqueleto
  halo          fracción de píxeles más claros que el papel o más oscuros que la tinta + 10 % del rango (sobre-corrección)
"""
from __future__ import annotations

import cv2
import numpy as np


def _escala(g):
    f = g.astype(np.float32)
    papel = float(np.median(f[f >= np.percentile(f, 50)]))
    tinta = float(np.percentile(f, 0.5))
    return f, papel, max(papel - tinta, 6.0), tinta


def medidas(g):
    f, papel, rango, tinta = _escala(g)
    d = np.clip((papel - f) / rango, -0.5, 1.5)                # oscuridad: 0 papel, 1 tinta
    s = cv2.GaussianBlur(d, (0, 0), 0.7)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = np.hypot(gx, gy)
    mx = cv2.dilate(mag, np.ones((3, 3), np.uint8))
    bordes = (mag >= 0.9 * mx) & (mag > 0.08)
    loc_max = cv2.dilate(s, np.ones((7, 7), np.uint8))
    loc_min = cv2.erode(s, np.ones((7, 7), np.uint8))
    rl = loc_max - loc_min
    ok = bordes & (rl > 0.5)
    ancho = float(np.median((rl[ok] / mag[ok]))) if ok.sum() > 200 else float("nan")
    zona = cv2.dilate(ok.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    medios = float(((s > 0.2) & (s < 0.8))[zona].mean()) if zona.any() else float("nan")
    # trazos: binarización y esqueleto aproximado por máximos de la transformada de distancia
    bw = (d > 0.5).astype(np.uint8)
    dt = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
    esq = (dt >= 1.0) & (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8)) - 1e-6)
    fino, grueso = esq & (dt <= 1.5), esq & (dt >= 2.5)
    od = cv2.GaussianBlur(d, (0, 0), 0.5)
    ref = float(np.percentile(od[bw > 0], 95)) if bw.any() else 1.0
    if fino.sum() > 100 and grueso.sum() > 30:
        razon = float(np.median(od[fino]) / max(np.median(od[grueso]), 1e-3))
    else:
        razon = float("nan")
    pleno = float((od[esq] >= 0.85 * ref).mean()) if esq.sum() > 100 else float("nan")
    var_esq = float(od[esq].std() / max(ref, 1e-3)) if esq.sum() > 100 else float("nan")
    halo = float(((d < -0.10) | (d > 1.10)).mean())
    return {"ancho_borde": ancho, "medios": medios, "razon_fino": razon, "pleno": pleno, "var_esq": var_esq, "halo": halo,
            "rango": rango}
