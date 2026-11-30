"""Fiabilidad de lectura de los renglones de una foto por RELECTURA: la letra a mano y el texto gastado se leen con
menos seguridad cuando el recorte cambia; el texto impreso y nitido conserva su confianza. La confianza de la lectura
original sola no los separa (AUC 0.775 para «CER >= 0.3» en WildReceipt AJUSTE); la media de las confianzas de varias
lecturas si (0.83). La distancia de edicion entre lecturas NO aporta (AUC <= 0.77): se guarda solo como dato.

Cada renglon de confianza < ``CONF_MAX`` se relee con dos variantes del recorte: binarizado (Otsu) y ampliado x1.5. Puntaje =
media de las confianzas (original + variantes).
"""
from __future__ import annotations

import numpy as np

CONF_MAX = 0.95
ESCALA_E = 1.5
VARIANTES = ("O", "E")


def _caja4(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def _variante(img: np.ndarray, caja, nombre: str):
    import cv2
    from legereocr.motores.reconocimiento import recortar_caja
    x0, y0, x1, y1 = caja
    alto_img, ancho_img = img.shape[:2]
    cuadro = _caja4(max(0.0, x0), max(0.0, y0), min(float(ancho_img), x1), min(float(alto_img), y1))
    rec = recortar_caja(img, cuadro)
    if rec.size == 0:
        return None
    if nombre == "O":
        gris = cv2.cvtColor(rec, cv2.COLOR_BGR2GRAY) if rec.ndim == 3 else rec
        _, b = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
    return cv2.resize(rec, None, fx=ESCALA_E, fy=ESCALA_E, interpolation=cv2.INTER_CUBIC)


def inestabilidad_lineas(reconocedor, img: np.ndarray, lineas: list, conf_max: float = CONF_MAX) -> list[list[float]]:
    """``[[x0, y0, x1, y1, puntaje, conf, d_media, d_max], ...]`` de los renglones con confianza < ``conf_max``;
    ``puntaje`` = media de las confianzas de la lectura original y las de las variantes (bajo = poco fiable)."""
    from legereocr._texto_difuso import distancia_normalizada
    elegidas = []
    for ln in lineas:
        x0, y0, x1, y1 = ln.caja
        if not ln.texto.strip() or ln.confianza >= conf_max or (y1 - y0) < 4 or (x1 - x0) < 4:
            continue
        if (y1 - y0) > 1.5 * (x1 - x0):          # vertical: no se relee aquí
            continue
        elegidas.append(ln)
    if not elegidas:
        return []
    dist = [[] for _ in elegidas]
    confs = [[float(ln.confianza)] for ln in elegidas]
    for nombre in VARIANTES:
        recortes, cajas, idx = [], [], []
        for i, ln in enumerate(elegidas):
            r = _variante(img, ln.caja, nombre)
            if r is None:
                continue
            recortes.append(r)
            cajas.append(_caja4(*ln.caja))
            idx.append(i)
        if not recortes:
            continue
        for i, rec in zip(idx, reconocedor.reconocer(img, cajas, recortes=recortes)):
            a = elegidas[i].texto
            dist[i].append(distancia_normalizada(a, rec.texto))
            confs[i].append(float(rec.confianza))
    salida = []
    for ln, d, c in zip(elegidas, dist, confs):
        if d:
            salida.append([float(v) for v in ln.caja] + [round(sum(c) / len(c), 4), round(float(ln.confianza), 4),
                                                         round(sum(d) / len(d), 4), round(max(d), 4)])
    return salida
