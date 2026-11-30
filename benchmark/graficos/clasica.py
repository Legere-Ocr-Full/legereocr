"""ORÁCULO de la tubería clásica: tipo, categorías, nombres/colores de series, área de trazado y límites de
ejes los da la VERDAD; lo que se mide es la lectura por color y geometría.

Lo que sí hace «de verdad»: deshacer la inclinación conocida, segmentar cada serie por distancia de color,
quitar texto y líneas finas (apertura morfológica) y convertir píxeles a valores con la calibración lineal
del eje: barras = borde superior, apiladas = extensión del segmento, líneas = centro del marcador,
sectores = fracción angular por mayoría de color. Nada de OCR de marcas: es el TECHO de la clásica, no la
clásica entera.
"""
from __future__ import annotations

import cv2
import numpy as np

KER = np.ones((3, 3), np.uint8)


def _bgr(hexa: str) -> np.ndarray:
    h = hexa.lstrip("#")
    return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], np.float32)


def preparar(img: np.ndarray, e: dict) -> tuple[np.ndarray, list[float], float]:
    """(imagen sin inclinación, caja en px de ESTA imagen, umbral de color)."""
    par = e["par_degradacion"]
    caja = list(e["geometria"]["caja"])
    if par["giro"]:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), -par["giro"], 1.0)
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=(244, 244, 244))
    s = par["escala"]
    caja = [c * s for c in caja]
    umbral = 30.0 if not (par["jpeg"] or par["ruido"]) else 55.0
    return img, caja, umbral


def _mascara(img: np.ndarray, color: np.ndarray, umbral: float, abrir: bool = True) -> np.ndarray:
    d = np.linalg.norm(img.astype(np.float32) - color, axis=2)
    m = (d < umbral).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, KER) if abrir else m


def _tira(m: np.ndarray, xa: int, xb: int, y0: int, y1: int) -> np.ndarray:
    xa, xb = max(0, xa), min(m.shape[1], max(xb, xa + 1))
    return m[max(0, y0):min(m.shape[0], y1), xa:xb]


def _mediana(v: list[float]) -> float | None:
    return float(np.median(v)) if v else None


def leer(img: np.ndarray, e: dict, perturbar: bool = False) -> list[list]:
    """Tabla [[categoria, serie, valor]] leída de la imagen con la geometría de la verdad.

    ``perturbar``: oráculo débil. Desplaza la caja del área de trazado hasta ±2.5 px por lado y el máximo
    del eje un ±1.5 %, como un error razonable al calibrar los ejes con OCR de marcas (determinista por gráfico).
    """
    img, (x0, y0, x1, y1), umbral = preparar(img, e)
    g = dict(e["geometria"])
    if perturbar:
        rng = np.random.default_rng(e["semilla"])
        d = rng.uniform(-2.5, 2.5, 4)
        x0, y0, x1, y1 = x0 + d[0], y0 + d[1], x1 + d[2], y1 + d[3]
        g["lim"] = [g["lim"][0], g["lim"][1] * (1 + rng.uniform(-0.015, 0.015))] if "lim" in g else None
    s = e["par_degradacion"]["escala"]
    cats, series, tipo = e["categorias"], e["series"], e["tipo"]
    n, nombres = len(cats), list(series)
    colores = {k: _bgr(v) for k, v in g["colores"].items()}
    celdas: list[list] = []
    if tipo == "sectores":
        cx, cy = g["centro"][0] * s, g["centro"][1] * s
        r = g["radio"] * s
        nb = 720
        cuenta = {c: 0 for c in cats}
        masks = {c: _mascara(img, colores[c], umbral, abrir=False) for c in cats}
        for b in range(nb):
            ang = 2 * np.pi * (b + 0.5) / nb               # desde las 12, sentido horario
            rs = np.arange(0.35 * r, 0.95 * r, 1.0)
            xs = (cx + rs * np.sin(ang)).astype(int)
            ys = (cy - rs * np.cos(ang)).astype(int)
            ok = (xs >= 0) & (xs < img.shape[1]) & (ys >= 0) & (ys < img.shape[0])
            if not ok.any():
                continue
            votos = {c: int(masks[c][ys[ok], xs[ok]].sum()) for c in cats}
            c = max(votos, key=votos.get)
            if votos[c] > 0:
                cuenta[c] += 1
        tot = sum(cuenta.values()) or 1
        return [[c, "", 100.0 * cuenta[c] / tot] for c in cats]

    lo, top = g["lim"]
    if tipo == "barras_h":
        ancho = x1 - x0
        sy = (y1 - y0) / (n + 0.2)
        m = _mascara(img, colores[""], umbral)
        for c, nombre in enumerate(cats):
            yc = y0 + (c + 0.6) * sy
            t = _tira(m, int(x0), int(x1) + 1, int(yc - 0.15 * sy), int(yc + 0.15 * sy))
            cols = np.where(t.mean(axis=0) > 0.5)[0]
            if cols.size:
                celdas.append([nombre, "", (cols.max() + 1 + int(x0) - x0) / ancho * (top - lo) + lo])
        return celdas

    alto = y1 - y0
    sx = (x1 - x0) / (n + 0.2)
    modo = g["modo"]
    for c, cat in enumerate(cats):
        xc = x0 + (c + 0.6) * sx
        if modo == "apilado":
            for nm in nombres:
                m = _mascara(img, colores[nm], umbral)
                t = _tira(m, int(xc - 0.15 * sx), int(xc + 0.15 * sx), int(y0), int(y1) + 2)
                filas = np.where(t.mean(axis=1) > 0.3)[0]
                if filas.size:
                    celdas.append([cat, nm, (filas.max() - filas.min() + 1) / alto * (top - lo)])
        elif modo == "vertical":
            w = g["ancho_barra"]
            for j, nm in enumerate(nombres):
                xs = c - 0.4 + w * (j + 0.5)
                px = x0 + (xs + 0.6) * sx
                m = _mascara(img, colores[nm], umbral)
                t = _tira(m, int(px - 0.25 * w * sx), int(px + 0.25 * w * sx) + 1, int(y0), int(y1) + 2)
                tops = [int(np.argmax(col)) for col in t.T if col.any()]
                yt = _mediana(tops)
                if yt is not None:
                    celdas.append([cat, nm, (y1 - (yt + int(y0))) / alto * (top - lo) + lo])
        else:  # lineas
            for nm in nombres:
                m = _mascara(img, colores[nm], umbral)
                t = _tira(m, int(xc - 3), int(xc + 4), int(y0), int(y1) + 2)
                ys = np.where(t.any(axis=1))[0]
                if ys.size:
                    # el marcador es la zona más ancha: centro de las filas con más píxeles
                    cuentas = t.sum(axis=1)
                    pesos = cuentas[ys]
                    yc = float((ys * pesos).sum() / pesos.sum()) + int(y0)
                    celdas.append([cat, nm, (y1 - yc) / alto * (top - lo) + lo])
    return celdas
