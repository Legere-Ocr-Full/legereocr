"""Parte B, laboratorio: variantes de AGRUPADO en filas del layout-texto, re-puntuadas sin re-correr el modelo.

Cada variante recibe las líneas confiables de una ``Pagina`` y devuelve, por línea, la ``y`` con la que se agrupa
(``y`` corregida por inclinación / curvatura SOLO para agrupar: las cajas y el texto no cambian) y la tolerancia.
"""
from __future__ import annotations

import sys
from pathlib import Path
from statistics import median

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from legereocr.post.confianza import lineas_confiables  # noqa: E402
import importlib  # noqa: E402

lt = importlib.import_module("legereocr.salidas.layout_texto")   # ``from legereocr.salidas import layout_texto`` da la FUNCIÓN


def _centros(lineas):
    x = np.array([(l.caja[0] + l.caja[2]) / 2 for l in lineas], float)
    y = np.array([(l.caja[1] + l.caja[3]) / 2 for l in lineas], float)
    h = np.array([l.caja[3] - l.caja[1] for l in lineas], float)
    return x, y, h


def pendiente_global(x, y, h, tope_dy: float = 0.9, min_dx: float = 3.0) -> float:
    """Mediana de dy/dx entre pares de cajas casi alineadas y separadas en x (misma fila con inclinación)."""
    hm = float(np.median(h)) if len(h) else 0.0
    if hm <= 0 or len(x) < 3:
        return 0.0
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    ok = (dx > min_dx * hm) & (np.abs(dy) < tope_dy * hm)
    if ok.sum() < 3:
        return 0.0
    return float(np.median(dy[ok] / dx[ok]))


def y_inclinada(lineas, iteraciones: int = 2):
    x, y, h = _centros(lineas)
    s_tot = 0.0
    yc = y.copy()
    for _ in range(iteraciones):
        s = pendiente_global(x, yc, h, tope_dy=0.9 if _ == 0 else 0.6)
        yc = yc - s * (x - x.mean())
        s_tot += s
    return yc, s_tot


def y_banda(lineas, ventana: float = 6.0):
    """Inclinación LOCAL (por banda vertical): la pendiente se mide con los vecinos de ±ventana alturas."""
    x, y, h = _centros(lineas)
    hm = float(np.median(h)) if len(h) else 0.0
    if hm <= 0 or len(x) < 4:
        return y, 0.0
    sg = pendiente_global(x, y, h)
    yc = y.copy()
    loc = np.zeros(len(x))
    for i in range(len(x)):
        m = np.abs(y - y[i]) <= ventana * hm
        if m.sum() >= 6:
            loc[i] = pendiente_global(x[m], y[m], h[m])
        else:
            loc[i] = sg
        # mezcla con la global si la local es ruidosa (pocas parejas)
    return y - loc * (x - x.mean()), float(np.mean(loc))


def _agrupar_ids(yc, h_ref, tol):
    """Ids de fila por cercanía de ``yc`` al centro medio de la fila en curso (misma regla del layout actual)."""
    orden = np.argsort(yc)
    ids = np.zeros(len(yc), int)
    grupo = -1
    media = suma = n = None
    for i in orden:
        if grupo >= 0 and yc[i] - media <= tol:
            suma += yc[i]; n += 1; media = suma / n
        else:
            grupo += 1; suma = yc[i]; n = 1; media = yc[i]
        ids[i] = grupo
    return ids


def y_curva(lineas, grado: int = 2, rondas: int = 2, tol_f: float = 0.5):
    """Inclinación global + curvatura: se ajusta un polinomio de los residuos intra-fila contra x (robusto)."""
    x, y, h = _centros(lineas)
    hm = float(np.median(h)) if len(h) else 0.0
    yc, _ = y_inclinada(lineas)
    if hm <= 0 or len(x) < 8:
        return yc, 0.0
    xn = (x - x.mean()) / max(x.std(), 1.0)
    for _ in range(rondas):
        ids = _agrupar_ids(yc, hm, tol_f * hm * 1.15)
        res = np.zeros(len(x)); cuenta = np.bincount(ids)
        medias = np.bincount(ids, weights=yc) / np.maximum(cuenta, 1)
        res = yc - medias[ids]
        ok = cuenta[ids] >= 2
        if ok.sum() < 8:
            break
        c = np.polyfit(xn[ok], res[ok], grado)
        for _it in range(2):               # reponderar: descartar los residuos grandes
            e = res[ok] - np.polyval(c, xn[ok])
            k = np.abs(e) < 2.0 * max(np.median(np.abs(e)) * 1.4826, 0.05 * hm)
            if k.sum() < 8:
                break
            c = np.polyfit(xn[ok][k], res[ok][k], grado)
        yc = yc - np.polyval(c, xn)
    return yc, 0.0


def layout_variante(pagina, variante: str = "base", tol: float = 0.5) -> str:
    """Layout-texto de ``pagina`` con la variante de agrupado indicada (ver ``VARIANTES``)."""
    lineas = [l for l in lineas_confiables(pagina) if l.texto]
    if not lineas:
        return ""
    met = lt._metricas_de_pagina(lineas)
    if met is None:
        return "\n".join(l.texto for l in lineas)
    ancho_celda, alto_fila = met
    ancho_celda = lt._celda_comprimida(lineas, ancho_celda)
    proy = [lt._proyectar_linea(l, ancho_celda) for l in lineas]
    if variante == "base":
        yc = np.array([p[0] for p in proy])
    elif variante == "incl":
        yc, _ = y_inclinada(lineas)
    elif variante == "banda":
        yc, _ = y_banda(lineas)
    elif variante == "curva":
        yc, _ = y_curva(lineas)
    else:
        raise ValueError(variante)
    proy2 = [(float(y), p[1], p[2]) for y, p in zip(yc, proy)]
    return lt._renderizar_filas(_agrupar_y(proy2, alto_fila, tol), alto_fila)


def _agrupar_y(proy, alto_fila, tol):
    umbral = alto_fila * tol
    grupos = []
    for y, col, txt in sorted(proy, key=lambda p: p[0]):
        if grupos and y - grupos[-1][0] <= umbral:
            g = grupos[-1]; g[1] += y; g[2] += 1; g[0] = g[1] / g[2]; g[3].append((col, txt))
        else:
            grupos.append([y, y, 1, [(col, txt)]])
    return [(g[0], g[3]) for g in grupos]


VARIANTES = ["base", "incl", "banda", "curva"]
