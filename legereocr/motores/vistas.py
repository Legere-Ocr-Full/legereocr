"""Relectura de líneas dudosas desde otras «vistas» del recorte (test-time augmentation por línea).

El reconocedor lee cada línea UNA vez con el recorte base (caja del detector ajustada a la banda de tinta más 15 %).
Para las líneas cuya confianza queda por debajo de ``umbral`` se arman recortes alternativos de la MISMA caja (más alto
sin ajuste a la tinta, más contraste local, un poco de suavizado…), se leen en un solo lote y la línea se queda con
la lectura de mayor confianza (regla «mejor»: la fusión por ROVER y por promedio de posteriores midió peor, ver
``benchmark/vistas/RESULTADOS-vistas-oct22.md``).

Opt-in (apagado por defecto; ver el informe): ``LEGERE_VISTAS`` (``0``/vacío apaga; ``1`` = receta por
defecto; o nombres separados por comas), ``LEGERE_VISTAS_UMBRAL`` (confianza bajo la cual se relee) y
``LEGERE_VISTAS_DELTA`` (ventaja mínima de confianza para cambiar de lectura).
"""

from __future__ import annotations

from legereocr import _entorno

import math
import os
from dataclasses import replace

import cv2
import numpy as np

from .recorte import ajustar_vertical
from .reconocimiento import LineaRec, recortar_caja

RECETA_DEFECTO = ("alto12_clahe",)
UMBRAL_DEFECTO = 0.9
DELTA_DEFECTO = 0.0


def _ejes(caja: np.ndarray):
    c = caja.astype(np.float64)
    u = (c[1] - c[0] + c[2] - c[3]) / 2.0
    v = (c[3] - c[0] + c[2] - c[1]) / 2.0
    w, h = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if w < 1e-6 or h < 1e-6:
        return c.mean(0), np.array([1.0, 0.0]), np.array([0.0, 1.0]), max(w, 1.0), max(h, 1.0)
    return c.mean(0), u / w, v / h, w, h


def caja_modificada(caja: np.ndarray, esc_alto: float = 1.0, giro: float = 0.0, dx_px: float = 0.0) -> np.ndarray:
    """Caja 4x2 con el alto escalado alrededor del centro, girada ``giro`` grados y desplazada ``dx_px`` a lo largo."""
    cen, u, v, w, h = _ejes(caja)
    cen = cen + u * dx_px
    h2 = h * esc_alto
    if giro:
        a = math.radians(giro)
        ca, sa = math.cos(a), math.sin(a)
        u, v = (ca * u + sa * v), (-sa * u + ca * v)
    return np.array([cen - u * w / 2 - v * h2 / 2, cen + u * w / 2 - v * h2 / 2,
                     cen + u * w / 2 + v * h2 / 2, cen - u * w / 2 + v * h2 / 2], dtype=np.float32)


def _clahe(rc: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rc, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (4, 4)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _suavizar(rc: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(rc, (0, 0), 0.7)


def _niv_continuo(rc: np.ndarray, plo: int = 3, phi: int = 90) -> np.ndarray:
    """Niveles por línea con papel/tinta (percentiles) variables a lo largo de la línea: aplana una sombra que la cruza."""
    g = cv2.cvtColor(rc, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    v = max(3, 3 * h)
    n = max(2, w // max(v // 2, 1))
    cen = np.linspace(0, w - 1, n)
    papel, tinta = [], []
    for c in cen:
        bloque = g[:, int(max(0, c - v / 2)):int(min(w, c + v / 2 + 1))]
        papel.append(np.percentile(bloque, phi))
        tinta.append(np.percentile(bloque, plo))
    xs = np.arange(w)
    p = np.interp(xs, cen, papel).astype(np.float32)
    t = np.interp(xs, cen, tinta).astype(np.float32)
    k = max(3, (v // 2) | 1)
    p = cv2.GaussianBlur(p.reshape(1, -1), (k, 1), 0).ravel()
    t = cv2.GaussianBlur(t.reshape(1, -1), (k, 1), 0).ravel()
    rango = np.maximum(p - t, 25.0)
    return ((rc.astype(np.float32) - t[None, :, None]) / rango[None, :, None] * 255).clip(0, 255).astype(np.uint8)


# nombre -> (escala del alto, ajustar a la tinta con ese margen o None, giro, dx, post)
CATALOGO = {
    "alto12": (1.2, None, 0.0, 0.0, None),
    "alto12_clahe": (1.2, None, 0.0, 0.0, _clahe),
    "alto12_niv": (1.2, None, 0.0, 0.0, _niv_continuo),
    "alto12_suave": (1.2, None, 0.0, 0.0, _suavizar),
    "alto15": (1.5, None, 0.0, 0.0, None),
    "alto18": (1.8, None, 0.0, 0.0, None),
    "tinta30": (1.0, 0.30, 0.0, 0.0, None),
    "giro-2": (1.2, None, -2.0, 0.0, None),
}


def recorte_vista(img: np.ndarray, caja: np.ndarray, nombre: str) -> np.ndarray:
    esc, margen, giro, dx, post = CATALOGO[nombre]
    rc = recortar_caja(img, caja_modificada(np.asarray(caja, dtype=np.float32), esc, giro, dx))
    if margen is not None:
        rc = ajustar_vertical(rc, margen)
    return post(rc) if post else rc


def vistas_configuradas() -> tuple[str, ...]:
    """Receta activa según ``LEGERE_VISTAS`` (vacía = apagado)."""
    valor = os.environ.get("LEGERE_VISTAS", "").strip()
    if valor in ("", "0"):
        return ()
    if valor == "1":
        return RECETA_DEFECTO
    nombres = tuple(n.strip() for n in valor.split(",") if n.strip())
    desconocidas = [n for n in nombres if n not in CATALOGO]
    if desconocidas:
        raise ValueError(f"LEGERE_VISTAS: vistas desconocidas {desconocidas}; disponibles: {sorted(CATALOGO)}")
    return nombres


def _flotante(variable: str, defecto: float) -> float:
    return _entorno.real(variable, defecto)


def releer_con_vistas(reconocedor, img: np.ndarray, cajas: list[np.ndarray], lineas_rec: list[LineaRec],
                      devolver_logits: bool = False, vistas: tuple[str, ...] | None = None,
                      umbral: float | None = None, delta: float | None = None) -> int:
    """Relee con las vistas las líneas de ``lineas_rec`` con confianza < ``umbral`` y deja la de mayor confianza.

    Modifica ``lineas_rec`` en sitio (``cajas[i]`` ↔ ``lineas_rec[i]``). Devuelve cuántas líneas cambiaron.
    """
    vistas = vistas_configuradas() if vistas is None else vistas
    if not vistas or not len(lineas_rec):
        return 0
    umbral = _flotante("LEGERE_VISTAS_UMBRAL", UMBRAL_DEFECTO) if umbral is None else umbral
    delta = _flotante("LEGERE_VISTAS_DELTA", DELTA_DEFECTO) if delta is None else delta
    idx = [i for i, l in enumerate(lineas_rec) if l.texto.strip() and not l.confianza >= umbral]
    if not idx:
        return 0
    cambios = 0
    for nombre in vistas:
        crops, validos = [], []
        for i in idx:
            try:
                crops.append(recorte_vista(img, cajas[i], nombre))
                validos.append(i)
            except cv2.error:
                continue
        if not validos:
            continue
        nuevas = reconocedor.reconocer(img, [np.asarray(cajas[i], dtype=np.float32) for i in validos],
                                       recortes=crops, devolver_logits=devolver_logits)
        for i, nueva in zip(validos, nuevas):
            if nueva.texto.strip() and nueva.confianza > lineas_rec[i].confianza + delta:
                lineas_rec[i] = nueva
                cambios += 1
    return cambios
