"""Rellenos planos del ORIGINAL para la imagen de VISTA (``mejorar``, PDF presentable, Word).

La imagen del reconocedor (aplanado de fondo, niveles por zona, CLAHE) trata una barra, un sector o una celda de color como si fueran papel:
los rellena de cian saturado con bordes oscuros o de un núcleo pálido inventado. Lo que lee el OCR no cambia; la VISTA, en cambio, debe
llevar el color del original donde el original tiene un relleno plano: una región grande de color uniforme con borde nítido.

Un relleno plano es una componente conexa de píxeles sin gradiente (``GRAD_MAX``) que cumple tres cosas: es homogénea (el color del
degradado suave de una sombra no lo es), su color difiere del del papel (la componente plana más grande) y su borde es un escalón neto
(el borde de una sombra o de un degradado no lo es). Los huecos pequeños de la región (rótulos, texto dentro de la barra) cuentan como parte
del relleno: la vista lleva el original también ahí.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

LADO = 512              # lado mayor al que se busca (la máscara se devuelve a resolución completa)
GRAD_MAX = 4            # gradiente (máx-mín en 3x3, Lab de 8 bits) bajo el cual un píxel es plano
AREA_MIN = 0.002        # fracción mínima de la página que debe cubrir un relleno
LADO_MIN_PX = 10        # grosor mínimo (a la resolución de búsqueda): un trazo de letra gruesa no es un relleno
HOMOGENEO_P95 = 8.0     # distancia al color mediano (percentil 95) hasta la cual la región es de un solo color
DIF_PAPEL = 30.0        # distancia mínima de su color al del papel (el color de mayor área plana de la página)
MISMO_COLOR = 6.0       # dos regiones a menos de esto son del mismo color (un relleno partido por una línea de rejilla)
ESCALON = 14.0          # distancia al color de la región que marca el borde del otro lado
ESCALON_FRAC = 0.6      # fracción mínima del perímetro con escalón neto
HUECO_MAX = 0.35        # un hueco cuenta como relleno si mide menos que esta fracción de la región
MAX_REGIONES = 40


def modo() -> str:
    """``LEGERE_VISTA_RELLENOS``: ``0`` apaga los rellenos planos del original en la vista; por omisión APAGADA (opt-in: `1`)."""
    return os.environ.get("LEGERE_VISTA_RELLENOS", "0").strip() or "0"


def mascara(ref: np.ndarray) -> np.ndarray | None:
    """Máscara uint8 (255 = relleno plano) a la resolución de ``ref`` (BGR), o ``None`` si no hay ninguno."""
    if ref.ndim != 3 or ref.shape[2] < 3:
        return None
    alto, ancho = ref.shape[:2]
    f = LADO / max(alto, ancho)
    chico = cv2.resize(np.ascontiguousarray(ref[:, :, :3]), None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1.0 else np.ascontiguousarray(ref[:, :, :3])
    h, w = chico.shape[:2]
    lab = cv2.cvtColor(chico, cv2.COLOR_BGR2LAB)
    k3 = np.ones((3, 3), np.uint8)
    grad = (cv2.dilate(lab, k3).astype(np.int16) - cv2.erode(lab, k3).astype(np.int16)).max(axis=2)
    plano = (grad <= GRAD_MAX).astype(np.uint8)
    plano = cv2.morphologyEx(plano, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (LADO_MIN_PX, LADO_MIN_PX)))
    n, etiq, st, _ = cv2.connectedComponentsWithStats(plano, connectivity=4)
    area_min = AREA_MIN * h * w
    orden = [i for i in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1 if st[i, cv2.CC_STAT_AREA] >= area_min][:MAX_REGIONES]
    if len(orden) < 1:
        return None
    labf = lab.astype(np.float32)
    info = []
    for i in orden:
        x, y, bw, bh = st[i, :4]
        m = etiq[y:y + bh, x:x + bw] == i
        pix = labf[y:y + bh, x:x + bw][m]
        med = np.median(pix, axis=0)
        p95 = float(np.percentile(np.linalg.norm(pix - med, axis=1), 95))
        info.append((i, med, p95, m))
    # el papel es el color de mayor área plana (suma de las regiones del mismo color), no la región más grande: una barra puede serlo
    grupos: list[list] = []
    for i, med, p95, m in info:
        if p95 > HOMOGENEO_P95:
            continue
        for g in grupos:
            if float(np.linalg.norm(g[0] - med)) <= MISMO_COLOR:
                g[1] += int(m.sum())
                break
        else:
            grupos.append([med, int(m.sum())])
    if not grupos:
        return None
    papel = max(grupos, key=lambda g: g[1])[0]
    salida = np.zeros((h, w), np.uint8)
    for i, med, p95, m in info:
        if p95 > HOMOGENEO_P95 or float(np.linalg.norm(med - papel)) < DIF_PAPEL:
            continue
        x, y, bw, bh = st[i, :4]
        r = 6
        y0, y1, x0, x1 = max(0, y - r), min(h, y + bh + r), max(0, x - r), min(w, x + bw + r)
        reg = np.zeros((y1 - y0, x1 - x0), np.uint8)
        reg[y - y0:y - y0 + bh, x - x0:x - x0 + bw] = m
        # el anillo se toma a 2-4 px del borde: el borde mismo (antialias) tiene colores intermedios y no mide el escalón
        anillo = (cv2.dilate(reg, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(reg, np.ones((5, 5), np.uint8)) == 0)
        if int(anillo.sum()) < 8:
            continue
        d = np.linalg.norm(labf[y0:y1, x0:x1][anillo] - med, axis=1)
        d = d[d > MISMO_COLOR]          # el vecino del mismo color (el otro lado de una línea de rejilla) no es borde ni es sombra
        if d.size < max(8, 0.3 * int(anillo.sum())) or float((d >= ESCALON).mean()) < ESCALON_FRAC:
            continue
        cont, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lleno = np.zeros_like(reg)
        cv2.drawContours(lleno, cont, -1, 1, thickness=cv2.FILLED)
        huecos = (lleno > 0) & (reg == 0)
        area = int(reg.sum())
        if huecos.any():
            nh, eh, sh, _ = cv2.connectedComponentsWithStats(huecos.astype(np.uint8), connectivity=8)
            grandes = [j for j in range(1, nh) if sh[j, cv2.CC_STAT_AREA] > HUECO_MAX * area]
            if grandes:
                huecos &= ~np.isin(eh, grandes)
        salida[y0:y1, x0:x1][(reg > 0) | huecos] = 255
    if not salida.any():
        return None
    if f < 1.0:
        salida = (cv2.resize(salida, (ancho, alto), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
    # el borde de antialias queda entre el relleno y el papel: la máscara lo cubre (si no, queda un contorno de la vista)
    k = 2 * int(round(1.5 / min(f, 1.0))) + 1
    return cv2.dilate(salida, np.ones((k, k), np.uint8))
