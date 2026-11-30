"""Sectores (tarta/anillo): ángulo de cada color -> porcentaje; porcentajes impresos verificados contra lo medido."""
from __future__ import annotations

import math
import re

import cv2
import numpy as np

from .etiquetas import Etiqueta
from .formas import mascara_color, paleta
from .leyenda import Entrada
from .modelo import Grafico, ValorGrafico
from .numeros import candidatos

# «Nombre 41,2 %» o «41,2 % Nombre»: rótulo con el nombre y el porcentaje en la misma línea
_NOM_NUM = re.compile(r"^(?P<n>.*?[^\d\s%.,:;\-])[\s:;\-]*(?P<v>\d[\d.,]*)\s*%?\s*$")
_NUM_NOM = re.compile(r"^(?P<v>\d[\d.,]*)\s*%[\s:;\-]*(?P<n>.*[^\d\s%.,:;\-].*)$")


PCT_SECTOR_MIN = 2.0    # % del círculo bajo el cual un sector medido solo por ángulo no se emite como confiable

def _nombre_y_valor(e: Etiqueta) -> tuple[str, list[float]]:
    """(nombre, valores) de un rótulo; el nombre queda vacío si el rótulo es solo un número."""
    c = e.valores
    if c:
        return "", c
    m = _NOM_NUM.match(e.texto.strip()) or _NUM_NOM.match(e.texto.strip())
    if not m:
        return "", []
    v = candidatos(m.group("v"), e.estilo)
    return (m.group("n").strip(" -:;•·"), v) if v else ("", [])

NB = 720                      # intervalos angulares (0.5 grados)


def detectar_disco(img: np.ndarray, fondo: np.ndarray, umbral: float) -> tuple[float, float, float] | None:
    """(cx, cy, radio) del mayor blob circular de color, o None."""
    h, w = img.shape[:2]
    fg = (np.linalg.norm(img.astype(np.float32) - fondo, axis=2) > umbral).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mejor = None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.02 * w * h:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r < 0.12 * min(h, w):
            continue
        if area / (math.pi * r * r) >= 0.86 and (mejor is None or area > mejor[0]):
            mejor = (area, cx, cy, r)
    return None if mejor is None else (mejor[1], mejor[2], mejor[3])


def leer_sectores(img: np.ndarray, etqs: list[Etiqueta], entradas: list[Entrada], centros, umbral: float,
                  disco: tuple[float, float, float], caja_img) -> Grafico:
    cx, cy, r = disco
    h, w = img.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    en_disco = ((xx - cx) ** 2 + (yy - cy) ** 2 <= (0.97 * r) ** 2).astype(np.uint8)
    cen, pes = paleta(img, en_disco, min_frac=0.012, fusion=40.0)
    blanco = np.array([245, 245, 245], np.float32)
    util = [(c, p) for c, p in zip(cen, pes) if np.linalg.norm(c - blanco) > 28]
    avisos: list[str] = []
    if len(util) < 2:
        return Grafico("sectores", caja_img, avisos=["menos de dos colores de sector"])
    cen = [c for c, _ in util]
    # distancia de cada píxel a cada color de la paleta
    dist = np.stack([np.linalg.norm(img.astype(np.float32) - c, axis=2) for c in cen], 0)
    etiqueta_px = np.argmin(dist, axis=0)
    ok_px = np.min(dist, axis=0) < umbral + 8
    votos = np.zeros((NB, len(cen)), np.int32)
    rs = np.arange(0.35 * r, 0.95 * r, 1.0)
    for b in range(NB):
        ang = 2 * math.pi * (b + 0.5) / NB                # desde las 12, sentido horario
        xs = np.clip((cx + rs * math.sin(ang)).astype(int), 0, w - 1)
        ys = np.clip((cy - rs * math.cos(ang)).astype(int), 0, h - 1)
        sel = ok_px[ys, xs]
        if sel.any():
            votos[b] = np.bincount(etiqueta_px[ys, xs][sel], minlength=len(cen))
    lab = np.where(votos.sum(1) > 0, votos.argmax(1), -1)
    cubierto = float(np.mean(lab >= 0))
    if cubierto < 0.8:
        avisos.append("sectores poco legibles")
    if (lab >= 0).sum() == 0:
        return Grafico("sectores", caja_img, avisos=avisos + ["sin sectores"])
    # rellena huecos (líneas blancas entre sectores) con el vecino más cercano
    idx = np.where(lab >= 0)[0]
    lleno = lab.copy()
    for b in np.where(lab < 0)[0]:
        d = np.minimum((idx - b) % NB, (b - idx) % NB)
        lleno[b] = lab[idx[np.argmin(d)]]
    # cortes: rotar para que el inicio caiga en un cambio de color
    cambios = [b for b in range(NB) if lleno[b] != lleno[b - 1]]
    if not cambios:
        return Grafico("sectores", caja_img, avisos=avisos + ["un solo color"])
    ini = cambios[0]
    rot = np.roll(lleno, -ini)
    tramos: list[list[int]] = []                         # [color, n, inicio_bin]
    for k, c in enumerate(rot):
        if tramos and tramos[-1][0] == c:
            tramos[-1][1] += 1
        else:
            tramos.append([int(c), 1, (k + ini) % NB])
    # absorbe tramos de menos de 3 intervalos (texto, ruido) en el anterior
    limpio: list[list[int]] = []
    for t in tramos:
        if t[1] < 3 and limpio:
            limpio[-1][1] += t[1]
        else:
            limpio.append(t)
    if len(limpio) > 1 and limpio[0][0] == limpio[-1][0]:
        limpio[0][1] += limpio[-1][1]
        limpio[0][2] = limpio[-1][2]
        limpio.pop()
    total = sum(t[1] for t in limpio)

    # ---- nombres por leyenda (color del sector ~ color de la muestra)
    def nombre_de(color_bgr: np.ndarray) -> str:
        mejor, d0 = "", umbral + 12
        for en in entradas:
            c = centros[en.color]
            d = float(np.linalg.norm(c - color_bgr))
            if d < d0:
                mejor, d0 = en.etiqueta.texto, d
        return mejor

    en_leyenda = {id(en.etiqueta) for en in entradas}
    # ---- porcentajes impresos: cada rótulo con número se asigna a UN sector. Primero por valor (el rótulo con
    # hilo guía puede caer en el ángulo de otro sector), con el ángulo como desempate; lo que no cuadra con
    # ningún sector cae en el sector de su ángulo (queda dudoso: «no cuadra»).
    imp: dict[int, list[float]] = {}
    nom_imp: dict[int, str] = {}
    pct_j = [100.0 * t[1] / total for t in limpio]
    rotulos = []
    for e in etqs:
        if id(e) in en_leyenda:
            continue
        nom_e, c = _nombre_y_valor(e)
        if not c:
            continue
        dx, dy = e.cx - cx, e.cy - cy
        if math.hypot(dx, dy) > 1.7 * r:
            continue
        rotulos.append((nom_e, c, int(((math.atan2(dx, -dy)) % (2 * math.pi)) / (2 * math.pi) * NB) % NB))
    pares = []
    for i, (_, c, b) in enumerate(rotulos):
        for j, t in enumerate(limpio):
            d = min(abs(x - pct_j[j]) for x in c)
            if d <= 2.0:
                ang = 0 if (b - t[2]) % NB < t[1] else min((b - (t[2] + t[1])) % NB, (t[2] - b) % NB)
                pares.append((d + 0.01 * ang, i, j))
    usados_r: set[int] = set()
    for _, i, j in sorted(pares):
        if i not in usados_r and j not in imp:
            usados_r.add(i)
            imp[j] = rotulos[i][1]
            if rotulos[i][0]:
                nom_imp[j] = rotulos[i][0]
    for i, (nom_e, c, b) in enumerate(rotulos):
        if i in usados_r:
            continue
        for j, t in enumerate(limpio):
            if (b - t[2]) % NB < t[1]:
                if j not in imp:
                    imp[j] = c
                    if nom_e:
                        nom_imp[j] = nom_e
                break

    vals: list[ValorGrafico] = []
    nombres: list[str] = []
    for j, t in enumerate(limpio):
        pct = 100.0 * t[1] / total
        nom = nombre_de(cen[t[0]]) or nom_imp.get(j, "")
        nombres.append(nom)
        if j in imp:
            mejor = min(imp[j], key=lambda x: abs(x - pct))
            if abs(mejor - pct) <= 2.0:
                vals.append(ValorGrafico(nom, "", mejor, 0.97, "impreso"))
                continue
            vals.append(ValorGrafico(nom, "", round(pct, 1), 0.3, "angulo", True,
                                     f"el impreso {mejor:g} no cuadra con el ángulo"))
            continue
        conf = 0.9 if cubierto >= 0.9 else 0.6
        if pct < PCT_SECTOR_MIN:         # sin número impreso, una rodaja tan fina suele ser la costura entre dos sectores
            vals.append(ValorGrafico(nom, "", round(pct, 1), 0.3, "angulo", True,
                                     "sector muy fino sin porcentaje impreso (¿costura entre sectores?)"))
            continue
        vals.append(ValorGrafico(nom, "", round(pct, 1), conf, "angulo", conf < 0.6))
    if any(not n for n in nombres):
        avisos.append("sector sin nombre en la leyenda")
    suma_imp = sum(v.valor for v in vals if v.origen == "impreso")
    if imp and len(imp) == len(limpio) and abs(suma_imp - 100.0) > 3.0:
        avisos.append(f"los porcentajes impresos suman {suma_imp:.1f}")
        for v in vals:
            v.dudoso = True
    buenos = [v.confianza for v in vals if not v.dudoso]
    return Grafico("sectores", caja_img, vals, "", [], nombres, "angulo",
                   float(np.mean(buenos)) if buenos else 0.0, avisos)
