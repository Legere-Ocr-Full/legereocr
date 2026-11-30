"""Variantes de deteccion para recibos. El nombre de una variante es una lista de fragmentos separada por '.':

    base                      el detector del perfil tal cual (mapa en cache)
    b0.15  c0.3  k1.6  fast   umbral binario, umbral de caja, unclip, modo de puntaje 'fast'
    (se combinan: b0.15.c0.3.k1.6)

Los fragmentos de las pasadas extra (D2/D3) se anaden mas abajo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from detlab import cajas_de


@dataclass
class Datos:
    img: np.ndarray
    mapa: np.ndarray
    rx: float
    ry: float
    lim: int
    forma: tuple


@dataclass
class Contexto:
    ocr: object
    det: object
    rec: object


def _parametros(partes: list[str]) -> dict:
    kw: dict = {}
    for p in partes:
        if p.startswith("b"):
            kw["umbral_binario"] = float(p[1:])
        elif p.startswith("c") and p[1:2].isdigit():
            kw["umbral_caja"] = float(p[1:])
        elif p.startswith("k"):
            kw["ratio_unclip"] = float(p[1:])
        elif p == "fast":
            kw["score_modo"] = "fast"
    return kw


def generar(nombre: str, ctx: Contexto, d: Datos) -> list[np.ndarray]:
    partes = nombre.split(".") if nombre != "base" else []
    # los decimales llevan '.', asi que se re-agrupan: 'b0' '15' -> 'b0.15'
    fr: list[str] = []
    for p in partes:
        if fr and p.isdigit() and fr[-1][-1:].isdigit() and ("." not in fr[-1]) and fr[-1][0] in "bck":
            fr[-1] = fr[-1] + "." + p
        else:
            fr.append(p)
    kw = _parametros([p for p in fr if p[0] in "bck" or p == "fast"])
    extra = [p for p in fr if not (p[0] in "bck" or p == "fast")]
    cajas = cajas_de(d.mapa, d.rx, d.ry, d.forma, ctx.det, **kw)
    for e in extra:
        cajas = PASADAS[e](cajas, ctx, d, kw)
    return cajas


PASADAS: dict = {}


# ---------------------------------------------------------------- D2: segunda pasada sobre el residuo
import cv2  # noqa: E402

from detlab import mapa_de, mascara  # noqa: E402


def _fondo(img: np.ndarray) -> np.ndarray:
    """Color de relleno = mediana del papel (pixeles claros) para tapar lo ya hallado."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    umbral = np.percentile(g, 60)
    m = g >= umbral
    return np.median(img[m], axis=0).astype(np.uint8) if m.any() else np.array([255, 255, 255], np.uint8)


def _realzar(img: np.ndarray, modo: str) -> np.ndarray:
    if modo == "n":
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    if modo == "c":
        l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    elif modo == "m":      # estirar contraste local: restar fondo (cierre morfologico grande) y normalizar
        k = max(15, int(min(img.shape[:2]) * 0.03) | 1)
        fondo = cv2.morphologyEx(l, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        fondo = cv2.GaussianBlur(fondo, (0, 0), k / 3)
        n = cv2.divide(l, fondo, scale=235)
        l = cv2.normalize(n, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def pasada2(modo="c", b=0.1, c=0.3, k=1.4, conf_min=0.5, cobertura_max=0.3, dil=0.15):
    def f(cajas, ctx, d, kw):
        img2 = d.img.copy()
        relleno = _fondo(d.img)
        for cj in cajas:
            ctr = cj.mean(0)
            cj2 = ctr + (cj - ctr) * (1 + dil)
            cv2.fillPoly(img2, [cj2.astype(np.int32)], tuple(int(x) for x in relleno))
        img2 = _realzar(img2, modo)
        mapa2, rx, ry = mapa_de(ctx.det, img2, d.lim)
        nuevas = cajas_de(mapa2, rx, ry, d.forma, ctx.det, umbral_binario=b, umbral_caja=c, ratio_unclip=k)
        if not nuevas:
            return cajas
        union = mascara(cajas, d.forma) if cajas else np.zeros((1, 1), np.uint8)
        buenas = []
        for n in nuevas:
            mn = mascara([n], d.forma)
            if union.shape == mn.shape and (mn & union).sum() / max(1, mn.sum()) >= cobertura_max:
                continue
            buenas.append(n)
        if buenas and conf_min > 0:
            lr = ctx.rec.reconocer(d.img, buenas)
            buenas = [n for n, r in zip(buenas, lr)
                      if r.confianza >= conf_min and any(ch.isalnum() for ch in r.texto)]
        return cajas + buenas
    return f


PASADAS.update({
    "p2": pasada2("c"),
    "p2n": pasada2("n"),
    "p2m": pasada2("m"),
    "p2b": pasada2("c", b=0.08, c=0.25),
    "p2k": pasada2("c", conf_min=0.0),
    "p2c7": pasada2("c", conf_min=0.7),
})
