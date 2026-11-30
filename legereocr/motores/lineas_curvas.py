"""Líneas quebradas por pliegue o abombado: polígono del mapa de DBNet y recorte rectificado.

``minAreaRect`` convierte una línea con cambio de pendiente (pliegue) en un rectángulo ancho que
arrastra fondo y el reconocedor lee basura. Aquí se mide la RECTITUD de cada línea sobre el
polígono del mapa de probabilidad (contorno binarizado igual que el detector) y, solo si no es
recta, se recorta siguiendo su línea central (polilínea suavizada, muestreo por la normal) para
que el reconocedor la vea horizontal.

Nada se activa sin señal medible: ``analizar_poligonos`` devuelve el ``desvio`` (desviación máxima de
la línea central respecto a su recta de ajuste, en alturas de línea) y el llamador decide con
``UMBRAL_DESVIO``. Una línea recta jamás pasa por aquí (misma imagen, mismo recorte).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .deteccion import UMBRAL_BINARIO, preprocesar

# desviación de la línea central (en alturas de línea) a partir de la cual se considera no recta
UMBRAL_DESVIO = 0.35
LADO_MIN_ALTO = 4.0          # px de mapa: motas fuera
RELACION_MIN = 2.0           # largo/alto mínimo para ser una línea
FACTOR_ALTO = 2.4            # alto del recorte = alto del mapa x 2.4 (el unclip de la caja normal)
ALTO_MAX_RECORTE = 400


@dataclass
class PoligonoLinea:
    """Una línea del mapa, en píxeles de la imagen original."""

    caja: tuple[float, float, float, float]      # envolvente x0,y0,x1,y1
    desvio: float                                 # desviación máx. de la línea central / alto (0 = recta)
    pendiente_max: float                          # |dv/du| máximo de la línea central (tan del ángulo)
    centro: np.ndarray                            # (n,2) puntos x,y de la línea central
    normal: np.ndarray                            # (n,2) normal unitaria en cada punto
    alto: float                                   # alto medio de la línea en px


def mapa_probabilidad(detector, img_bgr: np.ndarray, limite_lado: int) -> tuple[np.ndarray, float, float]:
    """Mapa de DBNet de la imagen y los ratios mapa -> imagen (misma entrada que ``detectar``)."""
    sesion = detector._asegurar_sesion()
    tensor, rx, ry = preprocesar(img_bgr, limite_lado)
    mapa = sesion.run(None, {detector._nombre_entrada: tensor})[0][0, 0]
    return mapa, rx, ry


def _suavizar(y: np.ndarray, k: int = 5) -> np.ndarray:
    if len(y) < k:
        return y
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def _analizar_contorno(c: np.ndarray, rx: float, ry: float) -> PoligonoLinea | None:
    pts = c.reshape(-1, 2).astype(np.float64) * np.array([rx, ry])
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    largo, corto = max(w, h), min(w, h)
    if corto < LADO_MIN_ALTO or largo < RELACION_MIN * corto:
        return None
    # eje largo del rectángulo mínimo
    th = np.deg2rad(ang if w >= h else ang + 90.0)
    eu = np.array([np.cos(th), np.sin(th)])
    if eu[0] < 0:
        eu = -eu
    if eu[0] < 0.7:
        return None        # línea vertical: el reconocedor la tumba aparte
    ev = np.array([-eu[1], eu[0]])
    u = pts @ eu
    v = pts @ ev
    u0, u1 = float(u.min()), float(u.max())
    paso = max(2.0, corto / 3.0)
    n = max(5, int((u1 - u0) / paso))
    bordes = np.linspace(u0, u1 + 1e-6, n + 1)
    idx = np.clip(np.digitize(u, bordes) - 1, 0, n - 1)
    uc, vc, hs = [], [], []
    for b in range(n):
        m = idx == b
        if m.sum() < 2:
            continue
        uc.append(float(u[m].mean()))
        vc.append(float((v[m].min() + v[m].max()) / 2))
        hs.append(float(v[m].max() - v[m].min()))
    if len(uc) < 4:
        return None
    uc, vc, hs = np.array(uc), _suavizar(np.array(vc)), np.array(hs)
    alto = float(np.median(hs))
    if alto < LADO_MIN_ALTO:
        return None
    b, a = np.polyfit(uc, vc, 1)
    desvio = float(np.max(np.abs(vc - (a + b * uc))) / alto)
    der = np.gradient(vc, uc)
    centro = np.stack([uc, vc], 1) @ np.stack([eu, ev])        # u,v -> x,y
    normal = np.stack([-der, np.ones_like(der)], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    normal = normal[:, 0:1] * eu[None] + normal[:, 1:2] * ev[None]
    caja = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
    return PoligonoLinea(caja=caja, desvio=desvio, pendiente_max=float(np.max(np.abs(der))),
                         centro=centro, normal=normal, alto=alto)


def analizar_poligonos(mapa: np.ndarray, rx: float, ry: float,
                       umbral_binario: float = UMBRAL_BINARIO) -> list[PoligonoLinea]:
    """Un ``PoligonoLinea`` por contorno del mapa (binarizado y dilatado como en el detector)."""
    binario = (mapa > umbral_binario).astype(np.uint8)
    binario = cv2.dilate(binario, np.ones((2, 2), np.uint8))
    contornos, _ = cv2.findContours(binario, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    res = []
    for c in contornos:
        if len(c) < 12:
            continue
        p = _analizar_contorno(c, rx, ry)
        if p is not None:
            res.append(p)
    return res


def recortar_rectificado(img: np.ndarray, p: PoligonoLinea) -> np.ndarray | None:
    """Tira horizontal de la línea siguiendo su línea central (muestreo por la normal)."""
    d = np.linalg.norm(np.diff(p.centro, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    largo = float(s[-1])
    alto = int(round(min(ALTO_MAX_RECORTE, p.alto * FACTOR_ALTO)))
    ancho = int(round(largo))
    if ancho < 8 or alto < 8:
        return None
    t = np.linspace(0.0, largo, ancho)
    cx = np.interp(t, s, p.centro[:, 0])
    cy = np.interp(t, s, p.centro[:, 1])
    nx = np.interp(t, s, p.normal[:, 0])
    ny = np.interp(t, s, p.normal[:, 1])
    off = (np.arange(alto, dtype=np.float32) - (alto - 1) / 2.0)[:, None]
    mx = (cx[None] + off * nx[None]).astype(np.float32)
    my = (cy[None] + off * ny[None]).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def emparejar(caja: tuple[float, float, float, float], poligonos: list[PoligonoLinea],
              minimo: float = 0.5) -> PoligonoLinea | None:
    """Polígono cuya envolvente cae (>= ``minimo`` de su área) dentro de la caja de la línea; el de más solape."""
    x0, y0, x1, y1 = caja
    mejor, mejor_s = None, minimo
    for p in poligonos:
        a0, b0, a1, b1 = p.caja
        ia = max(0.0, min(x1, a1) - max(x0, a0)) * max(0.0, min(y1, b1) - max(y0, b0))
        area = max((a1 - a0) * (b1 - b0), 1e-6)
        s = ia / area
        if s > mejor_s:
            mejor, mejor_s = p, s
    return mejor


def rescatar_dudosas(img: np.ndarray, dudosas: list, reconocedor, detector, limite_det: int,
                     umbral: float, *, ganancia_min: float, min_alfanum: int,
                     desvio_min: float = UMBRAL_DESVIO, max_lineas: int = 25,
                     decodificador=None, hotwords=None) -> tuple[list, list, dict]:
    """Re-lee con recorte rectificado las dudosas cuyo polígono NO es recto.

    Mismo contrato que ``api._reocr_dudosas`` (``rescatadas, aun_dudosas, contadores``) y misma
    regla de sustitución (gana por ``ganancia_min`` o cruza ``umbral``; jamás empeora). Sin dudosas
    con contenido no hace NADA (ni siquiera corre el detector).
    """
    from dataclasses import replace

    from .. import post

    cont = {"n_curvas_intentadas": 0, "n_curvas_mejoradas": 0, "n_curvas_rescatadas": 0}
    dudosas = list(dudosas)
    cand = [i for i, ln in enumerate(dudosas) if sum(c.isalnum() for c in ln.texto) >= min_alfanum]
    if not cand:
        return [], dudosas, cont
    mapa, rx, ry = mapa_probabilidad(detector, img, limite_det)
    polis = analizar_poligonos(mapa, rx, ry)
    elegidas, recortes, cajas = [], [], []
    for i in cand:
        p = emparejar(dudosas[i].caja, polis)
        if p is None or p.desvio < desvio_min:
            continue
        rc = recortar_rectificado(img, p)
        if rc is None:
            continue
        elegidas.append(i)
        recortes.append(rc)
        x0, y0, x1, y1 = p.caja
        cajas.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32))
        if len(elegidas) >= max_lineas:
            break
    if not elegidas:
        return [], dudosas, cont
    cont["n_curvas_intentadas"] = len(elegidas)
    extra = {"devolver_logits": True} if decodificador is not None else {}
    nuevas = reconocedor.reconocer(img, cajas, recortes=recortes, **extra)
    if decodificador is not None:
        for nueva in nuevas:
            if nueva.ctc is not None:
                decodificador.decodificar_linea(nueva, hotwords=hotwords)
                nueva.ctc = None
    for i, nueva in zip(elegidas, nuevas):
        vieja = dudosas[i]
        if sum(c.isalnum() for c in nueva.texto) < min_alfanum:
            continue
        if nueva.confianza >= vieja.confianza + ganancia_min or nueva.confianza >= umbral:
            y0, y1 = vieja.caja[1], vieja.caja[3]
            dudosas[i] = replace(vieja, texto=nueva.texto, confianza=float(nueva.confianza),
                                 palabras=[replace(q, caja=(q.caja[0], y0, q.caja[2], y1))
                                           for q in nueva.palabras])
            cont["n_curvas_mejoradas"] += 1
    rescatadas, aun = post.filtrar(dudosas, umbral)
    cont["n_curvas_rescatadas"] = len(rescatadas)
    return rescatadas, aun, cont


def releer_curvas(img: np.ndarray, lineas: list, reconocedor, detector, limite_det: int, *,
                  ganancia_min: float, min_alfanum: int, desvio_min: float = UMBRAL_DESVIO,
                  decodificador=None, hotwords=None, max_lineas: int = 80) -> tuple[list, dict]:
    """Re-lee TODA línea cuyo polígono no es recto (antes del filtro de confianza) y conserva la mejor.

    Una línea quebrada puede leerse con confianza media (0.8) y salir mal: la señal es el polígono, no la
    confianza. Sustituye solo si la relectura gana por ``ganancia_min``. Devuelve ``(lineas, contadores)``;
    sin ninguna línea no recta, ``lineas`` es la misma lista y el costo es el del mapa de detección.
    """
    from dataclasses import replace

    cont = {"n_curvas_intentadas": 0, "n_curvas_mejoradas": 0}
    cand = [i for i, ln in enumerate(lineas) if sum(c.isalnum() for c in ln.texto) >= min_alfanum]
    if not cand:
        return lineas, cont
    mapa, rx, ry = mapa_probabilidad(detector, img, limite_det)
    polis = analizar_poligonos(mapa, rx, ry)
    if not any(p.desvio >= desvio_min for p in polis):
        return lineas, cont
    elegidas, recortes, cajas = [], [], []
    for i in cand:
        p = emparejar(lineas[i].caja, polis)
        if p is None or p.desvio < desvio_min:
            continue
        rc = recortar_rectificado(img, p)
        if rc is None:
            continue
        elegidas.append(i)
        recortes.append(rc)
        x0, y0, x1, y1 = p.caja
        cajas.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32))
        if len(elegidas) >= max_lineas:
            break
    if not elegidas:
        return lineas, cont
    cont["n_curvas_intentadas"] = len(elegidas)
    extra = {"devolver_logits": True} if decodificador is not None else {}
    nuevas = reconocedor.reconocer(img, cajas, recortes=recortes, **extra)
    if decodificador is not None:
        for nueva in nuevas:
            if nueva.ctc is not None:
                decodificador.decodificar_linea(nueva, hotwords=hotwords)
                nueva.ctc = None
    lineas = list(lineas)
    for i, nueva in zip(elegidas, nuevas):
        vieja = lineas[i]
        if sum(c.isalnum() for c in nueva.texto) < min_alfanum:
            continue
        if nueva.confianza >= vieja.confianza + ganancia_min:
            y0, y1 = vieja.caja[1], vieja.caja[3]
            lineas[i] = replace(vieja, texto=nueva.texto, confianza=float(nueva.confianza),
                                palabras=[replace(q, caja=(q.caja[0], y0, q.caja[2], y1))
                                          for q in nueva.palabras])
            cont["n_curvas_mejoradas"] += 1
    return lineas, cont


# páginas con pliegue: al menos este número de líneas no rectas (una línea suelta no es un pliegue)
MIN_LINEAS_PLIEGUE = 3


def contar_no_rectas(detector, img: np.ndarray, limite_det: int,
                     desvio_min: float = UMBRAL_DESVIO) -> int:
    """Número de líneas de la página con polígono no recto (un pase del detector)."""
    mapa, rx, ry = mapa_probabilidad(detector, img, limite_det)
    return sum(p.desvio >= desvio_min for p in analizar_poligonos(mapa, rx, ry))


def desplegar_pagina(img: np.ndarray, detector, limite_det: int, modelos_dir=None,
                     minimo: int = MIN_LINEAS_PLIEGUE) -> np.ndarray | None:
    """UVDoc de página entera, SOLO si hay pliegue medido; ``None`` si la página es plana o no hay modelo.

    La señal es ``contar_no_rectas >= minimo``: una página limpia no la dispara (desvío <= 0.13 frente a
    0.6-1.4 en pliegues) y sale intacta, sin tocar el modelo.
    """
    from ..pre.foto import desabombar

    if contar_no_rectas(detector, img, limite_det) < minimo:
        return None
    try:
        return desabombar(img, modelos_dir)
    except (cv2.error, ValueError, ZeroDivisionError):
        return None


def gana_despliegue(n_buenas: int, conf: float | None, n_buenas_nuevo: int, conf_nuevo: float | None,
                    ganancia: float = 0.01, retencion: float = 0.9) -> bool:
    """El despliegue gana si sube la confianza media y no pierde texto (>= 90 % de las líneas buenas).

    No sirve el criterio del nivel 2 (más líneas buenas): al enderezar, líneas partidas se funden y el
    número baja aunque el texto mejore (medido: 19 -> 18 líneas con confianza 0.86 -> 0.99).
    """
    if n_buenas_nuevo < retencion * n_buenas:
        return False
    return (conf_nuevo or 0.0) >= (conf or 0.0) + ganancia
