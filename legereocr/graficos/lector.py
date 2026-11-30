"""Lector clásico de gráficos (ver docs/DISENO.md): imagen + líneas del OCR -> tabla, sin modelos ni pesos.

Entrada: la imagen BGR del gráfico (o de la página con ``caja``) y las líneas que el OCR de Legere leyó en
ella. Núcleo genérico: nada de vocabulario de dominio.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .barras import leer_barras, orientacion
from .etiquetas import Etiqueta, etiquetas_de
from .formas import depurar, paleta, rectangulos, umbral_color
from .prep import inclinacion, quitar_motas, tasa_de_motas
from .leyenda import separar_muestras
from .modelo import Grafico
from .numeros import estilo_de
from .sectores import detectar_disco, leer_sectores

TOPE_LADO = 2200


def _enderezar(img: np.ndarray, etqs: list[Etiqueta], fondo) -> tuple[np.ndarray, list[Etiqueta], float]:
    ang = inclinacion(img)
    if abs(ang) < 0.25:
        return img, etqs, 0.0
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    img2 = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=tuple(int(v) for v in fondo))
    nuevas = []
    for e in etqs:
        x, y = m @ np.array([e.cx, e.cy, 1.0])
        nuevas.append(Etiqueta(e.texto, x - e.ancho / 2, y - e.alto / 2, x + e.ancho / 2, y + e.alto / 2, e.estilo))
    return img2, nuevas, ang


def _una_pasada(img: np.ndarray, etqs: list[Etiqueta], caja) -> tuple[Grafico, np.ndarray, list[Etiqueta]]:
    umbral = umbral_color(img)
    centros, _ = paleta(img)
    if len(centros) < 2:
        return Grafico("desconocido", caja, avisos=["imagen sin marcas de color"]), img, etqs
    fondo = centros[0]
    rects = rectangulos(img, centros, umbral, omitir={0}, cajas_texto=[(e.x0, e.y0, e.x1, e.y1) for e in etqs])
    disco = detectar_disco(img, fondo, umbral)
    if disco is not None:
        cx, cy, r = disco
        # lo que cae dentro de un disco son sectores, no barras (un sector de cuarto o mitad parece un rectángulo)
        fuera = [q for q in rects if math.hypot(q.cx - cx, q.cy - cy) > 0.97 * r]
    else:
        fuera = rects
    entradas, resto = separar_muestras(fuera, etqs)
    resto = depurar(resto, max(5.0, 0.006 * min(img.shape[:2])))
    barras_ok = orientacion(resto) != ""
    if disco is not None and barras_ok:
        # un disco que supera con holgura al conjunto de las demás marcas es el gráfico (los iconos de la página
        # y las muestras de leyenda alinean como «barras»)
        area_resto = sum(q.ancho * q.alto for q in resto)
        if math.pi * disco[2] ** 2 > 3.0 * area_resto:
            barras_ok = False
    if disco is not None and not barras_ok:
        return leer_sectores(img, etqs, entradas, centros, umbral, disco, caja), img, etqs
    if barras_ok:
        g = leer_barras(resto, entradas, etqs, caja)
        if g is not None:
            return g, img, etqs
    return Grafico("desconocido", caja, avisos=["ni barras alineadas ni un sector circular"]), img, etqs


def leer_grafico(img_bgr: np.ndarray, lineas, caja: tuple[float, float, float, float] | None = None) -> Grafico:
    """Lee un gráfico de barras (verticales u horizontales; simples, agrupadas o apiladas) o de sectores.

    ``lineas``: líneas del OCR (``Linea`` o dicts con ``texto``/``caja``/``palabras``) en las coordenadas de
    ``img_bgr``. ``caja``: región (x0, y0, x1, y1) de la imagen donde está el gráfico; las líneas fuera de ella
    se ignoran y la salida queda en coordenadas del recorte. Lo que no se puede leer con respaldo en la imagen
    no se emite: ``Grafico.tabla()`` omite los valores dudosos. Nunca lanza por una imagen rara."""
    t0 = time.perf_counter()
    try:
        img = img_bgr if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        etqs = etiquetas_de(lineas)
        if caja is not None:
            x0, y0, x1, y1 = (int(round(c)) for c in caja)
            alto_i, ancho_i = img.shape[:2]
            x0, x1 = min(max(0, x0), ancho_i), min(max(0, x1), ancho_i)    # una caja fuera de la imagen no recorta «desde el final»
            y0, y1 = min(max(0, y0), alto_i), min(max(0, y1), alto_i)
            img = img[y0:y1, x0:x1]
            etqs = [Etiqueta(e.texto, e.x0 - x0, e.y0 - y0, e.x1 - x0, e.y1 - y0) for e in etqs
                    if x0 <= e.cx <= x1 and y0 <= e.cy <= y1]
        h, w = img.shape[:2]
        caja_sal = (0.0, 0.0, float(w), float(h)) if caja is not None else (0.0, 0.0, float(w), float(h))
        if min(h, w) < 40:
            return Grafico("desconocido", caja_sal, avisos=["imagen demasiado pequeña"],
                           segundos=time.perf_counter() - t0)
        if max(h, w) > TOPE_LADO:
            f = TOPE_LADO / max(h, w)
            img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
            etqs = [Etiqueta(e.texto, e.x0 * f, e.y0 * f, e.x1 * f, e.y1 * f, e.estilo) for e in etqs]
        if tasa_de_motas(img) > 0.008:
            img = quitar_motas(img)          # formas y colores: el texto ya lo leyó el OCR
        est = estilo_de([e.texto for e in etqs])
        for e in etqs:
            e.estilo = est
        centros, _ = paleta(img)
        fondo = centros[0] if centros else np.array([255, 255, 255], np.float32)
        img2, etqs2, ang = _enderezar(img, etqs, fondo)
        g, _, _ = _una_pasada(img2, etqs2, caja_sal)
        if ang:
            g.avisos.append(f"enderezado {ang:.2f} grados")
        g.segundos = time.perf_counter() - t0
        return g
    except Exception as exc:  # noqa: BLE001 - una imagen rara no tumba al llamador
        return Grafico("desconocido", caja or (0.0, 0.0, 0.0, 0.0), avisos=[f"fallo: {type(exc).__name__}: {exc}"],
                       segundos=time.perf_counter() - t0)
