"""Camino rápido de las páginas en blanco: una página sin tinta no necesita detector, orientación ni reconocedor.

``pagina_en_blanco`` mide sobre la imagen completa, sin perder tinta fina: el promedio por área en celdas chicas sube la
señal de un trazo de un píxel frente al ruido. La página es blanca si, tras quitar el fondo local, casi ninguna celda
queda más oscura que el ruido propio de la página. Una página con tinta evidente sale antes, por una muestra salteada
que no toca el resto de los píxeles (``_tinta_evidente``): esa salida solo dice «NO está en blanco». Ante la duda (papel oscuro, sombras,
manchas, ruido alto) NO es blanca y sigue el camino de siempre: este camino solo gana tiempo, nunca contenido.

``LEGERE_BLANCO=0`` lo apaga (la ablación vuelve a la ruta completa).
"""
from __future__ import annotations
from . import _entorno

import os

import cv2
import numpy as np

PAPEL_MIN = 140            # nivel del papel (moda) por debajo del cual no se decide: fondo oscuro, texto claro
DESVIO_MIN = 3             # una celda cuenta como tinta si es al menos esto más oscura que el papel...
SIGMAS = 5.0               # ...y más de estas veces el ruido robusto (MAD) de la página
CELDAS_MAX = 6             # con más celdas con tinta que esto, la página NO está en blanco (cabe un punto, no un trazo)
VENTANA_FONDO = 9          # lado (en celdas de la copia chica, 4x4 celdas cada una) de la ventana del fondo local: ~140 px a 300 DPI
LADO_CELDA = 900           # una celda cubre ~max(lado)/LADO_CELDA píxeles: el bloque crece con la resolución
MANCHA_MIN = 8             # una mancha suave (logo difuso, sello pálido, foto sin bordes) es al menos esto más oscura que el papel...
MANCHA_AREA = 0.0005       # ...y cubre al menos esta fracción de la copia chica, sin tocar su borde (el viñeteo y las sombras sí lo tocan)
PASO_MUESTRA = 8           # salida temprana: 1 píxel de cada 8x8 (una página con texto no paga la medida completa)
SALTO_TINTA = 60           # un píxel de la muestra al menos esto más oscuro que el papel es tinta segura...
PIXELES_TINTA = 200        # ...y con más de estos la página tiene tinta sin duda (unas pocas líneas ya los superan)


def activo() -> bool:
    return _entorno.booleano("LEGERE_BLANCO", True)


def _bloque(alto: int, ancho: int) -> int:
    return int(min(8, max(1, round(max(alto, ancho) / LADO_CELDA))))


def _tinta_evidente(img: np.ndarray) -> bool:
    """La muestra salteada ya prueba que la página tiene tinta. Solo descarta: ``False`` no dice que esté en blanco."""
    m = img[::PASO_MUESTRA, ::PASO_MUESTRA]
    if m.ndim == 3:
        m = np.minimum(np.minimum(m[:, :, 0], m[:, :, 1]), m[:, :, 2])
    hist = cv2.calcHist([np.ascontiguousarray(m)], [0], None, [256], [0, 256]).ravel()
    papel = int(np.argmax(hist))
    return papel >= SALTO_TINTA and float(hist[:papel - SALTO_TINTA + 1].sum()) > PIXELES_TINTA


def medir(img: np.ndarray) -> dict:
    """``{"papel": nivel, "ruido": σ, "umbral": niveles, "celdas": n, "bloque": k}`` de una imagen BGR/gris uint8.

    La imagen se reduce por promedio de área en celdas de ``bloque`` px (el promedio sube la señal de un trazo fino frente
    al ruido), se toma el canal más oscuro (tinta de cualquier color) y se resta el fondo local (mediana de una ventana
    grande, sobre una copia aún más chica). ``celdas`` cuenta las celdas más oscuras que su fondo por encima del umbral:
    el mayor entre ``DESVIO_MIN`` niveles y ``SIGMAS`` veces el ruido robusto de la página.
    """
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    alto, ancho = img.shape[:2]
    k = _bloque(alto, ancho)
    if k > 1:
        img = cv2.resize(img, (max(ancho // k, 1), max(alto // k, 1)), interpolation=cv2.INTER_AREA)
    if img.ndim == 3:
        oscuro = np.minimum(np.minimum(img[:, :, 0], img[:, :, 1]), img[:, :, 2])   # tinta de cualquier color
    else:
        oscuro = img
    oscuro = np.ascontiguousarray(oscuro)
    papel = int(np.argmax(cv2.calcHist([oscuro], [0], None, [256], [0, 256]).ravel()))
    # fondo local: la mediana de una ventana mucho mayor que un trazo quita sombras y viñeteo; la tinta queda como desvío
    chico = cv2.resize(oscuro, (max(oscuro.shape[1] // 4, 1), max(oscuro.shape[0] // 4, 1)), interpolation=cv2.INTER_AREA)
    fondo = cv2.resize(cv2.medianBlur(chico, VENTANA_FONDO), (oscuro.shape[1], oscuro.shape[0]),
                       interpolation=cv2.INTER_LINEAR)
    oscura = cv2.calcHist([cv2.subtract(fondo, oscuro)], [0], None, [256], [0, 256]).ravel().astype(np.int64)
    clara = cv2.calcHist([cv2.subtract(oscuro, fondo)], [0], None, [256], [0, 256]).ravel().astype(np.int64)
    hist = np.concatenate([clara[:0:-1], oscura])           # índice 255 + d: d = fondo - celda, de -255 a 255
    acum = np.cumsum(hist)
    mediana = int(np.searchsorted(acum, acum[-1] / 2.0)) - 255
    dist = np.abs(np.arange(511) - 255 - mediana)
    orden = np.argsort(dist, kind="stable")
    mad = float(dist[orden][int(np.searchsorted(np.cumsum(hist[orden]), acum[-1] / 2.0))])
    ruido = 1.4826 * mad
    umbral = max(float(DESVIO_MIN), SIGMAS * ruido)
    celdas = int(hist[int(np.floor(umbral)) + 1 + 255:].sum())
    return {"papel": papel, "ruido": round(ruido, 2), "umbral": round(umbral, 1), "celdas": celdas, "bloque": k,
            "manchas": _manchas(chico, max(float(MANCHA_MIN), SIGMAS * ruido))}


def _manchas(chico: np.ndarray, hondura: float) -> int:
    """Manchas suaves que el fondo local (mediana) se come por ser grandes: regiones compactas, más oscuras que el papel por
    ``hondura`` niveles, que no tocan el borde de la copia chica (el viñeteo y la sombra de la mano sí lo tocan: no cuentan)."""
    papel = int(np.argmax(cv2.calcHist([chico], [0], None, [256], [0, 256]).ravel()))
    mascara = (chico < papel - hondura).astype(np.uint8)
    if not mascara.any():
        return 0
    n, _, est, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    alto, ancho = mascara.shape
    minimo = max(4.0, MANCHA_AREA * alto * ancho)
    return sum(1 for i in range(1, n)
               if est[i, cv2.CC_STAT_AREA] >= minimo and est[i, 0] > 0 and est[i, 1] > 0
               and est[i, 0] + est[i, 2] < ancho and est[i, 1] + est[i, 3] < alto)


def pagina_en_blanco(img: np.ndarray) -> tuple[bool, dict]:
    """``(en_blanco, medida)``; con ``LEGERE_BLANCO=0`` o una imagen sin píxeles, nunca en blanco."""
    if not activo() or img is None or getattr(img, "size", 0) == 0 or img.dtype != np.uint8:
        return False, {}
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if _tinta_evidente(img):
        return False, {"tinta_evidente": True}
    m = medir(img)
    return bool(m["papel"] >= PAPEL_MIN and m["celdas"] <= CELDAS_MAX and m["manchas"] == 0), m
