"""Imagen para la VISTA de una foto de documento (PDF presentable, ``mejorar``).

La imagen corregida del OCR está hecha para el reconocedor: aplana el fondo con un desenfoque grande que se derrama por el
borde duro papel/mesa (halo oscuro alrededor del papel) y su CLAHE/afilado amplifican el grano de la mesa (moteado). Para la
vista se conserva esa corrección DENTRO del papel y, fuera, los píxeles originales (misma geometría) con niveles globales.
Misma forma y misma ``Transformacion``: la capa de texto sigue alineada por construcción.
"""
from __future__ import annotations
from .. import _entorno

import os

import cv2
import numpy as np

GANANCIA_MAX = 1.6
PLUMA_PX = 1.0     # suavizado del borde de la máscara, en px a 1000 px de lado mayor


def activa() -> bool:
    """``LEGERE_VISTA_FOTO=0`` devuelve la imagen corregida del OCR tal cual (kill-switch)."""
    return _entorno.booleano("LEGERE_VISTA_FOTO", True)


def _niveles_globales(geo: np.ndarray, papel: np.ndarray) -> np.ndarray:
    """Un solo juego de niveles por canal para TODA la imagen: lleva el blanco del papel (percentil 90) a 255."""
    if geo.ndim == 2:
        geo = geo[:, :, None]
    dentro = papel > 127
    if int(dentro.sum()) < 64:
        return geo
    ganancias = []
    for c in range(geo.shape[2]):
        p = float(np.percentile(geo[:, :, c][dentro], 90))
        ganancias.append(min(GANANCIA_MAX, max(1.0, 255.0 / p)) if p > 1.0 else None)
    if _es_enorme(geo):
        # D3-5: la copia float32 de la página entera (1.7 GB a 150 Mpx) se hace por franjas; el resultado es el mismo (píxel a píxel)
        out = np.empty_like(geo)
        for y0, y1 in _franjas(geo):
            f = geo[y0:y1].astype(np.float32)
            for c, g in enumerate(ganancias):
                if g is not None:
                    f[:, :, c] *= g
            out[y0:y1] = np.clip(f, 0, 255).astype(np.uint8)
        return out
    sal = geo.astype(np.float32)
    for c, g in enumerate(ganancias):
        if g is not None:
            sal[:, :, c] *= g
    return np.clip(sal, 0, 255).astype(np.uint8)


def _es_enorme(img: np.ndarray) -> bool:
    """Más grande que el tope de trabajo de ``pre`` (``foto.lado_maximo_pre()``): solo un llamador directo con un ndarray enorme."""
    from legereocr.pre.foto import lado_maximo_pre
    return max(img.shape[:2]) > lado_maximo_pre()


def _franjas(img: np.ndarray, pixeles: int = 4_000_000):
    """Rangos de filas ``(y0, y1)`` de unos ``pixeles`` píxeles cada uno."""
    alto, ancho = img.shape[:2]
    paso = max(16, pixeles // max(1, ancho))
    return [(y, min(alto, y + paso)) for y in range(0, alto, paso)]


def _mezclar_por_franjas(corregida: np.ndarray, fuera: np.ndarray, dentro: np.ndarray, sigma: float) -> np.ndarray:
    """Igual que la mezcla de ``componer`` pero por franjas de filas: la máscara se desenfoca con un margen de filas mayor que el
    núcleo, así que cada franja da el mismo valor que la imagen entera (el borde de la imagen se refleja igual)."""
    alto = corregida.shape[0]
    margen = int(8 * sigma) + 4
    salida = np.empty_like(corregida)
    for y0, y1 in _franjas(corregida, 2_000_000):
        a, b = max(0, y0 - margen), min(alto, y1 + margen)
        m = cv2.GaussianBlur(dentro[a:b].astype(np.float32), (0, 0), sigma)[y0 - a:y1 - a]
        if corregida.ndim == 3:
            m = m[:, :, None]
        mezcla = corregida[y0:y1].astype(np.float32) * m + fuera[y0:y1].astype(np.float32) * (1.0 - m)
        salida[y0:y1] = np.clip(mezcla + 0.5, 0, 255).astype(np.uint8)
    return salida


LADO_PAPEL = 400
PAPEL_MIN = 0.02      # menos de esta fracción del cuadro no es un papel
PAPEL_MAX = 0.985     # papel que ocupa casi todo el cuadro (escaneo, foto recortada): no hay mesa que preservar
HUELLA_CAJAS = 0.012  # las cajas del OCR dilatadas (fracción del lado mayor) siempre cuentan como papel
CROMA_MAX = 14.0      # distancia (a*, b*) al papel bajo la que un píxel aislado por una sombra sigue siendo papel
SALTO_MAX = 10        # gradiente local máximo (por canal, imagen reducida a 400 px) dentro del papel; el borde papel/mesa pasa de 30


def papel_de(geo: np.ndarray, cajas=None, valido: np.ndarray | None = None) -> np.ndarray | None:
    """Máscara uint8 (255 = papel) a tamaño completo, o ``None`` si no hay mesa que preservar.

    El papel es la región conexa, sin bordes duros, que rodea a la caja más grande del OCR (o, sin cajas, al centro):
    una sombra o un degradado pasan; el borde papel/mesa corta. Antes se cierra en grises para que la tinta no la corte. Las cajas dilatadas se suman siempre: lo que el OCR leyó
    NUNCA queda fuera del papel."""
    alto, ancho = geo.shape[:2]
    f = min(1.0, LADO_PAPEL / max(alto, ancho))
    p = cv2.resize(geo, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1.0 else geo.copy()
    if p.ndim == 2:
        p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
    ko = max(3, int(0.02 * max(p.shape[:2])) | 1)       # cierre en grises: la tinta (oscura y fina) desaparece
    p = cv2.morphologyEx(p, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
    p = cv2.GaussianBlur(p, (0, 0), 1.2)
    h, w = p.shape[:2]
    semillas = []
    if cajas:
        grandes = sorted(cajas, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]), reverse=True)[:7]
        semillas = [(int((c[0] + c[2]) / 2 * f), int((c[1] + c[3]) / 2 * f)) for c in grandes]
    if not semillas:
        semillas = [(w // 2, h // 2)]
    k3 = np.ones((3, 3), np.uint8)
    gradiente = (cv2.dilate(p, k3).astype(np.int16) - cv2.erode(p, k3).astype(np.int16)).max(axis=2)
    libre = (gradiente <= SALTO_MAX).astype(np.uint8)       # sin borde duro: una sombra o un degradado pasan, el borde corta
    if valido is not None and valido.shape[:2] == (alto, ancho):
        libre &= (cv2.resize(valido, (w, h), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)    # el vacío no se inunda
    n, etiquetas = cv2.connectedComponents(libre, connectivity=4)
    votos = np.bincount([int(etiquetas[min(max(y, 0), h - 1), min(max(x, 0), w - 1)]) for x, y in semillas], minlength=n)
    votos[0] = 0
    if votos.max() == 0:
        return None
    elegidas = [int(np.argmax(votos))]
    papel = np.isin(etiquetas, elegidas).astype(np.uint8) * 255
    papel = cv2.dilate(papel, np.ones((5, 5), np.uint8))      # el anillo del borde (gradiente alto) es papel
    # un borde duro DENTRO del papel (sombra de una reja, un pliegue) deja trozos del papel fuera de la región: el papel que
    # queda en sombra conserva su color (croma), la mesa de color no
    lab = cv2.cvtColor(p, cv2.COLOR_BGR2LAB).astype(np.float32)
    nucleo = cv2.erode(papel, np.ones((5, 5), np.uint8)) > 0
    if int(nucleo.sum()) >= 25:
        ref = np.median(lab[nucleo][:, 1:], axis=0)
        cercano = np.linalg.norm(lab[:, :, 1:] - ref, axis=2) <= CROMA_MAX
        if valido is not None and valido.shape[:2] == (alto, ancho):
            cercano &= cv2.resize(valido, (w, h), interpolation=cv2.INTER_AREA) > 127
        papel = np.where(cercano, 255, papel).astype(np.uint8)
    contornos, _h = cv2.findContours(papel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    papel[:] = 0
    cv2.drawContours(papel, contornos, -1, 255, thickness=cv2.FILLED)     # rellena los huecos (firmas, sellos, tinta)
    frac = float((papel > 0).mean())
    if frac < PAPEL_MIN or frac > PAPEL_MAX:
        return None
    papel = cv2.resize(papel, (ancho, alto), interpolation=cv2.INTER_LINEAR) if f < 1.0 else papel
    papel = (papel > 127).astype(np.uint8) * 255
    if cajas:
        r = max(1, int(round(HUELLA_CAJAS * max(alto, ancho))))
        for x0, y0, x1, y1 in cajas:
            cv2.rectangle(papel, (int(x0) - r, int(y0) - r), (int(x1) + r, int(y1) + r), 255, thickness=cv2.FILLED)
    return papel


def componer(corregida: np.ndarray, geo: np.ndarray, valido: np.ndarray | None = None, cajas=None) -> np.ndarray:
    """Papel de ``corregida`` + fuera del papel ``geo`` con niveles globales. Mismas dimensiones que ``corregida``.

    ``valido``: 255 = píxel real de la foto; el vacío (desabombado, borde del giro) no tiene original y se deja la
    corregida de siempre."""
    if corregida.shape[:2] != geo.shape[:2]:
        return corregida
    papel = papel_de(geo, cajas, valido)
    if papel is None:
        return corregida
    fuera = _niveles_globales(geo, papel)
    if corregida.ndim == 2 and fuera.ndim == 3:
        fuera = fuera[:, :, 0]
    elif corregida.ndim == 3 and fuera.ndim == 2:
        fuera = cv2.cvtColor(fuera, cv2.COLOR_GRAY2BGR)
    dentro = papel > 127
    if valido is not None and valido.shape[:2] == papel.shape[:2]:
        dentro |= cv2.dilate((valido < 128).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sigma = max(0.5, PLUMA_PX * max(corregida.shape[:2]) / 1000.0)
    if _es_enorme(corregida):
        return _mezclar_por_franjas(corregida, fuera, dentro, sigma)
    m = cv2.GaussianBlur(dentro.astype(np.float32), (0, 0), sigma)
    if corregida.ndim == 3:
        m = m[:, :, None]
    mezcla = corregida.astype(np.float32) * m + fuera.astype(np.float32) * (1.0 - m)
    return np.clip(mezcla + 0.5, 0, 255).astype(np.uint8)


def vista_de(corregida: np.ndarray, vista: dict | None, cajas=None) -> np.ndarray:
    """La imagen a mirar: la compuesta si ``pre.corregir`` dejó ``geo``/``mascara``; si no, la corregida (misma referencia).

    Si ``color_legible`` dejó ``color`` (la proyección de croma que lee el OCR es gris), la base es esa imagen a color, con o sin
    ``LEGERE_VISTA_FOTO``: misma geometría, la capa de texto sigue alineada."""
    if not vista:
        return corregida
    base = vista.get("color")
    if base is None or base.shape[:2] != corregida.shape[:2]:
        base = corregida
    if not activa() or "geo" not in vista:
        return base
    return componer(base, vista["geo"], vista.get("valido"), cajas)
