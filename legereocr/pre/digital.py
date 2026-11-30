"""Página NACIDA DIGITAL (gráfico, infografía, diapositiva, PDF nativo rasterizado): la vista es el ORIGINAL.

El reconocedor lee una imagen corregida (aplanado de fondo, niveles, CLAHE, proyección de croma) y la VISTA (``mejorar``, PDF presentable)
partía de esa imagen: un relleno grande de color (una burbuja, una barra, una celda) se lavaba como si fuera papel. Una página que nunca
pasó por un sensor no necesita ninguna corrección fotométrica: su vista es el original, con la misma geometría (mismo escalado y giro) para
que la capa de texto siga alineada. El OCR NO cambia: solo la vista.

Señal: el papel (la región plana más grande, sin el halo del texto) de una página digital es EXACTAMENTE plano (diferencia 0 entre vecinos);
en un escaneo o una foto lleva grano de sensor, de JPEG de cámara o gradiente de iluminación, y casi ningún píxel es exacto.
"""
from __future__ import annotations
from .. import _entorno

import os

import cv2
import numpy as np

PLANO_MAX = 6          # diferencia máxima entre vecinos (3x3, por canal) para que un píxel cuente como «plano»
EROSION = 5            # el halo del texto (antialias) no cuenta: se mide el núcleo de las regiones planas
EXACTO_MIN = 0.70      # fracción mínima de píxeles EXACTAMENTE planos en la región plana mayor (medido: gráficos 1.0; infografías 0.7-1.0 en 85 %; recibos y fotos nuevos < 0.65)
NUCLEO_MIN = 0.02      # fracción mínima de la página que debe ser núcleo plano para poder medir
UNIFORME_MIN = 0.50    # fracción mínima de esa región que es de UN solo color (papel digital: >= 0.7; sombra o gradiente cuantizados: ~0.1)
ESQUINA_MAX = 0.30     # una esquina con viñeta suave (oscura y con gradiente, no plana) delata un escaneo con sombra que la vista de techo sabe quitar
PAPEL_GRANO_MAX = 0.03  # si la región plana mayor es OSCURA (marco negro de escáner, mesa negra de una foto) y hay papel claro con grano suave, no es digital
TOPE_MPX = 2.0         # se mide en una ventana central de hasta este tamaño (a resolución nativa: el ruido no sobrevive a reducir)


def activa() -> bool:
    """``LEGERE_VISTA_DIGITAL=0`` apaga la vista original de las páginas nacidas digitales (kill-switch)."""
    return _entorno.booleano("LEGERE_VISTA_DIGITAL", True)


def medir(img: np.ndarray) -> dict:
    """Señales de la página: ``exacto`` (fracción exactamente plana de la región plana mayor), ``nucleo``."""
    a = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    a = a[:, :, :3]
    alto, ancho = a.shape[:2]
    if alto * ancho > TOPE_MPX * 1e6:
        f = (TOPE_MPX * 1e6 / (alto * ancho)) ** 0.5
        h, w = int(alto * f), int(ancho * f)
        y0, x0 = (alto - h) // 2, (ancho - w) // 2
        a = a[y0:y0 + h, x0:x0 + w]
    k3 = np.ones((3, 3), np.uint8)
    rango = (cv2.dilate(a, k3).astype(np.int16) - cv2.erode(a, k3).astype(np.int16)).max(axis=2)
    nucleo = cv2.erode((rango <= PLANO_MAX).astype(np.uint8), np.ones((EROSION, EROSION), np.uint8))
    frac = float(nucleo.mean())
    if frac < NUCLEO_MIN:
        return {"exacto": 0.0, "nucleo": frac}
    _n, etiq, st, _ = cv2.connectedComponentsWithStats(nucleo, connectivity=4)
    mayor = etiq == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    px = a[mayor][::4]
    clave = (px[:, 0].astype(np.int32) << 16) | (px[:, 1].astype(np.int32) << 8) | px[:, 2]
    valores, cuenta = np.unique(clave, return_counts=True)
    j = int(np.argmax(cuenta))
    moda = valores[j]
    lum = float(((moda >> 16) & 255) + ((moda >> 8) & 255) + (moda & 255)) / 3.0
    grano = 0.0
    if lum < 60:
        gris = a.astype(np.int16).mean(axis=2)
        suave = ((gris > 120) & (rango >= 1) & (rango <= PLANO_MAX)).astype(np.uint8)
        grano = float(cv2.erode(suave, np.ones((EROSION, EROSION), np.uint8)).mean())
    return {"exacto": float((rango[mayor] == 0).mean()), "nucleo": frac, "uniforme": float(cuenta[j] / len(px)),
            "esquina": _esquina_suave(img, lum), "papel_grano": grano}


def _esquina_suave(img: np.ndarray, lum: float) -> float:
    """Segunda esquina más afectada (de la página ENTERA, no de la ventana): fracción de píxeles más oscuros que el papel con gradiente suave."""
    a = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    a = a[:, :, :3]
    alto, ancho = a.shape[:2]
    c = max(4, int(0.10 * min(alto, ancho)))
    k3 = np.ones((3, 3), np.uint8)
    zonas = []
    for ys, xs in ((slice(0, c), slice(0, c)), (slice(0, c), slice(ancho - c, ancho)),
                   (slice(alto - c, alto), slice(0, c)), (slice(alto - c, alto), slice(ancho - c, ancho))):
        z = np.ascontiguousarray(a[ys, xs])
        r = (cv2.dilate(z, k3).astype(np.int16) - cv2.erode(z, k3).astype(np.int16)).max(axis=2)
        zonas.append(float(((z.astype(np.int16).mean(axis=2) < lum - 30) & (r >= 1) & (r <= 6)).mean()))
    return sorted(zonas)[-2]


def nacida_digital(img: np.ndarray) -> bool:
    m = medir(img)
    return m["exacto"] >= EXACTO_MIN and m.get("uniforme", 1.0) >= UNIFORME_MIN and m.get("esquina", 0.0) <= ESQUINA_MAX         and m.get("papel_grano", 0.0) < PAPEL_GRANO_MAX


# ---- página mixta: un escaneo con sombra u oscuro pegado en una página nativa ----
# La vista de una página digital es el original, pero un escaneo ilegible pegado (papel gris oscuro o medio en sombra, croma nula) queda
# oscuro: ahí la vista de techo (corregida) lo vuelve legible. Sobre una rejilla de teselas de TESELA px NATIVOS se busca un bloque grande,
# de croma baja y CON GRANO (píxeles no exactamente planos: el papel digital es exacto; un escaneo, no), casi convexo, que además tenga una
# parte oscura. Al bloque entero (su envolvente convexa) se le pega la vista corregida; el resto de la página es el original.
TESELA = 16
MIXTA_AREA_MIN = 0.05      # fracción mínima de la página del bloque
MIXTA_AREA_MAX = 0.60      # un bloque casi de toda la página es una foto o un fondo, no un recorte pegado
MIXTA_CROMA_MAX = 2.0      # croma Lab media de las teselas (escaneo en gris; una foto o una captura de color queda como el original)
MIXTA_GRANO_MIN = 0.25     # fracción de píxeles de una tesela con grano SUAVE (diferencia 1..PLANO_MAX con los vecinos): el texto digital casi no tiene
MIXTA_SOLIDO_MIN = 0.80    # área del bloque / área de su envolvente convexa
MIXTA_OSCURO = 67.0        # luminancia media (0-100) de una tesela «oscura»
MIXTA_OSCURO_MIN = 0.25    # fracción de las teselas del bloque que son oscuras (papel oscuro o con sombra)
MIXTA_GRANO_REAL_MIN = 0.20    # fracción de píxeles del bloque que difieren de su mediana 5x5: el grano de sensor sí; un degradado suave (barra, esfera) casi no
MIXTA_ESTRUCTURA_MAX = 0.27    # fracción de píxeles que difieren >= 2 de su media 5x5: un escaneo (<= 0.24 medido) tiene poca; una captura con texto y bordes nítidos, mucha


def activa_mixta() -> bool:
    """``LEGERE_VISTA_MIXTA=0`` apaga el recuadro de vista corregida sobre escaneos oscuros pegados en una página digital."""
    return _entorno.booleano("LEGERE_VISTA_MIXTA", True)


def region_ilegible(img: np.ndarray) -> np.ndarray | None:
    """Máscara uint8 (1 = región) de los bloques de escaneo oscuro o en sombra pegados en una página digital, o ``None`` si no hay."""
    a = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    a = a[:, :, :3]
    alto, ancho = a.shape[:2]
    th, tw = alto // TESELA, ancho // TESELA
    if th < 8 or tw < 8:
        return None
    lab = cv2.cvtColor(cv2.resize(a, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    lum = lab[..., 0] * (100.0 / 255.0)
    cro = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    gris = cro < MIXTA_CROMA_MAX
    if float(((lum < MIXTA_OSCURO) & gris).mean()) < MIXTA_AREA_MIN * MIXTA_OSCURO_MIN:
        return None                      # sin nada oscuro y gris: no hay nada que rescatar (salida barata para casi toda página digital)
    k3 = np.ones((3, 3), np.uint8)
    rango = (cv2.dilate(a, k3).astype(np.int16) - cv2.erode(a, k3).astype(np.int16)).max(axis=2)
    grano = cv2.resize(((rango >= 1) & (rango <= PLANO_MAX)).astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA) >= MIXTA_GRANO_MIN
    cand = cv2.morphologyEx((grano & gris).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))      # corta los puentes con una foto o un texto vecino
    n, etiq, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
    total = th * tw
    full = np.zeros((alto, ancho), np.uint8)
    for i in range(1, n):
        ar = int(st[i, cv2.CC_STAT_AREA])
        if ar < MIXTA_AREA_MIN * total or ar > MIXTA_AREA_MAX * total:
            continue
        x, y, w, h = (int(v) for v in st[i, :4])
        sel = etiq[y:y + h, x:x + w] == i
        cont, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cont:
            continue
        hull = cv2.convexHull(np.vstack(cont))
        if ar / max(cv2.contourArea(hull), 1.0) < MIXTA_SOLIDO_MIN:
            continue
        if float((lum[y:y + h, x:x + w][sel] < MIXTA_OSCURO).mean()) < MIXTA_OSCURO_MIN:
            continue
        crop = np.ascontiguousarray(a[y * TESELA:(y + h) * TESELA, x * TESELA:(x + w) * TESELA])
        gc = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        m_px = cv2.resize(sel.astype(np.uint8), (gc.shape[1], gc.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        gf = gc.astype(np.float32)
        if float((np.abs(gf - cv2.medianBlur(gc, 5).astype(np.float32))[m_px] >= 1).mean()) < MIXTA_GRANO_REAL_MIN:
            continue
        if float((np.abs(gf - cv2.blur(gf, (5, 5)))[m_px] >= 2).mean()) > MIXTA_ESTRUCTURA_MAX:
            continue
        # se pega el bloque mismo (con sus huecos cerrados), no su envolvente: una foto pegada al borde del recorte no debe entrar
        bloque = cv2.morphologyEx(sel.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        full[y * TESELA:(y + h) * TESELA, x * TESELA:(x + w) * TESELA] |= cv2.resize(
            bloque, (w * TESELA, h * TESELA), interpolation=cv2.INTER_NEAREST)[:alto - y * TESELA, :ancho - x * TESELA]
    if not full.any():
        return None
    return cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TESELA + 1, TESELA + 1)))
