"""Lectura de sellos (circulares, ovalados y rectangulares) con texto en arco o recto.

Es una capa de LECTURA opt-in sobre la imagen corregida: deja ``pagina.diagnostico["sellos"]`` y NO toca
las líneas de la página (el texto del sello no entra al texto principal: cambiaría el CER). Sin modelo
nuevo: usa el mismo detector y reconocedor del pipeline.

Método (vía «clásica», ver ``benchmark/sellos/RESULTADOS.md``)
1. **Localizar.** Tinta de color (croma alto: azul, rojo, violeta) -> cierre morfológico -> contornos;
   cada uno se acepta si su casco es una elipse (o un rectángulo) con ANILLO de tinta en el borde. Los
   sellos de tinta negra se buscan con círculos de Hough validados con el mismo criterio de anillo.
2. **Aislar la tinta.** En un sello de color el gris se sustituye por el croma normalizado: el texto
   negro de la página, y las firmas negras, que lo cruzan desaparecen antes de leer.
3. **Desenrollar.** La elipse se lleva a círculo y se pasa a polares: el anillo de texto queda como
   una tira horizontal (borde exterior arriba). La tira girada 180 grados da el sentido contrario (texto
   del arco inferior, con las letras mirando al centro). Se prolonga por un lado para no cortar lo que
   cruza la costura. Cada tira pasa por el detector y el reconocedor; si una línea sale en las dos, gana
   la de mayor confianza.
4. **Centro y rectangulares.** El disco interior (o el rectángulo enderezado) se lee recto, a 0 y 180.
"""
from __future__ import annotations
from . import _entorno

import logging
import math
import os
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

__all__ = ["Candidato", "localizar_sellos", "leer_sello", "sellos_de_pagina", "lectura_valida", "anotar_pagina", "sellos_activos", "texto_alternativo",
           "fecha_de", "tinta_aislada"]

_log = logging.getLogger("legereocr.sellos")

_CROMA_MIN = 28               # max(B,G,R)-min(B,G,R) mínimo de la tinta de color
_LADO_MIN_FRAC = 0.05         # lado menor mínimo del sello (fracción del lado menor de la página)
_LADO_MAX_FRAC = 0.75
_RATIO_EJES_MIN = 0.5
_CIRCULAR_DESDE = 0.88
_ELIPSE_AJUSTE = (0.85, 1.15)  # área del casco / área de la elipse
_ANILLO_MIN = 0.75
_RECT_LLENO_MIN = 0.90
_LADO_MARCO_MIN = 0.50        # cobertura mínima de tinta de CADA lado visible de un sello rectangular
_RECT_ASPECTO = (1.2, 5.0)
_CONF_MIN = 0.50              # una línea de sello por debajo de esto se descarta
_RADIO_ANILLO_INT = (0.30, 0.82)
_CIERRE_ANCHO = 0.045         # cierre morfológico de la segunda pasada de tinta de color (fracción del lado menor)
_RELLENO_MAX = 0.60           # un sello es tinta fina: más relleno del interior es un logo o un bloque sólido
_TRAZOS_MIN = 4               # y lleva letras (trozos sueltos de tinta); un logo de una pieza no
_RELLENO_MAX_OSCURA = 0.75    # tinta oscura (sellos negros de caucho, relieves): el umbral de gris la rellena mas; se tolera hasta aqui
_TRAZOS_OSCURA = 5            # ...siempre que traiga letras sueltas (un disco negro o un logo macizo no); su texto no suele ser legible
_VISIBLE_MIN = 0.45           # fracción mínima de la elipse dentro de la página para aceptar un sello cortado por el borde
_AZUL_DIF = 7                # B - max(R, G) mínimo de la tinta negro-azulada (croma bajo, tono azul)
_CONF_VALIDA = 0.60          # confianza mínima de una línea para contar como texto de sello
_CHARS_VALIDA = 4             # caracteres legibles que debe traer un candidato de letras claras
_CHARS_VALIDA_DUDOSO = 10     # y uno dudoso (sin letras en tinta)
_CHARS_ARCO = 5               # de ellos, en el arco si es redondo
_PROY_K = 1.4                 # nivel de la tinta (x su percentil 90) que satura en la proyección cromática
_PROY_SUAVE = 0.5
_ANILLO_PICO = 0.5            # un anillo de sello cubre más de la mitad de las direcciones a su radio
_BANDA_MIN = 0.09             # ancho mínimo (fracción del radio) de una banda de texto entre dos anillos
_CENTRO_PX = 220.0            # radio al que se lleva el centro antes de leerlo
_MARGEN_BANDA = 0.02          # la banda de texto se recorta esto (fracción del radio) por dentro de cada línea de anillo
_SUFICIENTE = (0.93, 8)       # confianza media y letras con las que una lectura se da por buena sin probar la otra tinta
_CROMA_TENUE = 14             # croma mínimo de la tinta desvaída (tercera pasada, solo si no es el tinte del papel)
_TENUE_PAGINA_MAX = 0.03      # si más de esta fracción de la página pasa ese croma, es ruido o papel teñido: no se usa
_AZUL_PAGINA_MAX = 0.03       # si más de esta fracción de la página es «azulada», es el tinte del papel: no se usa


def sellos_activos(parametro: bool = False) -> bool:
    import os
    return bool(parametro) or _entorno.booleano("LEGERE_SELLOS", False)


@dataclass
class Candidato:
    forma: str                                   # circular | ovalado | rectangular
    caja: tuple[int, int, int, int]              # x0,y0,x1,y1
    centro: tuple[float, float]
    ejes: tuple[float, float]                    # semiejes (a >= b) o semilados (largo, corto)
    angulo: float                                # grados, eje mayor respecto de +x
    color: bool                                  # tinta de color (se aísla por croma)
    rasgos: dict = field(default_factory=dict)   # medidas que separan sello de logo (ver ``_rasgos``)
    croma_min: int = _CROMA_MIN                  # croma con que se aisló su tinta al localizarlo (menor en tinta desvaída)
    bajo_croma: bool = False                     # tinta negro-azulada (croma bajo): se halló por tono, no por croma
    parcial: bool = False                        # cortado por el borde de la página
    dudoso: bool = False                         # forma de sello pero sin letras en tinta: solo vale si el OCR la confirma
    macizo: bool = False                         # sello negro de caucho muy entintado (relleno alto con letras): no se lee, se acepta por forma y trazos


# ------------------------------------------------------------------ localizar

def _croma(img: np.ndarray) -> np.ndarray:
    m = img.max(axis=2).astype(np.int16) - img.min(axis=2).astype(np.int16)
    return m.astype(np.uint8)


def _mascara_azul(suave: np.ndarray) -> np.ndarray:
    """Tinta negro-azulada: oscura (más que el papel) y con el azul por encima del rojo y el verde, aunque el croma sea
    bajo. El texto negro de la página no pasa (su azul-menos-resto es ruido); un tinte general del papel, tampoco."""
    g = cv2.cvtColor(suave, cv2.COLOR_BGR2GRAY)
    oscuro = g < 0.88 * float(np.percentile(g, 95))
    dif = suave[..., 0].astype(np.int16) - suave[..., 1:].max(axis=2)
    return ((dif >= _AZUL_DIF) & oscuro).astype(np.uint8) * 255


def _anillo(mascara: np.ndarray, puntos: np.ndarray) -> float:
    h, w = mascara.shape
    xs = np.clip(np.round(puntos[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(puntos[:, 1]).astype(int), 0, h - 1)
    return float(mascara[ys, xs].mean())


def _puntos_elipse(c, a, b, ang, k: float, n: int = 180) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    x, y = a * k * np.cos(t), b * k * np.sin(t)
    return np.stack([c[0] + x * ca - y * sa, c[1] + x * sa + y * ca], axis=1)


def _anillo_elipse(mascara_gruesa: np.ndarray, c, a, b, ang) -> float:
    """Máxima cobertura de tinta en una corona fina alrededor del borde (el casco queda algo por fuera)."""
    return max(_anillo(mascara_gruesa, _puntos_elipse(c, a, b, ang, k)) for k in (0.90, 0.94, 0.97, 1.0))


def _validar_contorno(cnt, mascara_gruesa: np.ndarray, color: bool, lado_pag: int):
    x, y, w, h = cv2.boundingRect(cnt)
    if min(w, h) < _LADO_MIN_FRAC * lado_pag or max(w, h) > _LADO_MAX_FRAC * max(mascara_gruesa.shape):
        return None
    hull = cv2.convexHull(cnt)
    if len(hull) < 5:
        return None
    area_h = cv2.contourArea(hull)
    if area_h < 1:
        return None
    (cx, cy), (d1, d2), ang = cv2.fitEllipse(hull)
    a, b = max(d1, d2) / 2, min(d1, d2) / 2
    if d1 < d2:
        ang += 90
    if b / a >= _RATIO_EJES_MIN:
        ajuste = area_h / (math.pi * a * b)
        if _ELIPSE_AJUSTE[0] <= ajuste <= _ELIPSE_AJUSTE[1]:
            if _anillo_elipse(mascara_gruesa, (cx, cy), a, b, ang) >= _ANILLO_MIN:
                forma = "circular" if b / a >= _CIRCULAR_DESDE else "ovalado"
                return Candidato(forma, (x, y, x + w, y + h), (cx, cy), (a, b), ang % 180, color)
    (rx, ry), (rw, rh), rang = cv2.minAreaRect(hull)
    largo, corto = max(rw, rh), min(rw, rh)
    if corto < 1 or not (_RECT_ASPECTO[0] <= largo / corto <= _RECT_ASPECTO[1]):
        return None
    if area_h / (rw * rh) < _RECT_LLENO_MIN:
        return None
    caja = cv2.boxPoints(((rx, ry), (rw, rh), rang)).astype(np.float32)
    perim = np.concatenate([np.linspace(caja[i], caja[(i + 1) % 4], 60, endpoint=False) for i in range(4)])
    centro = np.array([rx, ry], np.float32)
    hh, ww = mascara_gruesa.shape
    parcial = _toca_borde(cnt, mascara_gruesa.shape)
    mejor = 0.0
    lados = [0.0] * 4                     # mejor cobertura de cada lado: un marco las tiene todas; un bloque de texto, no
    visibles = [True] * 4
    for k in (0.94, 0.97, 1.0):
        p = centro + (perim - centro) * k
        dentro = np.ones(len(p), bool)
        if parcial:                       # lo que está sobre el borde de la página es el corte, no el marco
            dentro = (p[:, 0] > 3) & (p[:, 0] < ww - 4) & (p[:, 1] > 3) & (p[:, 1] < hh - 4)
            if dentro.sum() < _VISIBLE_MIN * len(perim):
                continue
        mejor = max(mejor, _anillo(mascara_gruesa, p[dentro]))
        for i in range(4):
            lado_p = p[60 * i:60 * (i + 1)][dentro[60 * i:60 * (i + 1)]]
            visibles[i] = len(lado_p) >= 30
            if len(lado_p) >= 30:
                lados[i] = max(lados[i], _anillo(mascara_gruesa, lado_p))
    if mejor < 0.70 or min(l for l, v in zip(lados, visibles) if v) < _LADO_MARCO_MIN:
        return None
    ang_l = rang if rw >= rh else rang + 90
    return Candidato("rectangular", (x, y, x + w, y + h), (rx, ry), (largo / 2, corto / 2), ang_l % 180, color,
                     parcial=parcial)


def _rasgos(img: np.ndarray, c: Candidato, lado: int = 240) -> dict:
    """Medidas del candidato en un recorte normalizado a ``lado`` px: relleno de tinta del interior, número de trazos
    sueltos (letras) y fracción visible de la elipse. Un sello es tinta fina con letras; un logo, relleno sólido o de una
    pieza (sin letras sueltas)."""
    x0, y0, x1, y1 = c.caja
    m = int(0.12 * max(x1 - x0, y1 - y0))
    ox, oy = max(0, x0 - m), max(0, y0 - m)
    roi = img[oy:y1 + m, ox:x1 + m]
    if roi.size == 0:
        return {}
    f = lado / max(x1 - x0, y1 - y0, 1)
    roi = cv2.resize(roi, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    cx, cy = (c.centro[0] - ox) * f, (c.centro[1] - oy) * f
    a, b = c.ejes[0] * f, c.ejes[1] * f
    alto, ancho = roi.shape[:2]
    suave = cv2.blur(roi, (3, 3))
    cr = _croma(suave)
    if c.color:
        ink = cr >= c.croma_min
        if c.bajo_croma:
            ink = ink | (_mascara_azul(suave) > 0)
    else:
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        ink = g < 0.6 * float(np.percentile(g, 95))

    def zona(k: float) -> np.ndarray:
        z = np.zeros((alto, ancho), np.uint8)
        if c.forma == "rectangular":
            caja = cv2.boxPoints(((cx, cy), (2 * a * k, 2 * b * k), c.angulo)).astype(np.int32)
            cv2.fillConvexPoly(z, caja, 1)
        else:
            cv2.ellipse(z, (int(cx), int(cy)), (max(1, int(a * k)), max(1, int(b * k))), c.angulo, 0, 360, 1, -1)
        return z > 0
    z82, z90 = zona(0.82), zona(0.90)
    n82 = max(int(z82.sum()), 1)
    relleno = float((ink & z82).sum()) / n82
    nl, _, st, _ = cv2.connectedComponentsWithStats((ink & z90).astype(np.uint8), 8)
    areas = st[1:, cv2.CC_STAT_AREA] if nl > 1 else np.zeros(0, int)
    trazos = int(((areas >= 8) & (areas <= 0.05 * n82)).sum())
    area_el = math.pi * a * b * 0.82 ** 2 if c.forma != "rectangular" else 4 * a * b * 0.82 ** 2
    visible = min(1.0, n82 / max(area_el, 1.0))
    return {"relleno": round(relleno, 3), "trazos": trazos, "visible": round(visible, 3)}


def _veredicto(c: Candidato) -> str:
    """«si» (tinta fina y con letras), «no» (relleno sólido: logo o bloque) o «dudoso» (forma de sello pero con pocas
    letras en tinta: sello desvaído o aro de logo). En un sello cortado por el borde, los trazos se piden en proporción
    a lo visible."""
    r = c.rasgos
    if not r:
        return "si"
    if r["relleno"] > _RELLENO_MAX:
        if c.color or r["relleno"] > _RELLENO_MAX_OSCURA or r["trazos"] < _TRAZOS_OSCURA:
            return "no"
        return "si"
    minimo = max(2, round(_TRAZOS_MIN * r.get("visible", 1.0)))
    return "si" if r["trazos"] >= minimo else "dudoso"


def _validar_parcial(cnt, mascara_gruesa: np.ndarray, color: bool, lado_pag: int):
    """Sello cortado por el borde de la página: la elipse se ajusta SOLO con los puntos del contorno que no están sobre
    el borde, y el anillo se exige únicamente en la parte de la elipse que cae dentro de la página."""
    h, w = mascara_gruesa.shape
    pts = cnt[:, 0, :]
    lejos = pts[(pts[:, 0] > 2) & (pts[:, 0] < w - 3) & (pts[:, 1] > 2) & (pts[:, 1] < h - 3)]
    if len(lejos) < 25:
        return None
    (cx, cy), (d1, d2), ang = cv2.fitEllipse(lejos.astype(np.float32))
    a, b = max(d1, d2) / 2, min(d1, d2) / 2
    if d1 < d2:
        ang += 90
    if a < 1 or b / a < _RATIO_EJES_MIN or min(2 * b, 2 * a) < _LADO_MIN_FRAC * lado_pag or a * 2 > _LADO_MAX_FRAC * max(h, w):
        return None
    puntos = _puntos_elipse((cx, cy), a, b, ang, 1.0, 360)
    dentro = (puntos[:, 0] >= 0) & (puntos[:, 0] <= w - 1) & (puntos[:, 1] >= 0) & (puntos[:, 1] <= h - 1)
    if dentro.mean() < _VISIBLE_MIN or dentro.mean() > 0.97:
        return None
    mejor = 0.0
    for k in (0.90, 0.94, 0.97, 1.0):
        p = _puntos_elipse((cx, cy), a, b, ang, k, 360)
        d = (p[:, 0] >= 0) & (p[:, 0] <= w - 1) & (p[:, 1] >= 0) & (p[:, 1] <= h - 1)
        if d.sum() >= 20:
            mejor = max(mejor, _anillo(mascara_gruesa, p[d]))
    if mejor < _ANILLO_MIN:
        return None
    # el casco debe llenar la parte visible de la elipse (no un trazo suelto que casualmente la bordea)
    el = np.zeros((h, w), np.uint8)
    cv2.ellipse(el, (int(cx), int(cy)), (int(a), int(b)), ang, 0, 360, 1, -1)
    ca = np.zeros((h, w), np.uint8)
    cv2.fillPoly(ca, [cv2.convexHull(cnt)], 1)
    union = int(((el > 0) | (ca > 0)).sum())
    if union == 0 or ((el > 0) & (ca > 0)).sum() / union < 0.80:
        return None
    x, y, bw, bh = cv2.boundingRect(cnt)
    forma = "circular" if b / a >= _CIRCULAR_DESDE else "ovalado"
    return Candidato(forma, (x, y, x + bw, y + bh), (cx, cy), (a, b), ang % 180, color, parcial=True)


def _toca_borde(cnt, shape) -> bool:
    x, y, w, h = cv2.boundingRect(cnt)
    return x <= 1 or y <= 1 or x + w >= shape[1] - 2 or y + h >= shape[0] - 2


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _agregar(out: list, c: Candidato) -> None:
    """Suma ``c`` a ``out`` salvo que repita a uno ya hallado; si ``c`` contiene casi entero a uno menor (el aro interior
    de un sello cortado o partido), lo reemplaza: el sello es el mayor."""
    for i, o in enumerate(out):
        if _iou(c.caja, o.caja) < 0.3:
            continue
        w = min(c.caja[2], o.caja[2]) - max(c.caja[0], o.caja[0])
        h = min(c.caja[3], o.caja[3]) - max(c.caja[1], o.caja[1])
        area_o = (o.caja[2] - o.caja[0]) * (o.caja[3] - o.caja[1])
        area_c = (c.caja[2] - c.caja[0]) * (c.caja[3] - c.caja[1])
        if area_c > 1.4 * area_o and w > 0 and h > 0 and w * h >= 0.8 * area_o:
            out[i] = c
        return
    out.append(c)


def _gruesa(mascara: np.ndarray, k: int = 5) -> np.ndarray:
    return cv2.dilate(mascara, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def localizar_sellos(img_bgr: np.ndarray, *, hough: bool = True, filtrar: bool = True,
                     dudosos: bool = False, tenue: bool | None = None) -> list[Candidato]:
    """Candidatos a sello en la página: de tinta de color y, con ``hough``, circulares de tinta oscura. Con ``filtrar``
    se descartan los logos (relleno sólido, sin letras); sin él se devuelven todos con sus ``rasgos``. Con ``dudosos``
    se conservan también los de forma de sello sin letras en tinta (``dudoso=True``), para validarlos leyéndolos. Con ``tenue``
    (por defecto; ``LEGERE_SELLOS_TENUE=0`` la apaga) una tercera pasada busca tinta desvaída de croma bajo: halla más sellos
    pálidos sin falsos significativos en dos bancos independientes."""
    img = np.asarray(img_bgr)
    if img.size == 0:
        return []
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    lado = min(h, w)
    esc = min(1.0, 900.0 / max(h, w))
    peq = cv2.resize(img, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA) if esc < 1 else img
    hp, wp = peq.shape[:2]
    lado_p = min(hp, wp)
    out: list[Candidato] = []

    suave = cv2.blur(peq, (3, 3))
    tinta = (_croma(suave) >= _CROMA_MIN).astype(np.uint8) * 255
    # tinta negro-azulada: croma bajo pero tono azul; se descarta si media página es «azulada» (tinte del papel)
    azul = _mascara_azul(suave)
    azul = azul if 0 < (azul > 0).mean() <= _AZUL_PAGINA_MAX else None
    tenue_m = None
    if tenue is None:
        tenue = _entorno.booleano("LEGERE_SELLOS_TENUE", True)
    if tenue:
        t = (_croma(suave) >= _CROMA_TENUE)
        tenue_m = t.astype(np.uint8) * 255 if 0 < t.mean() <= _TENUE_PAGINA_MAX else None
    for mascara, bajo, cmin in ((tinta, False, _CROMA_MIN), (azul, True, _CROMA_MIN), (tenue_m, False, _CROMA_TENUE)):
        if mascara is None or not mascara.any():
            continue
        gruesa = _gruesa(mascara, 3)
        # segunda pasada con cierre ancho: el texto de la página que cruza el marco de un sello rectangular lo parte
        # en trozos (el croma se apaga bajo la tinta negra); solo suma candidatos que la primera no halló
        for kf in (0.005, _CIERRE_ANCHO):
            kk = max(3, int(kf * lado_p) | 1)
            cerrada = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
            cnts, _ = cv2.findContours(cerrada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                c = (_validar_parcial(cnt, gruesa, True, lado_p) if _toca_borde(cnt, gruesa.shape) else None)                     or _validar_contorno(cnt, gruesa, True, lado_p)
                if c:
                    c.bajo_croma = bajo
                    c.croma_min = cmin
                    _agregar(out, c)
    if hough:
        gris = cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY)
        oscuro = (gris < 0.6 * float(np.percentile(gris, 95))).astype(np.uint8) * 255
        # tinta oscura: solo los trazos GRUESOS (marco del sello); el texto fino de la página se va
        kg = max(3, int(round(0.0045 * lado_p)))
        grueso = cv2.morphologyEx(oscuro, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg)))
        if grueso.any():
            kc = max(3, int(0.006 * lado_p) | 1)
            cer = cv2.morphologyEx(grueso, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
            gr = _gruesa(grueso, 3)
            cnts, _ = cv2.findContours(cer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                c = _validar_contorno(cnt, gr, False, lado_p)
                if c:
                    _agregar(out, c)
        gruesa = _gruesa(oscuro, 3)
        fino = cv2.GaussianBlur(gris, (0, 0), 1.5)
        circ = cv2.HoughCircles(fino, cv2.HOUGH_GRADIENT, dp=1.5, minDist=lado_p * 0.2, param1=120, param2=60,
                                minRadius=int(_LADO_MIN_FRAC * lado_p / 2 * 1.2), maxRadius=int(lado_p * 0.45))
        for cx, cy, r in (circ[0] if circ is not None else [])[:12]:
            if _anillo_elipse(gruesa, (cx, cy), r, r, 0) < 0.80:
                continue
            c = Candidato("circular", (int(cx - r), int(cy - r), int(cx + r), int(cy + r)), (float(cx), float(cy)),
                          (float(r), float(r)), 0.0, False)
            if all(_iou(c.caja, o.caja) < 0.3 for o in out):
                out.append(c)
    if esc < 1:
        f = 1.0 / esc
        for c in out:
            c.caja = tuple(int(round(v * f)) for v in c.caja)       # type: ignore[assignment]
            c.centro = (c.centro[0] * f, c.centro[1] * f)
            c.ejes = (c.ejes[0] * f, c.ejes[1] * f)
    for c in out:
        try:
            c.rasgos = _rasgos(img, c)
        except Exception:                                                        # noqa: BLE001
            c.rasgos = {}
    if filtrar:
        for c in out:
            c.dudoso = _veredicto(c) == "dudoso"
            c.macizo = bool(c.rasgos) and not c.color and c.rasgos["relleno"] > _RELLENO_MAX and _veredicto(c) == "si"
        out = [c for c in out if _veredicto(c) == "si" or (dudosos and c.dudoso)]
    return sorted(out, key=lambda c: (c.caja[1], c.caja[0]))


# ------------------------------------------------------------------ tinta aislada

def tinta_aislada(img: np.ndarray, color: bool) -> np.ndarray:
    """Gris BGR con el croma como tinta (fondo blanco): quita el texto negro bajo un sello de color."""
    if not color:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    papel = float(np.percentile(g, 92))
    oscuro = np.clip((papel - g) / max(papel - float(np.percentile(g, 1)), 40.0), 0, 1)   # 0 papel, 1 tinta
    cr = _croma(cv2.blur(img, (3, 3))).astype(np.float32)
    activo = cr[cr > 22]
    ref = float(np.percentile(activo, 90)) if activo.size > 50 else 60.0
    # compuerta: la tinta de color (con su entorno inmediato) deja pasar la luminancia; el texto negro
    # sin croma queda fuera. La luminancia conserva el detalle que el croma (submuestreado en JPEG) pierde.
    compuerta = (cr >= max(18.0, 0.30 * ref)).astype(np.uint8)
    k = max(3, int(round(0.012 * min(img.shape[:2]))) | 1)
    compuerta = cv2.dilate(compuerta, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    compuerta = cv2.GaussianBlur(compuerta.astype(np.float32), (0, 0), 1.0)
    out = (255 * (1 - oscuro * compuerta)).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def tinta_proyectada(img: np.ndarray) -> np.ndarray:
    """Aislado por PROYECCIÓN cromática (sellos de color, también desvaídos): la densidad óptica por canal se proyecta
    sobre la dirección de croma de la propia tinta del sello (la de sus píxeles más cromáticos). El texto negro absorbe
    igual en los tres canales (aunque el papel sea crema) y proyecta ~0; la tinta desvaída proyecta poco pero distinto
    de 0 y se normaliza por su propio nivel. Sin croma suficiente cae en ``tinta_aislada``."""
    f = img.astype(np.float32)
    papel = np.percentile(f.reshape(-1, 3), 92, axis=0)
    dens = np.maximum(100.0 * np.log((papel[None, None, :] + 8.0) / (f + 8.0)), 0)
    cro = dens - dens.mean(axis=2, keepdims=True)
    mag = np.linalg.norm(cro, axis=2)
    if int((mag > 8).sum()) < 40:
        return tinta_aislada(img, True)
    vec = np.median(cro[mag >= np.percentile(mag, 97)], axis=0)
    n = float(np.linalg.norm(vec))
    if n < 1e-3:
        return tinta_aislada(img, True)
    sc = np.maximum((cro * (vec / n)[None, None, :]).sum(axis=2), 0)
    sc = cv2.GaussianBlur(sc, (0, 0), _PROY_SUAVE)
    act = sc[sc > 3.0]
    ref = float(np.percentile(act, 90)) if act.size > 50 else float(sc.max() + 1e-3)
    tinta = np.clip(sc / max(_PROY_K * ref, 6.0), 0, 1)
    return cv2.cvtColor((255 * (1 - tinta)).astype(np.uint8), cv2.COLOR_GRAY2BGR)


# ------------------------------------------------------------------ geometría

def _disco(img: np.ndarray, c: Candidato, R: int) -> np.ndarray:
    """Lleva la elipse del candidato a un círculo de radio ``R`` centrado en (R, R)."""
    a, b = c.ejes
    th = math.radians(c.angulo)
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])    # rota -angulo
    esc = np.diag([R / a, R / b])
    A = esc @ rot
    t = np.array([R, R]) - A @ np.array(c.centro)
    M = np.hstack([A, t[:, None]]).astype(np.float32)
    return cv2.warpAffine(img, M, (2 * R, 2 * R), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def _disco_valida(forma_roi: tuple[int, int], c: Candidato, R: int) -> np.ndarray:
    """Máscara (1 = imagen real, 0 = fuera del recorte) del disco que produce ``_disco`` para ``c``."""
    a, b = c.ejes
    th = math.radians(c.angulo)
    A = np.diag([R / a, R / b]) @ np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    t = np.array([R, R]) - A @ np.array(c.centro)
    M = np.hstack([A, t[:, None]]).astype(np.float32)
    return cv2.warpAffine(np.ones(forma_roi, np.float32), M, (2 * R, 2 * R), flags=cv2.INTER_LINEAR, borderValue=0)


def _radio_anillo_interior(disco_gris: np.ndarray, R: int) -> float | None:
    """Radio relativo (0-1) del anillo interior del sello, por el perfil radial de tinta; None si no hay."""
    oscuro = (disco_gris < 128).astype(np.uint8)
    polar = cv2.warpPolar(oscuro.astype(np.float32), (R, 360), (R, R), R, cv2.WARP_POLAR_LINEAR)
    perfil = polar.mean(axis=0)
    lo, hi = int(_RADIO_ANILLO_INT[0] * R), int(_RADIO_ANILLO_INT[1] * R)
    if hi <= lo + 2:
        return None
    seg = perfil[lo:hi]
    i = int(np.argmax(seg))
    return (lo + i) / R if seg[i] >= 0.55 else None


def _tira(disco_bgr: np.ndarray, R: int, r0: float, escala: float) -> np.ndarray:
    """Anillo r0..R en polares: ángulo horario en x, borde exterior arriba."""
    r_medio = R * (1 + r0) / 2          # el texto del anillo vive hacia la mitad de la corona: sin deformarlo ahí
    nr, na = int(R * escala), int(2 * math.pi * r_medio * escala)
    grande = cv2.resize(disco_bgr, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC) if escala != 1 else disco_bgr
    p = cv2.warpPolar(grande, (nr, na), (R * escala, R * escala), R * escala, cv2.WARP_POLAR_LINEAR + cv2.INTER_CUBIC)
    tira = np.ascontiguousarray(p.transpose(1, 0, 2)[::-1])        # filas: radio exterior -> interior
    return tira[: int(round(nr * (1 - r0)))]


def _quitar_reglas(tira: np.ndarray) -> np.ndarray:
    g = tira[..., 0]
    oscuro = (g < 140).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, tira.shape[1] // 5), 1))
    reglas = cv2.dilate(cv2.morphologyEx(oscuro, cv2.MORPH_OPEN, k), np.ones((3, 1), np.uint8))
    out = tira.copy()
    out[reglas > 0] = 255
    return out


# ------------------------------------------------------------------ lectura

@dataclass
class _Linea:
    texto: str
    conf: float
    caja: tuple[float, float, float, float]
    zona: str


def _leer_lienzo(lienzo: np.ndarray, motores, zona: str, limite: int | None = None) -> list[_Linea]:
    det, rec = motores[0], motores[1]
    lim = limite or int(min(2400, max(lienzo.shape[:2]) + 31) // 32 * 32)
    cajas = det.detectar(lienzo, limite_lado=lim)
    cajas = [c for c in cajas if c[:, 1].max() - c[:, 1].min() >= 6]
    if not cajas:
        return []
    out = []
    for c, lr in zip(cajas, rec.reconocer(lienzo, cajas)):
        t = lr.texto.strip()
        if t and lr.confianza >= _CONF_MIN:
            out.append(_Linea(t, float(lr.confianza), tuple(float(v) for v in lr.caja), zona))
    return out


def _valor(conf: float, n: int) -> float:
    """Valor de una lectura para elegir sentido: la confianza se eleva a la 4 (un texto al revés sale
    confiado pero rara vez perfecto) y los restos de 1-2 letras no cuentan."""
    return conf ** 4 * n if n >= 3 else 0.0


def _peso(ls: list[_Linea]) -> float:
    return sum(_valor(l.conf, len(l.texto)) for l in ls)


def _piezas(tira: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Trozos de texto de la tira (x0, y0, x1, y1), separados por huecos de tinta; la tira ya viene rodada."""
    oscuro = tira[..., 0] < 150
    alto = tira.shape[0]
    cols = oscuro.sum(axis=0) >= max(2, int(0.04 * alto))
    hueco_min = max(4, int(0.35 * alto))
    piezas, x, w = [], 0, tira.shape[1]
    while x < w:
        if not cols[x]:
            x += 1
            continue
        ini, ult, x = x, x, x + 1
        while x < w and x - ult <= hueco_min:
            if cols[x]:
                ult = x
            x += 1
        piezas.append((ini, ult + 1))
    out = []
    for x0, x1 in piezas:
        filas = oscuro[:, x0:x1].sum(axis=1)
        if filas.max() < 3:
            continue
        ys = np.nonzero(filas >= 0.22 * filas.max())[0]
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        h = y1 - y0
        if h < 0.2 * alto or (x1 - x0) < 0.5 * h:
            continue
        out.append((x0, y0, x1, y1))
    return out


def _leer_anillo(disco: np.ndarray, R: int, r_int: float | None, motores) -> list[_Linea]:
    rec = motores[1]
    r0 = (r_int + 0.04) if r_int else 0.5
    escala = max(1.0, 150.0 / R)
    tira = _quitar_reglas(_tira(disco, R, min(r0, 0.9), escala))
    # se rueda para que la costura caiga en el hueco más ancho: ninguna línea queda partida
    cols = (tira[..., 0] < 150).sum(axis=0) >= max(2, int(0.04 * tira.shape[0]))
    if cols.any() and not cols.all():
        doble = np.concatenate([cols, cols])
        mejor, mejor_i, i = 0, 0, 0
        while i < len(cols):
            if not doble[i]:
                j = i
                while j < len(doble) and not doble[j]:
                    j += 1
                if j - i > mejor:
                    mejor, mejor_i = j - i, i
                i = j
            else:
                i += 1
        tira = np.roll(tira, -(mejor_i + mejor // 2) % tira.shape[1], axis=1)
    return _leer_piezas(tira, motores)


def _leer_piezas(tira: np.ndarray, motores) -> list[_Linea]:
    """Trozos de texto de una tira ya rodada: cada uno se lee en los dos sentidos y gana el de más peso."""
    rec = motores[1]
    fondo = (255, 255, 255)
    cands = []
    for (x0, y0, x1, y1) in _piezas(tira):
        mx, my = int(0.25 * (y1 - y0)), int(0.18 * (y1 - y0))
        cr = cv2.copyMakeBorder(tira[max(0, y0 - my):y1 + my, max(0, x0 - mx):x1 + mx], my, my, mx, mx,
                                cv2.BORDER_CONSTANT, value=fondo)
        cands.append(((x0, x1), cr))
    if not cands:
        return []
    cajas = [np.array([[0, 0], [c.shape[1], 0], [c.shape[1], c.shape[0]], [0, c.shape[0]]], np.float32) for _, c in cands]
    r_a = rec.reconocer(tira, cajas, recortes=[c for _, c in cands])
    r_b = rec.reconocer(tira, cajas, recortes=[np.ascontiguousarray(c[::-1, ::-1]) for _, c in cands])
    lectura = []                                   # (x_centro, texto, conf, giro)
    for (xs, _), la, lb in zip(cands, r_a, r_b):
        ga, gb = _valor(la.confianza, len(la.texto.strip())), _valor(lb.confianza, len(lb.texto.strip()))
        l, giro = (la, False) if ga >= gb else (lb, True)
        t = l.texto.strip()
        if t and l.confianza >= _CONF_MIN:
            lectura.append(((xs[0] + xs[1]) / 2, t, float(l.confianza), giro))
    # texto del arco inferior: las palabras salen de derecha a izquierda en la tira (se invierte cada racha)
    out: list[_Linea] = []
    i = 0
    while i < len(lectura):
        j = i
        while j < len(lectura) and lectura[j][3] == lectura[i][3]:
            j += 1
        racha = lectura[i:j][::-1] if lectura[i][3] else lectura[i:j]
        out += [_Linea(t, c, (x, 0.0, x, 0.0), "arco") for x, t, c, _ in racha]
        i = j
    return out


def _anillos_radiales(disco_gris: np.ndarray, R: int, valida: np.ndarray | None = None) -> list[float]:
    """Radios relativos (de fuera adentro) de las líneas de anillo del sello: picos del perfil radial de tinta. Con
    ``valida`` (1 donde el disco es imagen real y 0 fuera de la página) el perfil se mide solo sobre las direcciones
    visibles: un sello cortado por el borde sigue mostrando sus anillos."""
    oscuro = (disco_gris < 128).astype(np.float32)
    polar = cv2.warpPolar(oscuro, (R, 360), (R, R), R, cv2.WARP_POLAR_LINEAR)
    if valida is not None:
        pv = cv2.warpPolar(valida.astype(np.float32), (R, 360), (R, R), R, cv2.WARP_POLAR_LINEAR) > 0.5
        perfil = (polar * pv).sum(axis=0) / np.maximum(pv.sum(axis=0), 1)
        perfil = np.where(pv.mean(axis=0) > 0.35, perfil, 0.0)
        perfil = cv2.GaussianBlur(perfil.reshape(1, -1).astype(np.float32), (0, 0), 1.0).ravel()
    else:
        perfil = cv2.GaussianBlur(polar.mean(axis=0).reshape(1, -1), (0, 0), 1.0).ravel()
    picos = [(i / R, float(perfil[i])) for i in range(int(0.25 * R), min(R - 1, int(1.02 * R)))
             if perfil[i] >= _ANILLO_PICO and perfil[i] >= perfil[i - 1] and perfil[i] > perfil[i + 1]]
    out: list[tuple[float, float]] = []
    for r, v in sorted(picos, reverse=True):          # si dos picos están pegados se queda el más fuerte
        if out and out[-1][0] - r < 0.045:
            if v > out[-1][1]:
                out[-1] = (r, v)
            continue
        out.append((r, v))
    return [r for r, _ in out]


def _desenrollar(disco: np.ndarray, R: int, r_ext: float, r_int: float, alto: int) -> np.ndarray:
    """Banda r_int..r_ext (fracciones de R) en polares, vuelta completa: ángulo horario en x, borde exterior arriba."""
    ancho = max(8, int(round(2 * math.pi * 0.5 * (r_ext + r_int) * R * (alto / max((r_ext - r_int) * R, 1)))))
    t = np.linspace(0.0, 2 * math.pi, ancho, endpoint=False, dtype=np.float32)
    r = np.linspace(r_ext, r_int, alto, dtype=np.float32) * R
    TT, RR = np.meshgrid(t, r)
    return cv2.remap(disco, (R + RR * np.sin(TT)).astype(np.float32), (R - RR * np.cos(TT)).astype(np.float32),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def _rodar_costura(tira: np.ndarray) -> np.ndarray:
    cols = (tira[..., 0] < 150).sum(axis=0) >= max(2, int(0.04 * tira.shape[0]))
    if cols.any() and not cols.all():
        doble = np.concatenate([cols, cols])
        mejor, mejor_i, i = 0, 0, 0
        while i < len(cols):
            if not doble[i]:
                j = i
                while j < len(doble) and not doble[j]:
                    j += 1
                if j - i > mejor:
                    mejor, mejor_i = j - i, i
                i = j
            else:
                i += 1
        tira = np.roll(tira, -(mejor_i + mejor // 2) % tira.shape[1], axis=1)
    return tira


def _leer_bandas(disco: np.ndarray, R: int, radios: list[float], motores) -> list[_Linea]:
    """Una lectura por cada banda de texto entre dos anillos consecutivos (los sellos de dos anillos de texto)."""
    out: list[_Linea] = []
    escala = max(1.0, 150.0 / R)
    for ro, ri in zip(radios[:-1], radios[1:]):
        if ro - ri >= _BANDA_MIN:
            alto = max(16, int(round((ro - ri) * R * escala)))
            tira = _rodar_costura(_quitar_reglas(_desenrollar(disco, R, ro - _MARGEN_BANDA, ri + _MARGEN_BANDA, alto)))
            out += _leer_piezas(tira, motores)
    return out


def _giro_centro(disco: np.ndarray, R: int, r_int: float, paso: float = 3.0) -> float:
    """Giro (grados, antihorario visual, en [-90, 90)) que deja horizontales las líneas del centro del sello: máxima
    varianza del perfil de filas de la tinta, dentro de un disco algo menor que el anillo interior."""
    rc = int(r_int * R * 0.97)
    ce = cv2.cvtColor(disco[R - rc:R + rc, R - rc:R + rc], cv2.COLOR_BGR2GRAY)
    n = ce.shape[0]
    yy, xx = np.mgrid[:n, :n]
    tinta = ((ce < 140) & (((xx - n / 2) ** 2 + (yy - n / 2) ** 2) < (0.86 * n / 2) ** 2)).astype(np.float32)
    if tinta.sum() < 20:
        return 0.0

    def puntaje(a: float) -> float:
        r = cv2.warpAffine(tinta, cv2.getRotationMatrix2D((n / 2, n / 2), a, 1.0), (n, n), flags=cv2.INTER_LINEAR)
        return float(np.var(r.sum(axis=1)))
    mejor = max(np.arange(-90, 90, paso), key=puntaje)
    fino = max(np.arange(mejor - paso, mejor + paso + 0.1, 1.0), key=puntaje)
    return float((fino + 90) % 180 - 90)


def _leer_centro(disco: np.ndarray, R: int, r_int: float, motores) -> list[_Linea]:
    """Centro enderezado por su propio giro, con el contraste igualado (CLAHE) y a ``_CENTRO_PX`` de radio."""
    giro = _giro_centro(disco, R, r_int)
    if abs(giro) > 1.0:
        disco = cv2.warpAffine(disco, cv2.getRotationMatrix2D((R, R), giro, 1.0), (2 * R, 2 * R), flags=cv2.INTER_CUBIC,
                               borderValue=(255, 255, 255))
    rc = int(r_int * R * 0.97)
    centro = disco[R - rc:R + rc, R - rc:R + rc]
    escala = max(1.0, _CENTRO_PX / max(rc, 1))
    if escala > 1:
        centro = cv2.resize(centro, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(cv2.cvtColor(centro, cv2.COLOR_BGR2GRAY))
    return _leer_recto(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), motores, "centro")


def _leer_recto(img: np.ndarray, motores, zona: str) -> list[_Linea]:
    """Lee a 0 y 180 grados y se queda con el sentido de mayor peso."""
    img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    a = _leer_lienzo(img, motores, zona)
    b = _leer_lienzo(np.ascontiguousarray(img[::-1, ::-1]), motores, zona)
    if _peso(b) > _peso(a):
        return sorted(b, key=lambda l: (-l.caja[1], -l.caja[0]))
    return sorted(a, key=lambda l: (l.caja[1], l.caja[0]))


def fecha_de(texto: str) -> str | None:
    """Primera fecha reconocible del texto del sello, en ISO (reusa los patrones de ``anclaje``)."""
    from legereocr import anclaje as _an
    for rx in (_an._RE_FECHA_NUM, _an._RE_FECHA_ES, _an._RE_FECHA_EN):
        m = rx.search(texto)
        if m:
            c = _an._fechas_de_match(m)
            if c:
                y, mo, d = c[0]
                return f"{y:04d}-{mo:02d}-{d:02d}"
    return None


def leer_sello(img_bgr: np.ndarray, c: Candidato, motores, *, clasico: bool = False) -> dict:
    """Texto, confianza y fecha de un sello ya localizado. ``motores`` = (Detector, Reconocedor, ...).

    ``clasico=True`` usa la lectura anterior al 20-oct-2026 (un solo anillo, centro sin enderezar, aislado por croma):
    solo para comparar o como respaldo."""
    img = np.asarray(img_bgr)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = c.caja
    m = int(0.08 * max(x1 - x0, y1 - y0))
    H, W = img.shape[:2]
    ox, oy = max(0, x0 - m), max(0, y0 - m)
    roi = img[oy:min(H, y1 + m), ox:min(W, x1 + m)]
    iso = tinta_aislada(roi, c.color)
    ang = c.angulo if c.forma == "ovalado" else 0.0     # en un círculo el ángulo del ajuste es arbitrario
    ejes = c.ejes if c.forma == "ovalado" else (max(c.ejes),) * 2
    cc = Candidato(c.forma, c.caja, (c.centro[0] - ox, c.centro[1] - oy), ejes, ang, c.color)
    lineas: list[_Linea] = []
    if c.forma == "rectangular":
        a, b = c.ejes
        R = int(math.ceil(max(a, b))) + 2
        disco = _disco(iso, Candidato("circular", c.caja, cc.centro, (a, b), c.angulo, c.color), R)
        # enderezado: el rectángulo de semilados (a,b) queda como elipse; se recorta el rectángulo exacto
        th = math.radians(c.angulo)
        M = cv2.getRotationMatrix2D(cc.centro, c.angulo, 1.0)
        rot = cv2.warpAffine(iso, M, (iso.shape[1], iso.shape[0]), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        cx, cy = cc.centro
        recto = rot[max(0, int(cy - b)):int(cy + b), max(0, int(cx - a)):int(cx + a)]
        del disco, th
        if recto.size:
            lineas = _leer_recto(recto, motores, "recto")
    else:
        R = int(round(max(c.ejes[0], c.ejes[1])))
        R = max(R, 24)
        if not clasico:
            return _resultado(c, _leer_redondo(roi, cc, R, motores))
        disco = _disco(iso, cc, R)
        r_int = _radio_anillo_interior(disco[..., 0], R)
        lineas = _leer_anillo(disco, R, r_int, motores)
        rc = int((r_int or 0.5) * R * 0.97)
        centro = disco[R - rc:R + rc, R - rc:R + rc]
        escala = max(1.0, 100.0 / max(rc, 1))
        if escala > 1:
            centro = cv2.resize(centro, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
        lineas += _leer_recto(centro, motores, "centro")
    return _resultado(c, lineas)


def _resultado(c: Candidato, lineas: list[_Linea]) -> dict:
    texto = " ".join(l.texto for l in lineas)
    n = sum(len(l.texto) for l in lineas)
    conf = (sum(l.conf * len(l.texto) for l in lineas) / n) if n else 0.0
    return {"caja": [int(v) for v in c.caja], "forma": c.forma, "texto": texto,
            "confianza": round(conf, 4), "fecha": fecha_de(texto),
            "lineas": [{"texto": l.texto, "confianza": round(l.conf, 4), "zona": l.zona} for l in lineas]}


def _calidad(ls: list[_Linea]) -> tuple[float, int]:
    n = sum(len(l.texto) for l in ls)
    return ((sum(l.conf * len(l.texto) for l in ls) / n) if n else 0.0), n


def _leer_redondo(roi: np.ndarray, cc: Candidato, R: int, motores) -> list[_Linea]:
    """Sello circular u ovalado: bandas de texto entre anillos, centro enderezado; en tinta de color se prueba con dos
    aislados (croma y proyección cromática) y, por separado para el arco y el centro, gana la lectura de mayor peso
    (confianza^4 x letras). La segunda tinta solo se prueba si la primera no dio una lectura confiable."""
    isos = [tinta_aislada(roi, cc.color)]
    if cc.color:
        isos.append(None)                       # tinta proyectada: se calcula solo si hace falta
    mejor: dict[str, list[_Linea]] = {"arco": [], "centro": []}
    for k, iso in enumerate(isos):
        if iso is None:
            iso = tinta_proyectada(roi)
        disco = _disco(iso, cc, R)
        valida = _disco_valida(roi.shape[:2], cc, R)
        radios = _anillos_radiales(disco[..., 0], R, valida)
        if len(radios) >= 2:
            arco, r_int = _leer_bandas(disco, R, radios, motores), radios[-1]
        else:
            r_int = _radio_anillo_interior(disco[..., 0], R)
            arco = _leer_anillo(disco, R, r_int, motores)
        centro = _leer_centro(disco, R, r_int or 0.5, motores)
        for zona, ls in (("arco", arco), ("centro", centro)):
            if _peso(ls) > _peso(mejor[zona]):
                mejor[zona] = ls
        if all(_calidad(mejor[z])[0] >= _SUFICIENTE[0] and _calidad(mejor[z])[1] >= _SUFICIENTE[1] for z in mejor):
            break
    return mejor["arco"] + mejor["centro"]


def texto_alternativo(sellos: list[dict], caja) -> str:
    """Texto del sello leído que más se solapa con ``caja`` (texto alternativo de la figura); vacío si ninguno."""
    mejor, texto = 0.3, ""
    for s in sellos:
        i = _iou(tuple(caja), tuple(s["caja"]))
        if i > mejor and s.get("texto"):
            mejor, texto = i, f"Sello: {s['texto']}"
    return texto


def lectura_valida(r: dict, c: Candidato) -> bool:
    """Confirma con la lectura lo que la geometría no basta para aceptar. Un sello de tinta de color con letras claras se
    acepta sin más (pedirle texto legible costaba 12 puntos de recall en sellos desvaídos); uno de tinta oscura (el
    aro negro lo dan también fotos, códigos de barras y tablas) debe traer texto; uno dudoso (forma de sello sin letras
    en la tinta) debe traer bastante, y en los redondos, texto de arco."""
    if c.macizo or (c.color and not c.dudoso):
        return True
    buenas = [l for l in r["lineas"] if l["confianza"] >= _CONF_VALIDA]
    n = sum(len(l["texto"].replace(" ", "")) for l in buenas)
    if not c.dudoso:
        return n >= _CHARS_VALIDA
    arco = max((len(l["texto"].replace(" ", "")) for l in buenas if l["zona"] == "arco"), default=0)
    return n >= _CHARS_VALIDA_DUDOSO and (c.forma == "rectangular" or arco >= _CHARS_ARCO)


def sellos_de_pagina(imagen: np.ndarray, motores, *, validar: bool = True) -> list[dict]:
    """Sellos leídos de la página: localiza, lee y descarta lo que no tiene texto de sello (logos, marcas de agua).
    Con ``validar=False`` devuelve todos los candidatos con ``dudoso`` y ``rasgos`` (para medir reglas de validación)."""
    res = []
    for c in localizar_sellos(imagen, dudosos=True):
        r = leer_sello(imagen, c, motores)
        if not validar:
            res.append({**r, "dudoso": c.dudoso, "rasgos": c.rasgos})
        elif lectura_valida(r, c):
            res.append(r)
    return res


def anotar_pagina(pagina, imagen: np.ndarray, motores) -> None:
    """Rellena ``pagina.diagnostico["sellos"]``; un fallo no tumba la página."""
    try:
        res = sellos_de_pagina(imagen, motores)
    except Exception as exc:  # noqa: BLE001
        _log.debug("página %s: sellos omitidos: %s", getattr(pagina, "indice", "?"), exc)
        return
    if res:
        pagina.diagnostico["sellos"] = res
