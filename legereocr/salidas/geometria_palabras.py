"""Cajas de palabra y de renglón ajustadas a la TINTA (geometría común de las salidas con cajas: hOCR, ALTO...).

Las cajas de palabra del pipeline salen de las posiciones del CTC: los cuadros de 4 px del reconocedor reescalados al ancho
de la línea, sin alto propio (heredan el de la caja del detector, holgada). Aquí cada palabra se ajusta a su tinta dentro
de su renglón:

1. recorte del renglón (con margen), binarizado por Otsu con polaridad por minoría (texto claro sobre fondo oscuro también);
2. se quitan las rayas largas (reglas de tabla, subrayados): apertura morfológica con kernel vertical/horizontal mayor
   que cualquier letra;
3. proyección de columnas → segmentos de tinta (huecos menores que un fragmento de letra se funden); cada segmento se
   asigna a la palabra con que más se solapa (o la más cercana, si queda fuera de todas) y, si abarca varias palabras
   (palabras pegadas), se parte en el corte entre sus cajas del CTC;
4. extremos x = tinta asignada; extremos y = las filas con tinta de esa palabra (ascendentes y descendentes incluidos).

Si la tinta es ambigua (poco contraste, fondo sucio, sello, la caja nueva se sale mucho de la de antes) la palabra CONSERVA
su caja. La imagen se toma del archivo de origen reproduciendo la transformación del pipeline (rotación, escala, deskew);
si no se puede reproducir (foto aplanada, medidas distintas) no se ajusta nada.
"""

from __future__ import annotations
from .. import _entorno


import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["mapa_a_original", "dpi_de_salida", "espacio_de_salida", "renglones_ajustados", "renglones_de_bloque", "unir_renglones", "Renglon", "ajuste_activo", "ajustar_linea", "Parametros", "ImagenesDePagina", "imagen_gris_de_pagina"]


@dataclass
class Parametros:
    margen_y: float = 0.20          # margen vertical del recorte, en alturas de línea
    margen_x: float = 0.6           # margen horizontal del recorte, en alturas de línea
    hueco_letra: float = 0.12       # huecos de columna menores que esto (x alto) no separan palabras
    cercania: float = 0.6           # un segmento sin solape se pega a la palabra a menos de esto (x alto)
    kernel_raya: float = 1.4        # largo (x alto) de la apertura que quita rayas
    contraste_min: int = 100
    ambiguo: float = 0.40           # fracción minoritaria máxima del recorte para fiarse de la polaridad
    fusion_y: float = 0.06          # huecos de fila (x alto) que no parten el renglón (puntos de i, acentos)
    reduccion_max: float = 0.20     # la caja nueva debe conservar al menos esta fracción de área de la anterior
    crecimiento_max: float = 1.3    # ...y no pasar de este múltiplo
    margen_banda: float = 0.2       # holgura horizontal (x alto) con que se mide la banda de filas del renglón
    relleno_x: float = 0.0          # holgura que se deja a cada lado de la tinta (x alto de línea)
    relleno_y: float = 0.0
    seg_externo: float = 0.12       # ancho mínimo (x alto) de un segmento sin solape para pegarlo a una palabra
    union_hueco: float = 1.5        # trozos de un bloque en la misma línea base se unen si el hueco es menor (x alto); 0 = no unir
    union_base: float = 0.35        # diferencia máxima de centros verticales (x alto menor) para ser «la misma línea base»


PARAMETROS = Parametros()


def _corridas(mascara: np.ndarray) -> list[tuple[int, int]]:
    """Tramos [a, b) de True consecutivos de un vector booleano."""
    if not mascara.any():
        return []
    d = np.diff(np.concatenate(([0], mascara.view(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _fundir(tramos: list[tuple[int, int]], hueco: float) -> list[tuple[int, int]]:
    salida: list[list[int]] = []
    for a, b in tramos:
        if salida and a - salida[-1][1] < hueco:
            salida[-1][1] = b
        else:
            salida.append([a, b])
    return [(a, b) for a, b in salida]


def _umbral_otsu(hist: np.ndarray) -> float:
    """Umbral de Otsu desde un histograma de 256 casillas (numpy puro, sin recorrer los píxeles otra vez)."""
    total = hist.sum()
    niveles = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)
    m0 = np.cumsum(hist * niveles)
    w1 = total - w0
    valido = (w0 > 0) & (w1 > 0)
    if not valido.any():
        return 127.0
    mu0 = m0[valido] / w0[valido]
    mu1 = (m0[-1] - m0[valido]) / w1[valido]
    varianza = w0[valido] * w1[valido] * (mu0 - mu1) ** 2
    return float(niveles[valido][int(np.argmax(varianza))])


def _tinta(recorte: np.ndarray, alto_linea: float, p: Parametros) -> np.ndarray | None:
    """Máscara booleana de tinta del recorte (gris uint8), sin rayas largas; None si es ambiguo."""
    import cv2

    hist = cv2.calcHist([recorte], [0], None, [256], [0, 256]).ravel()
    acum = np.cumsum(hist) / max(float(hist.sum()), 1.0)
    bajo, alto = int(np.searchsorted(acum, 0.05)), int(np.searchsorted(acum, 0.95))
    if alto - bajo < p.contraste_min:
        return None
    umbral = _umbral_otsu(hist)
    oscuro = recorte <= umbral
    fraccion = float(oscuro.mean())
    if min(fraccion, 1.0 - fraccion) > p.ambiguo:
        return None
    tinta = oscuro if fraccion <= 0.5 else ~oscuro
    u8 = tinta.astype(np.uint8)
    k = max(3, int(round(p.kernel_raya * alto_linea)))
    rayas = np.zeros_like(u8)
    if u8.shape[0] > k:
        rayas |= cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
    if u8.shape[1] > k:
        rayas |= cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((1, k), np.uint8))
    if rayas.any():
        u8 = u8 & ~cv2.dilate(rayas, np.ones((3, 3), np.uint8))
    return u8.astype(bool)


def ajustar_linea(gris: np.ndarray, cajas: list[tuple[float, float, float, float]],
                  caja_linea: tuple[float, float, float, float],
                  p: Parametros | None = None) -> list[tuple[float, float, float, float]]:
    """Cajas de ``cajas`` (palabras de UN renglón, en orden) ajustadas a su tinta; devuelve una caja por palabra.

    Las que no se pueden ajustar (tinta ambigua, sin segmentos, cambio exagerado) salen como entraron.
    """
    p = p or PARAMETROS
    originales = [tuple(c) for c in cajas]
    alto_img, ancho_img = gris.shape[:2]
    lx0, ly0, lx1, ly1 = caja_linea
    h = max(ly1 - ly0, 1.0)
    if h < 6 or not originales:
        return originales
    cx0 = max(0, int(math.floor(lx0 - p.margen_x * h)))
    cx1 = min(ancho_img, int(math.ceil(lx1 + p.margen_x * h)))
    cy0 = max(0, int(math.floor(ly0 - p.margen_y * h)))
    cy1 = min(alto_img, int(math.ceil(ly1 + p.margen_y * h)))
    if cx1 - cx0 < 4 or cy1 - cy0 < 4:
        return originales
    tinta = _tinta(np.ascontiguousarray(gris[cy0:cy1, cx0:cx1]), h, p)
    if tinta is None:
        return originales
    # banda del renglón: el tramo de filas con tinta que contiene el centro de la línea (la tinta de los renglones vecinos
    # que entra por el margen vertical no cuenta)
    pa = max(0, int(lx0 - p.margen_banda * h) - cx0)
    pb = min(tinta.shape[1], int(math.ceil(lx1 + p.margen_banda * h)) - cx0)
    tramos_fila = _fundir(_corridas(tinta[:, pa:pb].any(axis=1)), max(1.0, p.fusion_y * h))
    if not tramos_fila:
        return originales
    centro_y = (ly0 + ly1) / 2.0 - cy0
    banda = None
    for a, b in tramos_fila:
        if a <= centro_y < b:
            banda = (a, b)
            break
    if banda is None:
        banda = min(tramos_fila, key=lambda t: min(abs(t[0] - centro_y), abs(t[1] - centro_y)))
    tinta = tinta.copy()
    tinta[:banda[0]] = False
    tinta[banda[1]:] = False
    columnas = tinta.any(axis=0)
    segmentos = _fundir(_corridas(columnas), max(2.0, p.hueco_letra * h))
    if not segmentos:
        return originales

    gruesas = [(c[0] - cx0, c[2] - cx0) for c in originales]      # [a, b] del CTC en coordenadas del recorte
    n = len(gruesas)
    lim = p.cercania * h
    asignado: list[list[tuple[float, float]]] = [[] for _ in range(n)]
    for s0, s1 in segmentos:
        solapes = [max(0.0, min(s1, b) - max(s0, a)) for a, b in gruesas]
        con = [i for i, v in enumerate(solapes) if v > 0.2 * (s1 - s0) or (v > 0 and v > 0.5 * (gruesas[i][1] - gruesas[i][0]))]
        if not con:
            # fuera de todas: a la más cercana si está a menos de ``cercania``
            dist = [max(a - s1, s0 - b, 0.0) for a, b in gruesas]
            i = int(np.argmin(dist))
            if dist[i] <= lim and s1 - s0 >= p.seg_externo * h:
                asignado[i].append((s0, s1))
            continue
        if len(con) == 1:
            asignado[con[0]].append((s0, s1))
            continue
        # segmento que abarca varias palabras: corte en el punto medio del hueco entre sus cajas del CTC
        con.sort()
        ini = s0
        for i, j in zip(con, con[1:]):
            corte = (gruesas[i][1] + gruesas[j][0]) / 2.0
            corte = min(max(corte, ini), s1)
            asignado[i].append((ini, corte))
            ini = corte
        asignado[con[-1]].append((ini, s1))

    salida = []
    for i in range(n):
        orig = originales[i]
        if not asignado[i]:
            salida.append(orig)
            continue
        x0 = min(a for a, _ in asignado[i])
        x1 = max(b for _, b in asignado[i])
        if x1 - x0 < 1:
            salida.append(orig)
            continue
        # y: filas con tinta dentro de las columnas de la palabra; el tramo que contiene el centro de la caja original
        sub = tinta[:, int(x0):int(math.ceil(x1))]
        filas = sub.any(axis=1)
        tramos = _fundir(_corridas(filas), max(1.0, p.fusion_y * h))
        if not tramos:
            salida.append(orig)
            continue
        centro = (orig[1] + orig[3]) / 2.0 - cy0
        elegido = None
        for a, b in tramos:
            if a <= centro < b:
                elegido = (a, b)
                break
        if elegido is None:       # el centro cae en un hueco: el tramo más grande
            elegido = max(tramos, key=lambda t: t[1] - t[0])
        rx, ry = p.relleno_x * h, p.relleno_y * h
        nueva = (max(0.0, x0 + cx0 - rx), max(0.0, elegido[0] + cy0 - ry), x1 + cx0 + rx, elegido[1] + cy0 + ry)
        area_o = max((orig[2] - orig[0]) * (orig[3] - orig[1]), 1.0)
        area_n = (nueva[2] - nueva[0]) * (nueva[3] - nueva[1])
        if area_n < p.reduccion_max * area_o or area_n > p.crecimiento_max * area_o:
            salida.append(orig)
            continue
        salida.append(nueva)
    return salida


def ajuste_activo() -> bool:
    """``LEGERE_AJUSTE_TINTA=0`` apaga el ajuste a la tinta (las cajas salen como las dio el CTC)."""
    return _entorno.booleano("LEGERE_AJUSTE_TINTA", True)


ESPACIO_POR_DEFECTO = "original"


def espacio_de_salida(espacio: str | None = None) -> str:
    """``"original"`` (por defecto) u ``"corregida"`` (el contrato histórico).

    ``"original"``: cajas en píxeles del ARCHIVO ORIGINAL; deshace el giro, el enderezado y la escala del preprocesado (misma
    inversión analítica que el PDF buscable), de modo que el ``image`` de hOCR y el ``Page WIDTH/HEIGHT`` de ALTO describen el
    lienzo donde caen las cajas. ``"corregida"``: píxeles de la imagen corregida (``tipos.py``), byte a byte como antes.
    ``LEGERE_ESPACIO_SALIDAS`` lo fija si el llamador no lo pide."""
    valor = espacio or os.environ.get("LEGERE_ESPACIO_SALIDAS") or ESPACIO_POR_DEFECTO
    if valor not in ("corregida", "original"):
        raise ValueError(f"espacio de salida inválido: {valor!r} (corregida|original)")
    return valor


_LIENZO_MAX = float(1 << 31)    # lado del lienzo original más allá del cual el mapeo se da por degenerado


class MapaAOriginal:
    """Lleva cajas de la imagen CORREGIDA al lienzo del ORIGINAL: deshace el deskew, la escala del preprocesado (``escala``,
    ampliación de letra chica) y el giro de 90/180/270. Misma inversión analítica que el PDF buscable.

    Lienzo de salida (``ancho``/``alto``): en una IMAGEN, los píxeles del archivo (se deshace también la reducción de carga,
    ``escala_carga`` del diagnóstico); en un PDF, la página rasterizada al DPI de ingesta (``dpi_efectivo`` del
    diagnóstico), que es la imagen sobre la que el pipeline midió. ``esc_salida`` = píxeles del lienzo por píxel corregido
    de la página sin enderezar."""

    def __init__(self, pagina, ruta: str | None = None) -> None:
        import cv2

        t = pagina.transformacion
        rot = int(t.rotacion) % 360
        if not t.invertible or rot not in (0, 90, 180, 270):
            raise ValueError("sin mapeo inverso")
        escala = float(t.escala) if t.escala and t.escala > 0 else 1.0
        factor = 1.0 / escala
        diag = pagina.diagnostico or {}
        if ruta is not None and Path(str(ruta)).suffix.lower() != ".pdf":
            ec = float(diag.get("escala_carga") or 1.0)
            if 0 < ec < 1.0:
                factor /= ec
        self._factor = factor
        w1, h1 = float(pagina.ancho), float(pagina.alto)
        self._inv = None
        if abs(t.deskew_grados) < 1e-9:
            w0, h0 = w1, h1
        else:
            rad = math.radians(t.deskew_grados)
            c, sn = abs(math.cos(rad)), abs(math.sin(rad))
            det = c * c - sn * sn
            if det < 0.1:
                raise ValueError("deskew fuera de rango")
            w0, h0 = max((c * w1 - sn * h1) / det, 1.0), max((c * h1 - sn * w1) / det, 1.0)
            m = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), float(t.deskew_grados), 1.0)
            m[0, 2] += w1 / 2.0 - w0 / 2.0
            m[1, 2] += h1 / 2.0 - h0 / 2.0
            self._inv = cv2.invertAffineTransform(m)
        self._rot = rot
        self._w0, self._h0 = w0, h0
        wl, hl = (h0, w0) if rot in (90, 270) else (w0, h0)
        if not (math.isfinite(factor) and factor > 0 and wl * factor < _LIENZO_MAX and hl * factor < _LIENZO_MAX):
            raise ValueError("escala fuera de rango")     # escala o escala_carga degeneradas (subnormal, NaN): sin mapeo
        self.ancho, self.alto = max(1, int(round(wl * factor))), max(1, int(round(hl * factor)))
        self.identico = self._inv is None and rot == 0 and abs(factor - 1.0) < 1e-9

    def _punto(self, x: float, y: float) -> tuple[float, float]:
        if self._inv is not None:
            x, y = (self._inv[0, 0] * x + self._inv[0, 1] * y + self._inv[0, 2],
                    self._inv[1, 0] * x + self._inv[1, 1] * y + self._inv[1, 2])
        # (x, y) en el lienzo pre-deskew (w0 x h0, ya rotado y escalado); luego a la escala del original
        if self._rot == 90:
            x, y = y, self._w0 - x
        elif self._rot == 180:
            x, y = self._w0 - x, self._h0 - y
        elif self._rot == 270:
            x, y = self._h0 - y, x
        return x * self._factor, y * self._factor

    def caja(self, c) -> tuple[float, float, float, float]:
        puntos = [self._punto(c[0], c[1]), self._punto(c[2], c[1]), self._punto(c[2], c[3]), self._punto(c[0], c[3])]
        xs, ys = [p[0] for p in puntos], [p[1] for p in puntos]
        return min(xs), min(ys), max(xs), max(ys)


def mapa_a_original(pagina, ruta: str | None = None) -> MapaAOriginal | None:
    """El mapa de la página, o None si no hace falta (identidad) o no se puede (foto aplanada).

    ``ruta``: archivo de origen (si no es PDF, se deshace también la reducción de carga)."""
    try:
        mapa = MapaAOriginal(pagina, ruta)
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    return None if mapa.identico else mapa


def dpi_de_salida(pagina, ruta: str | None = None) -> int:
    """DPI del lienzo del espacio ``original`` (0 si se desconoce): ``dpi_efectivo`` de la ingesta; en una imagen se le
    deshace la reducción de carga (``escala_carga``) y en un PDF es el DPI de render."""
    diag = pagina.diagnostico or {}
    try:
        dpi = float(diag.get("dpi_efectivo") or 0)
        if not (0 < dpi < _LIENZO_MAX):
            return 0
        if ruta is not None and Path(str(ruta)).suffix.lower() != ".pdf":
            ec = float(diag.get("escala_carga") or 1.0)
            if 0 < ec < 1.0:
                dpi /= ec
        return int(round(dpi)) if math.isfinite(dpi) and dpi < _LIENZO_MAX else 0
    except (TypeError, ValueError, OverflowError):     # diagnóstico ajeno (un documento armado a mano)
        return 0


@dataclass
class Renglon:
    """Un renglón VISUAL listo para escribir: palabras emitidas, su caja entera y la unión (el renglón)."""
    palabras: list
    cajas: list
    caja: tuple
    guion_final: bool = False           # su última palabra es la primera mitad de una palabra partida con guion
    segunda_mitad: bool = False         # su primera palabra es la segunda mitad de una palabra partida
    entera: str | None = None           # la palabra partida completa, sin guion (SUBS_CONTENT de ALTO)
    caja_guion: tuple | None = None     # caja del guion de fin de renglón (solo si ``guion_final``)


def _caja_recortada(caja, ancho: int, alto: int) -> tuple[float, float, float, float]:
    """Caja FLOTANTE recortada a la página (sin redondear: el redondeo se hace una sola vez, tras el mapeo al original)."""
    # un valor no finito (caja corrupta) colapsa a 0, como en ``_comun.caja_entera``: NaN pasaría los min/max y tumbaría el ajuste
    v = [float(c) if math.isfinite(float(c)) else 0.0 for c in caja[:4]]
    x0, y0 = min(max(v[0], 0.0), ancho), min(max(v[1], 0.0), alto)
    return x0, y0, min(max(v[2], x0), ancho), min(max(v[3], y0), alto)


def renglones_ajustados(linea, pagina, gris: np.ndarray | None, mapa: MapaAOriginal | None = None,
                        flotante: bool = False) -> list[Renglon]:
    """Los renglones visuales de una línea del pipeline, con sus cajas ajustadas a la tinta.

    Una línea fusionada por guion de fin de renglón (``post.fusionar``: texto des-guionado, palabras en dos filas) sale como
    sus renglones reales, no como una sola caja que abarca dos filas; la palabra partida se marca (``guion_final`` /
    ``segunda_mitad`` / ``entera``) para que ALTO emita ``HYP`` y ``SUBS_*``. ``palabras`` son las que emite
    ``_comun.palabras_emitibles`` (su texto no cambia). Sin imagen o sin tinta clara, las cajas son las del pipeline.
    """
    from legereocr.salidas._comun import caja_entera, palabras_emitibles, renglones

    # ``flotante``: cajas sin redondear hasta el mapeo al original (un solo redondeo, no dos en espacios distintos)
    caja_entera_ = (lambda c, a, h: _caja_recortada(c, a, h)) if (flotante or mapa is not None) else caja_entera
    filas = renglones(linea)
    salida: list[Renglon] = []
    activo = ajuste_activo() and gris is not None
    for fila in filas:
        palabras = palabras_emitibles(fila)
        originales = [caja_entera_(w.caja, pagina.ancho, pagina.alto) for w in palabras]
        caja_orig = caja_entera_(fila.caja, pagina.ancho, pagina.alto)
        cajas, caja = originales, caja_orig
        if activo:
            nuevas = ajustar_linea(gris, originales, caja_orig, PARAMETROS)
            if any(tuple(a) != tuple(b) for a, b in zip(nuevas, originales)):
                cajas = [caja_entera_(c, pagina.ancho, pagina.alto) for c in nuevas]
                caja = (min(c[0] for c in cajas), min(c[1] for c in cajas),
                        max(c[2] for c in cajas), max(c[3] for c in cajas))
        salida.append(Renglon(palabras, cajas, caja))
    if len(salida) > 1:
        _marcar_guiones(salida, gris if activo else None)
    _aplicar_mapa(salida, mapa)
    return salida


def _aplicar_mapa(salida: list[Renglon], mapa) -> None:
    if mapa is None:
        return
    def caja_entera(c, ancho: int, alto: int) -> tuple[int, int, int, int]:
        # redondeo al entero más cercano, UNA vez, ya en el lienzo del original (el floor/ceil de la imagen corregida más el
        # del original ensanchaba cada caja ~1 px por lado: medido -0.05 de IoU de palabra en páginas ampliadas)
        x0, y0, x1, y1 = (int(round(v)) if math.isfinite(v) else 0 for v in c)
        x0, y0 = min(max(x0, 0), ancho), min(max(y0, 0), alto)
        return x0, y0, min(max(x1, x0), ancho), min(max(y1, y0), alto)

    for r in salida:
        r.cajas = [caja_entera(mapa.caja(c), mapa.ancho, mapa.alto) for c in r.cajas]
        r.caja = (min(c[0] for c in r.cajas), min(c[1] for c in r.cajas),
                  max(c[2] for c in r.cajas), max(c[3] for c in r.cajas))
        if r.caja_guion is not None:
            r.caja_guion = caja_entera(mapa.caja(r.caja_guion), mapa.ancho, mapa.alto)


def renglones_de_bloque(lineas, pagina, gris, mapa=None) -> list[Renglon]:
    """Los renglones visuales de un bloque: los de cada línea (``renglones_ajustados``) y, sin mapear aún, los trozos que el
    detector partió en una misma línea base se unen en uno (``unir_renglones``)."""
    todos: list[Renglon] = []
    for linea in lineas:
        todos.extend(renglones_ajustados(linea, pagina, gris, None, flotante=mapa is not None))
    if ajuste_activo():
        todos = unir_renglones(todos, gris)
    _aplicar_mapa(todos, mapa)
    return todos


def _raya_vertical_entre(gris, x0: int, x1: int, y0: int, y1: int) -> bool:
    """Hay una raya vertical (columna casi toda oscura) en el hueco [x0, x1) a lo alto de [y0, y1)."""
    if gris is None or x1 - x0 < 1 or y1 - y0 < 4:
        return False
    h, w = gris.shape
    tr = gris[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if tr.size == 0:
        return False
    umbral = (int(tr.min()) + int(tr.max())) / 2.0
    if tr.max() - tr.min() < 60:
        return False
    return bool(((tr < umbral).mean(axis=0) >= 0.8).any())


def unir_renglones(renglones: list[Renglon], gris, p: Parametros | None = None) -> list[Renglon]:
    """Junta en un renglón los trozos de la misma línea base separados por un hueco chico (texto justificado que el detector
    partió). No une a la derecha de una primera mitad de palabra con guion ni a la izquierda de una segunda mitad, ni cruza
    una raya vertical (columna de tabla)."""
    p = p or PARAMETROS
    if p.union_hueco <= 0 or len(renglones) < 2:
        return renglones
    salida: list[Renglon] = []
    for r in renglones:
        destino = None
        for k in salida[-3:][::-1]:
            if k.guion_final or r.segunda_mitad or not k.palabras or not r.palabras:
                continue
            ka, kb = k.caja, r.caja
            ha, hb = ka[3] - ka[1], kb[3] - kb[1]
            hm = min(ha, hb)
            if hm <= 0 or max(ha, hb) > 1.8 * hm:
                continue
            if abs((ka[1] + ka[3]) / 2.0 - (kb[1] + kb[3]) / 2.0) > p.union_base * hm:
                continue
            hueco = kb[0] - ka[2]
            if hueco < -0.5 * hm or hueco > p.union_hueco * hm:
                continue
            if _raya_vertical_entre(gris, int(ka[2]), int(kb[0]), int(min(ka[1], kb[1])), int(max(ka[3], kb[3]))):
                continue
            destino = k
            break
        if destino is None:
            salida.append(r)
            continue
        destino.palabras = destino.palabras + r.palabras
        destino.cajas = destino.cajas + r.cajas
        destino.caja = (min(destino.caja[0], r.caja[0]), min(destino.caja[1], r.caja[1]),
                        max(destino.caja[2], r.caja[2]), max(destino.caja[3], r.caja[3]))
        destino.guion_final = r.guion_final
        destino.entera = r.entera if r.guion_final else destino.entera
        destino.caja_guion = r.caja_guion
    return salida


def _marcar_guiones(filas: list[Renglon], gris) -> None:
    from legereocr.post.fusion import _GUIONES

    for a, b in zip(filas, filas[1:]):
        if not a.palabras or not b.palabras:
            continue
        ultima, primera = a.palabras[-1].texto, b.palabras[0].texto
        if len(ultima) >= 2 and ultima.endswith(_GUIONES) and ultima[-2].isalpha() and primera:
            a.guion_final = True
            b.segunda_mitad = True
            a.entera = b.entera = ultima[:-1] + primera
            a.caja_guion, a.cajas[-1] = _separar_guion(gris, a.cajas[-1], len(ultima))


def _separar_guion(gris, caja: tuple, n_caracteres: int):
    """``(caja_del_guion, caja_de_la_palabra_sin_guion)``: el guion es el último trazo corto y ancho de la palabra; sin tinta
    clara se estima por el ancho medio de carácter."""
    x0, y0 = int(math.floor(caja[0])), int(math.floor(caja[1]))
    x1, y1 = int(math.ceil(caja[2])), int(math.ceil(caja[3]))
    caja = (x0, y0, x1, y1)
    ancho, alto = x1 - x0, y1 - y0
    estimado = max(2, int(round(0.45 * ancho / max(n_caracteres, 1))))
    if ancho < 4 or alto < 4:
        return caja, caja
    xg = x1 - estimado
    yg0, yg1 = y0 + int(0.4 * alto), y0 + int(0.65 * alto)
    if gris is not None:
        import cv2

        recorte = np.ascontiguousarray(gris[y0:y1, x0:x1])
        if recorte.size and np.ptp(recorte) >= PARAMETROS.contraste_min:
            umbral, _ = cv2.threshold(recorte, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            tinta = (recorte <= umbral).astype(np.uint8)
            n, _etq, est, _c = cv2.connectedComponentsWithStats(tinta, connectivity=8)
            if n > 1:
                k = max(range(1, n), key=lambda i: est[i, cv2.CC_STAT_LEFT] + est[i, cv2.CC_STAT_WIDTH])
                cx, cy, cw, ch = (int(est[k, cv2.CC_STAT_LEFT]), int(est[k, cv2.CC_STAT_TOP]),
                                  int(est[k, cv2.CC_STAT_WIDTH]), int(est[k, cv2.CC_STAT_HEIGHT]))
                if cw >= 1.2 * ch and ch <= 0.3 * alto and 0.25 * alto <= cy + ch / 2 <= 0.8 * alto:
                    xg, yg0, yg1 = x0 + cx, y0 + cy, y0 + cy + ch
                    x1g = x0 + cx + cw
                    return (xg, yg0, x1g, yg1), (x0, y0, max(x0 + 1, xg - 1), y1)
    return (xg, yg0, x1, yg1), (x0, y0, max(x0 + 1, xg), y1)


# ----------------------------------------------------------------------------- imagen de la página

class ImagenesDePagina:
    """Imagen en gris de cada página, en el espacio de la imagen CORREGIDA (el de las cajas), perezosa.

    ``fuente`` puede ser ``{indice: ndarray}`` (imágenes ya corregidas del pipeline, p. ej. ``AlmacenImagenes``) o ``None``:
    entonces se carga del archivo de origen (``doc.ruta``) reproduciendo la transformación de cada página. Si no se puede
    (archivo ausente, foto aplanada, medidas que no cuadran) la página no se ajusta.
    """

    def __init__(self, doc, fuente=None) -> None:
        self._doc = doc
        self._fuente = fuente
        self._origen = None
        self._cache: dict[int, np.ndarray | None] = {}

    def gris(self, pagina) -> np.ndarray | None:
        if pagina.indice not in self._cache:
            try:
                self._cache[pagina.indice] = self._cargar(pagina)
            except Exception:   # noqa: BLE001 - sin imagen no hay ajuste, nunca un fallo de la salida
                self._cache[pagina.indice] = None
        return self._cache[pagina.indice]

    def _cargar(self, pagina) -> np.ndarray | None:
        import cv2

        if self._fuente is not None:
            img = self._fuente.get(pagina.indice) if hasattr(self._fuente, "get") else self._fuente[pagina.indice]
            if img is None:
                return None
            return _a_gris(img)
        t = pagina.transformacion
        if not t.invertible:
            return None
        img = _imagen_de_origen(self._doc.ruta, pagina)
        if img is None:
            return None
        gris = _a_gris(img)
        if t.rotacion:
            gris = np.ascontiguousarray(np.rot90(gris, k=(-int(t.rotacion) // 90) % 4))
        # escala total (reescalado del pipeline y tope de píxeles de la carga) deducida del ancho final: tras la
        # rotación de 90 el lienzo rota ``deskew`` grados sin recorte, así que ancho = S * (w cos + h sin)
        h0, w0 = gris.shape[:2]
        rad = math.radians(abs(t.deskew_grados))
        c, sn = math.cos(rad), math.sin(rad)
        esc = pagina.ancho / (w0 * c + h0 * sn)
        if abs(esc * (h0 * c + w0 * sn) - pagina.alto) > 3:
            return None
        if abs(esc - 1.0) > 1e-4:
            gris = cv2.resize(gris, (max(1, int(round(w0 * esc))), max(1, int(round(h0 * esc)))),
                              interpolation=cv2.INTER_AREA if esc < 1 else cv2.INTER_CUBIC)
        if t.deskew_grados:
            from legereocr.pre import geometria
            gris = geometria.rotar_sin_recorte(gris, t.deskew_grados)
        if abs(gris.shape[1] - pagina.ancho) > 3 or abs(gris.shape[0] - pagina.alto) > 3:
            return None
        return gris


def imagen_gris_de_pagina(doc, pagina, fuente=None) -> np.ndarray | None:
    return ImagenesDePagina(doc, fuente).gris(pagina)


def _a_gris(img: np.ndarray) -> np.ndarray:
    import cv2
    if img.ndim == 2:
        return np.ascontiguousarray(img)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _imagen_de_origen(ruta: str, pagina) -> np.ndarray | None:
    """La imagen de la página tal como la entrega la ingesta del pipeline (mismos límites de entrada hostil, misma escala de
    carga, también PDF), antes de rotar y enderezar. Una página de texto nativo no se ajusta: sus cajas ya son medidas."""
    if getattr(pagina, "origen_texto", "ocr") != "ocr" or not Path(ruta).is_file():
        return None
    from legereocr.ingesta import iterar_paginas

    for cruda in iterar_paginas(ruta, paginas=slice(pagina.indice, pagina.indice + 1)):
        return cruda.imagen
    return None
