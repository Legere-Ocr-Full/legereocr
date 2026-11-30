"""Tronco común de las salidas vectoriales: ``svg`` y ``pdf_vectorial``.

Una página (imagen corregida + OCR) -> ``PaginaVectorial``: el calco agrupado por color más el texto a escribir. Los
escritores (``svg.py``, ``pdf_vectorial.py``) solo serializan.

Modos:
  ``calco``           todo trazado (letras, líneas, sellos, firmas); sin texto OCR.
  ``calco_buscable``  el mismo calco más una capa de texto OCR invisible y seleccionable (la letra es el dibujo fiel).
  ``mixto``           texto OCR visible y tipografiado + calco SOLO de lo que no es texto. El texto sale del campo de
                      tinta con una máscara de cajas OCR dilatadas (las reglas, que cruzan las cajas, se conservan).

Relleno: ``medido`` (el color de cada componente en la foto) o ``pura`` (tinta normalizada: negro y colores oscuros,
papel blanco; los bordes no se mueven).
"""

from __future__ import annotations
from .. import _entorno


import copy
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from legereocr import limites
from legereocr.salidas._comun import renglones_de
from legereocr.tipos import Palabra
from legereocr.salidas._calco import (Calco, FiltroRuido, Limites, campo_cobertura, factor_reduccion,
                                      limites_del_entorno, trazar)
from legereocr.salidas._origen import comprobar_no_es_origen, misma_ruta as _misma_ruta  # noqa: F401
from legereocr.salidas.pdf_transcrito import (
    _ANCHOS_HELV, _ancho_familia, _clave_caja, _estilos_de_pagina, _HUECO_PALABRAS, _SNAP_ITERACIONES, _SNAP_MIN_VECINAS, _SNAP_TAM, _TZ_LINEA, _TZ_PALABRA_REL, TAM_MIN_PT, TZ_MIN, _CONF_RUIDO_MIN, _ancho_corridas,
    _cajas_palabras_render, _corridas, _detectar_reglas, _extremos_x, _factor_pt, _es_vertical,
    _negritas_de_pagina, _quitar_lineas_sobre_texto, _tamanos_de_linea, _topes_de_fuente)

MODOS = ("calco", "calco_buscable", "mixto")
RELLENOS = ("medido", "pura")
_CUANTO_COLOR = 24            # los colores se agrupan en cubos de este tamaño (menos grupos = SVG más chico)
_CLASES_NO_TEXTO = {"logo", "sello", "firma", "foto", "grafico"}


def preparar_imagen(img: np.ndarray, pre) -> np.ndarray:
    """Preparación opcional antes de calcar. ``pre``: ``None``/``"legere"``/``"ninguna"`` (la imagen tal cual; la de
    Legere ya viene corregida del pipeline), ``"niveles"`` (niveles de papel y tinta por zona), ``"rescate:<receta>"``
    (una receta del rescate: ``niv``, ``niv_g07``, ``niv_cl2``, ``apl_cl4``, ``glob_g07``) o un callable
    ``imagen -> imagen`` del MISMO tamaño (gancho de la deconvolución)."""
    if pre is None or pre in ("legere", "ninguna"):
        return img
    if callable(pre):
        out = pre(img)
        # otro tipo o forma fallaba con AttributeError/cv2.error, y un float en [0, 1] o con NaN daba un calco vacío
        # sin aviso
        if (not isinstance(out, np.ndarray) or out.dtype != np.uint8 or out.shape[:2] != img.shape[:2]
                or not (out.ndim == 2 or (out.ndim == 3 and out.shape[2] == 3))):
            forma = f"{out.dtype} {out.shape}" if isinstance(out, np.ndarray) else type(out).__name__
            raise ValueError("pre= debe devolver una imagen uint8 (gris o BGR de 3 canales) del mismo tamaño que la "
                             f"entrada {img.shape[:2]}; devolvió {forma}")
        return out if out.ndim == 3 else cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    if pre == "niveles":
        from legereocr.pre import niveles
        return niveles.niveles_por_zona(img)
    if isinstance(pre, str) and pre.startswith("rescate:"):
        from legereocr.pre import rescate
        nombre = pre.split(":", 1)[1]
        for n, im in rescate.candidatas(img, {nombre}):
            if n == nombre:
                return im
        raise ValueError(f"receta de rescate desconocida o igual a la base: {nombre!r}")
    raise ValueError(f"pre= no reconocido: {pre!r}")


@dataclass
class TextoVec:
    linea: object
    color: tuple              # BGR
    visible: bool
    tam_pt: float
    negrita: bool
    corridas: list | None = None     # página nativa: trozos con su fuente, tamaño y posición exactos (``_nativo_vec``)
    familia: str = "sans"            # página de imagen: Helvetica, Times o Courier base-14 (``tipografia``)
    estilos: dict | None = None      # {caja de palabra: (negrita, cursiva)} estimado de la imagen


@dataclass
class PaginaVectorial:
    ancho: int                # px de la imagen corregida
    alto: int
    esc: float                # pt por px
    papel: tuple              # BGR
    calco: Calco
    grupos: list = field(default_factory=list)    # [(bgr, [indices de contorno])]; cada exterior seguido de sus huecos
    textos: list = field(default_factory=list)    # [TextoVec]
    avisos: list = field(default_factory=list)
    modo: str = "calco"
    pagina: object = None
    precision: int = 2        # decimales de las coordenadas del SVG (2 = centésimas de px; 1 = décimas)


def _norm_color(bgr, relleno: str) -> tuple:
    b = np.asarray(bgr, np.float32)
    if relleno == "pura":
        luz = float(b.max())
        croma = float(b.max() - b.min())
        if croma < 40 or luz < 90:
            b = np.array([18, 18, 18], np.float32)
        else:
            b = b * min(1.0, 150.0 / max(luz, 1.0))
    q = _CUANTO_COLOR
    b = np.clip(np.round(b / q) * q, 0, 255) if relleno == "medido" else np.clip(np.round(b), 0, 255)
    return tuple(int(v) for v in b)


def _papel_medido(img, cov) -> tuple:
    m = cov < 0.1
    px = img.reshape(-1, 3)[m.reshape(-1)] if m.sum() > 50 else img.reshape(-1, 3)
    return tuple(int(v) for v in np.median(px, axis=0))


# Tinta CONSERVADA: la mediana de los píxeles con cov > 0.6 cae en el borde de los trazos finos (a 200-300 ppp casi ningún
# píxel llega a cobertura total) y pinta la página más pálida que el escaneo. El relleno que conserva la tinta es el color
# cuya oscuridad, por el área del contorno, iguala la suma de (papel - píxel) de su vecindad; nunca más claro que la mediana.
TINTA_CONSERVADA = True
CROMA_CONSERVAR = 30.0       # sin decisión neutro/color, solo la tinta casi neutra se oscurece
_AREA_MIN_TINTA = 6.0
_K_CERCA = 5
_P_NUCLEO = 1.0


def _poligono(curvas) -> np.ndarray:
    c = np.asarray(curvas, np.float64)
    medio = (c[:, 0] + 3 * c[:, 1] + 3 * c[:, 2] + c[:, 3]) / 8.0
    return np.stack([c[:, 0], medio], axis=1).reshape(-1, 2)


def _mascara_componente(curvas, hijos, caja):
    """Máscara (bool) del componente (exterior menos huecos) dentro de ``caja``, o ``None`` si no hay nada."""
    x0, y0, x1, y1 = caja
    if x1 <= x0 or y1 <= y0:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    off = np.array([x0, y0], np.float64)

    def pts(c):
        return np.round((_poligono(c) - off) * 16.0).astype(np.int32)

    cv2.fillPoly(m, [pts(curvas)], 1, lineType=cv2.LINE_8, shift=4)
    for h in hijos:
        cv2.fillPoly(m, [pts(h)], 0, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def _tinta_conservada(img, cov, caja, mascara, mediana, papel_global):
    """Color BGR que conserva la tinta de ``mascara`` (en ``caja``); ``mediana`` es la cota por arriba (el más claro)."""
    x0, y0, x1, y1 = caja
    area = float(mascara.sum())
    if area < _AREA_MIN_TINTA:
        return mediana
    reg = img[y0:y1, x0:x1].astype(np.float32)
    c = cov[y0:y1, x0:x1]
    cerca = cv2.dilate(mascara.astype(np.uint8), np.ones((_K_CERCA, _K_CERCA), np.uint8)).astype(bool)
    lejos = ~cv2.dilate(mascara.astype(np.uint8), np.ones((_K_CERCA + 6, _K_CERCA + 6), np.uint8)).astype(bool) & (c < 0.1)
    papel = np.median(reg[lejos], axis=0) if lejos.sum() >= 30 else np.asarray(papel_global, np.float32)
    tinta = np.maximum(papel[None, :] - reg[cerca], 0.0).sum(axis=0)
    col = np.clip(papel - tinta / area, 0.0, 255.0)
    px = reg[mascara]
    lum = px.mean(axis=1)
    nucleo = px[lum <= np.percentile(lum, _P_NUCLEO)].mean(axis=0)
    med = np.asarray(mediana, np.float32)
    lum = lambda c: float(0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2])   # noqa: E731
    objetivo = min(lum(col), lum(nucleo))
    pl = lum(papel)
    k = float(np.clip((pl - objetivo) / max(pl - lum(med), 1.0), 1.0, 3.0))
    dif = papel - med
    k = min(k, float(np.min(papel[dif > 1.0] / dif[dif > 1.0]))) if (dif > 1.0).any() else k   # ningún canal pasa de negro: el tono se conserva
    k = max(k, 1.0)
    return np.clip(papel - (papel - med) * k, 0.0, 255.0)       # oscurece la mediana SIN cambiar su tono


def _color_tinta(img, cov, x0, y0, x1, y1, defecto=(30, 30, 30)):
    reg = img[y0:y1, x0:x1]
    c = cov[y0:y1, x0:x1]
    m = c > 0.6
    if m.sum() < 1:
        m = c >= (c.max() * 0.8) if c.size and c.max() > 0.2 else m
    if m.sum() < 1:
        return np.array(defecto, np.float32)
    return np.median(reg[m], axis=0)


# Color NEUTRO: la tinta cuyo croma, tras llevar el papel de la página a gris, queda bajo ``UMBRAL`` en la MEDIANA y bajo
# ``UMBRAL_P90`` en el percentil 90 de sus píxeles, es negra/gris: se pinta gris de su luminancia (el croma del JPEG y la luz
# de color no son color de la tinta). El segundo umbral protege a los componentes de varios colores que se tocan (sello
# rojo con firma azul): su mediana es un color que no existe. Medido en ``benchmark/calco/color_neutro.py``.
# ``None``/``False`` = apagado; ``True`` = estos umbrales; un número = otro ``UMBRAL``.
# ACTIVO por defecto (``LEGERE_SVG_NEUTRO=0`` lo apaga): sin él la tinta gris sale con tintes inventados (cubos por canal).
# Antes era opt-in: la verificación independiente (benchmark/calco/VERIFICACION-svglogos-oct23.md) vio tinta de
# color REAL de croma 25-48 (azul marino, verde oscuro, petróleo de membretes y escudos) pintada gris con 40/60; los umbrales
# 20/45 y la guarda ``PAPEL_CROMA_MAX`` salen de ``benchmark/calco/RESULTADOS-svgcolor-oct24.md``.
CAPAS_DEFECTO: bool | None = None               # None = lo decide LEGERE_SVG_CAPAS (capas de color por componente)
NEUTRO_DEFECTO: float | bool | None = None      # None = lo decide LEGERE_SVG_NEUTRO
UMBRAL = 20.0
UMBRAL_P90 = 45.0
PAPEL_CROMA_MAX = 60.0   # si el «papel» es ya de color (foto sobre mesa roja) el balance no sirve: no se neutraliza


def _neutro_de_entorno() -> float | bool | None:
    """``LEGERE_SVG_NEUTRO``: sin fijar o ``1`` = umbrales medidos (por defecto); ``0`` = apagado; un número > 0 = otro
    ``UMBRAL``. ``None`` = apagado explícito."""
    crudo = os.environ.get("LEGERE_SVG_NEUTRO", "").strip().lower()
    if crudo in ("", "1", "on", "si", "true"):
        return True
    if crudo in ("0", "off", "no", "false"):
        return None
    try:
        valor = float(crudo)
    except ValueError:
        return True
    return valor if valor > 0 else None


def _resolver_neutro(neutro):
    if neutro is None:
        neutro = NEUTRO_DEFECTO if NEUTRO_DEFECTO is not None else _neutro_de_entorno()
    if neutro is False or neutro is None:
        return None
    return UMBRAL if neutro is True else float(neutro)


def _croma_balanceado(bgr, papel) -> float:
    """Croma (max-min) del color de la tinta tras llevar el papel a gris: lo que queda es color PROPIO de la tinta."""
    p = np.maximum(np.asarray(papel, np.float32), 1.0)
    b = np.clip(np.asarray(bgr, np.float32) * (p.mean() / p), 0, 255)
    return float(b.max() - b.min())


def _color_y_pureza(img, cov, x0, y0, x1, y1, papel, defecto=(30, 30, 30)):
    """-> (mediana BGR de la tinta, percentil 90 del croma por PÍXEL de esa tinta tras balancear por el papel)."""
    reg = img[y0:y1, x0:x1]
    c = cov[y0:y1, x0:x1]
    m = c > 0.6
    if m.sum() < 1:
        m = c >= (c.max() * 0.8) if c.size and c.max() > 0.2 else m
    if m.sum() < 1:
        return np.array(defecto, np.float32), 0.0
    px = reg[m].astype(np.float32)
    p = np.maximum(np.asarray(papel, np.float32), 1.0)
    b = np.clip(px * (p.mean() / p), 0, 255)
    return np.median(px, axis=0), float(np.percentile(b.max(1) - b.min(1), 90))


def _es_de_color(bgr, p90, papel, umbral) -> bool:
    pa = np.asarray(papel, np.float32)
    return bool(float(pa.max() - pa.min()) >= PAPEL_CROMA_MAX or _croma_balanceado(np.asarray(bgr, np.float32), papel) >= umbral
                or p90 >= UMBRAL_P90)


def _neutralizar(bgr, p90, papel, umbral):
    """``bgr`` (mediana de la tinta) -> gris de su luminancia si es tinta de un solo color casi neutro."""
    b = np.asarray(bgr, np.float32)
    if _es_de_color(b, p90, papel, umbral):
        return b
    lum = float(0.114 * b[0] + 0.587 * b[1] + 0.299 * b[2])
    return np.array([lum, lum, lum], np.float32)


def _conservar(img, calco, caja, curvas, huecos, col, papel_g):
    if not TINTA_CONSERVADA or papel_g is None:
        return col
    m = _mascara_componente(curvas, huecos, caja)
    return col if m is None else _tinta_conservada(img, calco.cov, caja, m, col, papel_g)


def _agrupar(img, calco: Calco, relleno: str, neutro: float | None = None):
    """Color por componente (exterior + sus huecos) -> grupos [(bgr, [idx...])] en orden de dibujo."""
    hijos: dict[int, list[int]] = {}
    for i, p in enumerate(calco.padres):
        if p >= 0:
            hijos.setdefault(p, []).append(i)
    alto, ancho = calco.cov.shape
    grupos: dict[tuple, list] = {}
    papel = _papel_medido(img, calco.cov) if neutro is not None and relleno == "medido" else None
    papel_g = papel if papel is not None else (_papel_medido(img, calco.cov) if TINTA_CONSERVADA and relleno == "medido" else None)
    for i, curvas in enumerate(calco.contornos):
        if calco.padres[i] >= 0:
            continue
        caja = _caja_contorno(curvas, ancho, alto)
        if papel is not None:
            col, p90 = _color_y_pureza(img, calco.cov, *caja, papel)
            if not _es_de_color(col, p90, papel, neutro):     # la decisión neutro/color sigue siendo la de la mediana medida
                cons = _conservar(img, calco, caja, curvas, [calco.contornos[j] for j in hijos.get(i, [])], col, papel_g)
                lum = float(0.114 * cons[0] + 0.587 * cons[1] + 0.299 * cons[2])
                col = np.array([lum, lum, lum], np.float32)   # la tinta de color se queda con su mediana (oscurecerla la satura)
        else:
            col = _color_tinta(img, calco.cov, *caja)
            if relleno == "medido" and papel_g is not None and _croma_balanceado(col, papel_g) < CROMA_CONSERVAR:
                col = _conservar(img, calco, caja, curvas, [calco.contornos[j] for j in hijos.get(i, [])], col, papel_g)
        col = _norm_color(col, relleno)
        g = grupos.setdefault(col, [])
        g.append(i)
        g.extend(hijos.get(i, []))
    return list(grupos.items())


def _resolver_capas(capas) -> bool:
    if capas is None:
        if CAPAS_DEFECTO is not None:
            return bool(CAPAS_DEFECTO)
        return _entorno.booleano("LEGERE_SVG_CAPAS", False)
    return bool(capas)


def _grupos_de_capas(img, calco: Calco, tol, ibp, niveles, escala):
    """Capas de color de los componentes de varios colores (``_capas_color``): se añaden contornos a ``calco`` y se
    devuelven como grupos que se dibujan ENCIMA de los del componente."""
    from legereocr.salidas._capas_color import capas as _capas

    def _trazo(reg, cov=None, **kw):
        return trazar(reg, tol=tol, ibp=ibp, nivel=calco.nivel, niveles=niveles, escala=escala, cov=cov, **kw)

    grupos: dict[tuple, list] = {}
    for bgr, contornos, padres in _capas(img, calco.cov, _trazo, calco.nivel):
        base = len(calco.contornos)
        col = _norm_color(bgr, "medido")
        calco.contornos.extend(contornos)
        calco.padres.extend([p if p < 0 else p + base for p in padres])
        calco.n_curvas += sum(len(c) for c in contornos)
        ext = [base + i for i, p in enumerate(padres) if p < 0]
        ids = grupos.setdefault(col, [])
        for e in ext:
            ids.append(e)
            ids.extend(base + j for j, p in enumerate(padres) if p == e - base)
    return list(grupos.items())


def _caja_contorno(curvas, ancho, alto):
    pts = curvas.reshape(-1, 2)
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 1
    return max(x0, 0), max(y0, 0), min(x1, ancho), min(y1, alto)


def _centro_en(caja, regiones) -> bool:
    cx, cy = (caja[0] + caja[2]) / 2.0, (caja[1] + caja[3]) / 2.0
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regiones)


def lineas_de_texto(pagina, modo: str, lineas: list | None = None) -> list:
    """Líneas OCR que se escriben como texto. Fuera: vacías, ruido (token corto de baja confianza), rótulos
    verticales y —en ``mixto``— las que caen en una figura (sello, firma, logo), que se calcan.
    ``lineas``: renglones ya hechos (los de la página nativa leídos del PDF) en vez de los de ``pagina``."""
    figuras = [f.caja for f in (getattr(pagina, "figuras", None) or [])
               if getattr(f, "clase", "") in _CLASES_NO_TEXTO or not hasattr(f, "clase")]
    out = []
    for ln in (renglones_de(pagina.lineas) if lineas is None else lineas):
        t = ln.texto.strip()
        if not t:
            continue
        if ln.confianza < _CONF_RUIDO_MIN and len(t) <= 3:
            continue
        if _es_vertical(ln.caja, ln.texto):
            continue
        if modo == "mixto" and figuras and _centro_en(ln.caja, figuras):
            continue
        out.append(ln)
    return out


def _no_es_tipografiable(ln, img, cov) -> bool:
    """Texto que NO se escribe como texto aunque el OCR lo haya leído: en negativo (blanco sobre fondo oscuro: la caja
    es casi toda tinta) o con tinta de color saturado (sellos, bolígrafo, membretes), que se calcan para no perder el
    color ni el trazo."""
    x0, y0, x1, y1 = [int(round(v)) for v in ln.caja]
    alto, ancho = cov.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, ancho), min(y1, alto)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return False
    c = cov[y0:y1, x0:x1]
    if float(np.median(c)) > 0.5:
        return True
    tinta = img[y0:y1, x0:x1][c > 0.6]
    if len(tinta) >= 8:
        m = np.median(tinta, axis=0)
        return float(m.max() - m.min()) > 70.0
    return False


def disponer_palabras(linea, tam_pt: float, esc: float, negrita: bool, familia: str = "sans",
                      estilos: dict | None = None, con_estilo: bool = False) -> list:
    """Dónde va cada palabra de una línea: ``[(texto, x_px, ancho_px)]`` (con ``con_estilo``, más ``(negrita, cursiva)``). Es la geometría de ``pdf_transcrito._ops_texto``
    (Tz de línea que encaja de la 1.ª a la última palabra, cada palabra ±4 % de ese Tz, nunca encima de la anterior ni
    de la siguiente) para el SVG, que no tiene operador ``Tz`` y pide el ancho de cada palabra (``textLength``)."""
    visibles = [p for p in (linea.palabras or []) if p.texto.strip()] or [
        type("_P", (), {"texto": linea.texto.strip(), "caja": linea.caja})()]
    corr = [_corridas(p.texto, False) for p in visibles]
    est_pal = []
    for p in visibles:
        n, c = (estilos or {}).get(_clave_caja(p.caja), (False, False))
        est_pal.append((bool(negrita) or n, c))
    anchos = [_ancho_corridas(c, n, familia, cu) / 1000.0 for c, (n, cu) in zip(corr, est_pal)]
    em = sum(anchos) + _ancho_familia(" ", False, familia) / 1000.0 * (len(visibles) - 1)
    tz_linea = 100.0
    t0, t1 = _extremos_x(linea)
    if em > 0 and t1 > t0:
        tz_linea = max(_TZ_LINEA[0], min(_TZ_LINEA[1], 100.0 * (t1 - t0) * esc / (em * tam_pt)))
    hueco = _HUECO_PALABRAS * tam_pt
    fin_previo = None
    out = []
    for k, p in enumerate(visibles):
        if not corr[k]:
            continue
        est = anchos[k] * tam_pt
        destino = (p.caja[2] - p.caja[0]) * esc
        tz = tz_linea
        if est > 0 and destino > 0:
            tz = 100.0 * destino / est
        tz = max(tz_linea * (1 - _TZ_PALABRA_REL), min(tz_linea * (1 + _TZ_PALABRA_REL), tz))
        bx = p.caja[0] * esc
        if fin_previo is not None:
            bx = max(bx, fin_previo + hueco)
        if k < len(visibles) - 1 and est > 0:
            libre = visibles[k + 1].caja[0] * esc - bx - hueco
            if est * tz / 100.0 > libre:
                tz = max(TZ_MIN, 0.85 * tz_linea, 100.0 * libre / est)
        fin_previo = bx + est * tz / 100.0
        out.append((p.texto, bx / esc, max(est * tz / 100.0 / esc, 0.1)) + ((est_pal[k],) if con_estilo else ()))
    return out


def mascara_texto(img, lineas, dilatar_frac: float = 0.18, dilatar_min: int = 2) -> np.ndarray:
    """Máscara booleana de las cajas OCR (palabras si las hay) dilatadas, sin las reglas que las cruzan."""
    alto, ancho = img.shape[:2]
    m = np.zeros((alto, ancho), np.uint8)
    for ln in lineas:
        h = ln.caja[3] - ln.caja[1]
        d = max(dilatar_min, int(round(dilatar_frac * h)))
        cajas = [p.caja for p in ln.palabras if p.texto.strip()] if ln.palabras else [ln.caja]
        for (x0, y0, x1, y1) in cajas or [ln.caja]:
            xa, ya = max(int(np.floor(x0)) - d, 0), max(int(np.floor(y0)) - d, 0)
            xb, yb = min(int(np.ceil(x1)) + d, ancho), min(int(np.ceil(y1)) + d, alto)
            m[ya:yb, xa:xb] = 1
        # el hueco entre palabras de la misma línea también es texto (comas, guiones, puntos finales)
        x0, y0, x1, y1 = ln.caja
        m[max(int(y0) - d, 0):min(int(np.ceil(y1)) + d, alto), max(int(x0) - d, 0):min(int(np.ceil(x1)) + d, ancho)] = 1
    reglas = np.zeros_like(m)
    cajas = _cajas_palabras_render(lineas)
    for (x0, y0, x1, y1) in _quitar_lineas_sobre_texto(_detectar_reglas(img), cajas):
        # un trazo que cabe entero dentro de una palabra es una asta de letra (H, L, I, D), no una regla
        if any(px0 - 2 <= min(x0, x1) and max(x0, x1) <= px1 + 2 and py0 - 2 <= min(y0, y1) and max(y0, y1) <= py1 + 2
               for px0, py0, px1, py1 in cajas):
            continue
        cv2.line(reglas, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), 1, 5)
    return (m > 0) & ~(reglas > 0)


_COLA_MAX_CHARS = 16        # una cola de palabra des-guionada mide a lo sumo esto (en medios alto de línea)


def _hueco_izquierdo(ln, cajas):
    """(borde izquierdo de la columna de ``ln``, hueco hasta su primera palabra) con el tope de ``_COLA_MAX_CHARS``."""
    x0, y0, x1, y1 = ln.caja
    h = y1 - y0
    izq = x0
    for ox0, oy0, ox1, oy1 in cajas:
        if abs((oy0 + oy1) / 2.0 - (y0 + y1) / 2.0) > 8 * h or ox0 >= izq:
            continue
        if min(x1, ox1) - max(x0, ox0) > 0.3 * min(x1 - x0, ox1 - ox0):
            izq = ox0
    izq = max(izq, x0 - _COLA_MAX_CHARS * 0.5 * h)
    return izq, x0 - izq


def _afm(texto: str) -> float:
    return _ancho_corridas(_corridas(texto, False), False)


def tamanos_por_palabras(lineas: list, esc: float, negritas: set) -> dict:
    """Tamaño de letra (pt) por línea de una página NATIVA, desde el ancho de sus PALABRAS (no el de la línea).

    Las cajas nativas son exactas, pero el texto justificado estira los espacios: con el ancho de la línea, un renglón
    holgado salía con letra 20-30 % mayor que su vecino del mismo cuerpo. La mediana de ``ancho de la palabra / ancho
    AFM`` no depende de los espacios. Después, el mismo agrupamiento por mediana que ``_tamanos_de_linea``."""
    crudos = {}
    for ln in lineas:
        texto = ln.texto.strip()
        if not texto:
            continue
        h = (ln.caja[3] - ln.caja[1]) * esc * 0.96
        razones, largas = [], 0
        for p in ln.palabras or []:
            t = p.texto.strip()
            em = _ancho_corridas(_corridas(t, True), id(ln) in negritas) / 1000.0 if t else 0.0
            if len(t) >= 3 and em > 0 and p.caja[2] > p.caja[0]:
                razones.append((p.caja[2] - p.caja[0]) * esc / em)
                largas += len(t) >= 6
        tam = float(np.median(razones)) if len(razones) >= 2 or largas else h
        crudos[id(ln)] = min(max(tam, 0.8 * h), 1.3 * h) if h > 0 else tam
    salida = dict(crudos)
    for _ in range(_SNAP_ITERACIONES):
        orden = sorted(salida.values())
        nuevo = {}
        for k, t in salida.items():
            vecinos = [v for v in orden if t / _SNAP_TAM <= v <= t * _SNAP_TAM]
            nuevo[k] = float(np.median(vecinos)) if len(vecinos) >= _SNAP_MIN_VECINAS else t
        if nuevo == salida:
            break
        salida = nuevo
    return salida


def reponer_colas(lineas: list) -> tuple[list, dict, list]:
    """Página NATIVA: devuelve las colas de palabras des-guionadas a su sitio.

    La ingesta deja «conversations,» en el renglón de «con-» (con su caja) y borra la cola «versations,» del renglón
    siguiente: un hueco sin texto. Aquí se parte la palabra en «con-» + «versations,» (el corte por proporción de
    anchos: la caja de la cabeza contra el hueco) y cada trozo va en su renglón y en su sitio. Sin renglón anterior con
    una última palabra acortada, la línea queda igual (``colas_de_guion`` solo borra el hueco).

    Devuelve ``(lineas, medida, cabezas)``: ``medida[id(linea_nueva)]`` es la línea ORIGINAL cuyo ancho sirve para
    elegir el tamaño de letra (la cola metida en el hueco lo falsearía), y ``cabezas`` las cajas de las «con-» que
    se reescribieron (el guion de la capa nativa cae fuera de su caja: se borra un poco más a la derecha)."""
    util = [ln for ln in lineas if ln.texto.strip() and ln.palabras]
    cajas = [ln.caja for ln in util]
    actual: dict[int, object] = {id(ln): ln for ln in util}      # la versión vigente de cada línea (puede ser A y B)
    medida: dict[int, object] = {}
    cabezas: list = []
    for b0 in util:
        izq, gap = _hueco_izquierdo(b0, cajas)
        hb = b0.caja[3] - b0.caja[1]
        if gap < 0.6 * hb:
            continue
        cb = (b0.caja[1] + b0.caja[3]) / 2.0
        arriba = [a for a in util if a is not b0 and 0 < cb - (a.caja[1] + a.caja[3]) / 2.0 <= 2.2 * hb
                  and min(a.caja[2], b0.caja[2]) - max(a.caja[0], b0.caja[0]) > 0.3 * min(a.caja[2] - a.caja[0],
                                                                                      b0.caja[2] - b0.caja[0])]
        if not arriba:
            continue
        a0 = max(arriba, key=lambda q: q.caja[1])
        a, b = actual[id(a0)], actual[id(b0)]
        pa = [p for p in a.palabras if p.texto.strip()]
        if len(pa) < 2 or a.texto.rstrip().endswith("-") and pa[-1].texto.endswith("-"):
            continue
        w = pa[-1]
        t = w.texto
        resto = pa[:-1]
        ancho_medio = sum(p.caja[2] - p.caja[0] for p in resto) / max(1, sum(len(p.texto) for p in resto))
        bw = w.caja[2] - w.caja[0]
        if len(t) < 5 or ancho_medio <= 0 or bw >= 0.75 * len(t) * ancho_medio or sum(len(p.texto) for p in pa) < 8:
            continue
        razones = [(p.caja[2] - p.caja[0]) / (_afm(p.texto) / 1000.0) for p in resto if len(p.texto) >= 3 and _afm(p.texto) > 0]
        px_em = float(np.median(razones)) if razones else 0.0
        libre = max(gap - 0.25 * hb, 1.0)
        if px_em > 0:
            k = min(range(2, len(t) - 1), key=lambda k: abs(_afm(t[:k] + "-") / 1000.0 * px_em - bw)
                    + abs(_afm(t[k:]) / 1000.0 * px_em - libre))
        else:
            obj = bw / (bw + gap)
            k = min(range(2, len(t) - 1), key=lambda k: abs(_afm(t[:k] + "-") / (_afm(t[:k] + "-") + _afm(t[k:])) - obj))
        cabeza, cola = t[:k] + "-", t[k:]
        fin_cola = max(izq + 1.0, b0.caja[0] - 0.25 * hb)
        na = copy.copy(a)
        na.palabras = [*a.palabras[:-1], Palabra(texto=cabeza, caja=w.caja, confianza=w.confianza)]
        na.texto = " ".join(p.texto for p in na.palabras if p.texto.strip())
        nb = copy.copy(b)
        nb.palabras = [Palabra(texto=cola, caja=(izq, b.caja[1], fin_cola, b.caja[3]), confianza=w.confianza),
                       *b.palabras]
        nb.caja = (izq, b.caja[1], b.caja[2], b.caja[3])
        nb.texto = " ".join(p.texto for p in nb.palabras if p.texto.strip())
        actual[id(a0)], actual[id(b0)] = na, nb
        medida[id(nb)] = medida.get(id(b), b0)
        medida[id(na)] = medida.get(id(a), a0)
        cabezas.append((w.caja[0], w.caja[1], w.caja[2] + 0.5 * (w.caja[3] - w.caja[1]), w.caja[3]))
    return [actual.get(id(ln), ln) for ln in lineas], medida, cabezas


def colas_de_guion(lineas, shape) -> np.ndarray:
    """Máscara de las «colas» de palabras des-guionadas de una página NATIVA.

    La ingesta une «con-» + «versations» en una palabra con la caja de «con-» y descarta la caja de la cola: la cola
    queda en el renglón siguiente, a la izquierda de su primera palabra, sin texto ni caja. Si no se borra, sale en el
    calco con la letra original, pegada al texto nuevo. Se cubre el hueco entre el borde izquierdo de la columna y la
    primera palabra (tope: ``_COLA_MAX_CHARS``; en papel en blanco no borra nada)."""
    alto, ancho = shape[:2]
    m = np.zeros((alto, ancho), bool)
    cajas = [ln.caja for ln in lineas if ln.texto.strip()]
    for ln in lineas:
        x0, y0, x1, y1 = ln.caja
        h = y1 - y0
        if h <= 0 or not ln.texto.strip():
            continue
        izq, gap = _hueco_izquierdo(ln, cajas)
        if gap < 0.6 * h:
            continue
        d = max(2, int(round(0.18 * h)))
        m[max(int(y0) - d, 0):min(int(np.ceil(y1)) + d, alto), max(int(izq) - d, 0):min(int(x0), ancho)] = True
    return m


def zona_de_texto(shape, lineas, dilatar_frac: float = 0.3, dilatar_min: int = 3) -> np.ndarray:
    """Cajas de las líneas OCR dilatadas (booleana, ``shape`` = alto, ancho): dónde el filtro de ruido es laxo."""
    alto, ancho = shape[:2]
    m = np.zeros((alto, ancho), bool)
    for ln in lineas:
        if not ln.texto.strip():
            continue
        x0, y0, x1, y1 = ln.caja
        d = max(dilatar_min, int(round(dilatar_frac * (y1 - y0))))
        m[max(int(y0) - d, 0):min(int(np.ceil(y1)) + d, alto), max(int(x0) - d, 0):min(int(np.ceil(x1)) + d, ancho)] = True
    return m


def _resolver_ruido(ruido, lineas, shape):
    """``None``/``"off"`` -> sin filtro; ``"auto"`` -> el de defecto con la zona de texto OCR; o un ``FiltroRuido``."""
    if ruido is None or ruido == "off":
        return None
    if isinstance(ruido, FiltroRuido):
        return ruido
    if isinstance(ruido, dict):
        return FiltroRuido(zona=zona_de_texto(shape, lineas) if lineas else None, **ruido)
    if ruido != "auto":
        raise ValueError(f"ruido debe ser 'auto', 'off' o un FiltroRuido; recibí {ruido!r}")
    return FiltroRuido(zona=zona_de_texto(shape, lineas) if lineas else None)


def _resolver_reducir(reducir, lineas) -> float:
    """``None``/``"off"`` -> 1; ``"auto"`` -> por el alto de línea OCR mediano; o un factor explícito."""
    if reducir is None or reducir == "off":
        return 1.0
    if isinstance(reducir, str) and reducir.startswith("auto"):
        objetivo = float(reducir[4:] or 12)
        altos = [ln.caja[3] - ln.caja[1] for ln in lineas if ln.texto.strip()]
        return factor_reduccion(float(np.median(altos)), objetivo) if len(altos) >= 3 else 1.0
    return float(min(1.0, max(0.1, float(reducir))))


def construir(imagen: np.ndarray, pagina, *, modo: str = "calco_buscable", tol: float = 0.1, ibp: int = 6,
              niveles: str = "rejilla", relleno: str = "medido", pre=None, calibrar_nivel: bool = False,
              tope: Limites | None = None, esc: float | None = None, ruido="off", reducir="off",
              sigma_global: bool = True, precision: int = 2, ruta_pdf=None,
              nativo_fiel: bool = True, neutro=None, grandes=None, capas=None) -> PaginaVectorial:
    """Página -> ``PaginaVectorial`` (trazado y agrupado; no escribe nada).

    ``ruta_pdf``: el PDF de origen. En ``mixto`` y con una página NATIVA, el texto se lee de él carácter a carácter
    (renglón, fuente, tamaño y posición exactos: ``_nativo_vec``); ``nativo_fiel=False`` o un PDF ilegible dejan las
    líneas del ``Documento``."""
    if modo not in MODOS:
        raise ValueError(f"modo debe ser uno de {MODOS}; recibí {modo!r}")
    if relleno not in RELLENOS:
        raise ValueError(f"relleno debe ser uno de {RELLENOS}; recibí {relleno!r}")
    if not (isinstance(tol, (int, float)) and 0 < tol < float("inf")):    # NaN también falla (la CLI ya lo valida)
        raise ValueError(f"tol debe ser un número finito > 0; recibí {tol!r}")
    img = imagen if imagen.ndim == 3 else cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)
    alto, ancho = img.shape[:2]
    lineas_ocr = renglones_de(pagina.lineas) if pagina is not None else []
    lineas_txt = lineas_de_texto(pagina, modo) if pagina is not None and modo != "calco" else []
    base = preparar_imagen(img, pre)
    nivel = 0.5
    cov0 = campo_cobertura(base, niveles, lineas_ocr)[0]
    if calibrar_nivel and base is not img:
        # una curva no lineal (gamma, «negros») mueve el cruce del 50 %: se busca dónde quedó el borde de la foto
        c0 = campo_cobertura(img, niveles, lineas_ocr)[0]
        m = np.abs(c0 - 0.5) < 0.04
        if m.sum() > 60:
            nivel = float(np.clip(np.median(cov0[m]), 0.3, 0.7))
    nativa = getattr(pagina, "origen_texto", "") == "nativo"
    medida, cabezas, fiel = {}, [], None
    if modo == "mixto" and nativa and nativo_fiel and ruta_pdf is not None:
        from legereocr.salidas._nativo_vec import lineas_fieles
        fiel = lineas_fieles(ruta_pdf, pagina.indice, ancho, alto)
    if fiel is not None:
        corridas_de = {id(ln): cs for ln, cs in fiel}
        lineas_txt = lineas_de_texto(pagina, modo, [ln for ln, _ in fiel])
    elif modo != "calco" and nativa:
        lineas_txt, medida, cabezas = reponer_colas(lineas_txt)
    if modo == "mixto":
        lineas_txt = [ln for ln in lineas_txt if not _no_es_tipografiable(ln, img, cov0)]
    estilos, familia = {}, "sans"
    borrar = mascara_texto(img, lineas_txt) if modo == "mixto" and lineas_txt else None
    if borrar is not None and nativa and fiel is None:
        borrar = borrar | colas_de_guion(lineas_txt, borrar.shape)
        for x0, y0, x1, y1 in cabezas:
            borrar[max(int(y0), 0):int(np.ceil(y1)), max(int(x0), 0):int(np.ceil(x1))] = True
    escala = float(getattr(getattr(pagina, "transformacion", None), "escala", 1.0) or 1.0)
    calco = trazar(base, tol=tol, ibp=ibp, nivel=nivel, niveles=niveles, lineas=lineas_ocr,
                   borrar=borrar, tope=tope, escala=escala, cov=cov0, sigma_global=sigma_global,
                   ruido=_resolver_ruido(ruido, lineas_ocr, (alto, ancho)),
                   reducir=_resolver_reducir(reducir, lineas_ocr), grandes=grandes)
    esc = esc or (_factor_pt(pagina) if pagina is not None else 72.0 / 150.0)
    pv = PaginaVectorial(ancho=ancho, alto=alto, esc=esc, calco=calco, modo=modo, pagina=pagina,
                         papel=(255, 255, 255) if relleno == "pura" else _papel_medido(img, calco.cov),
                         avisos=list(calco.avisos), precision=precision)
    neutro = _resolver_neutro(neutro)
    pv.grupos = _agrupar(img, calco, relleno, neutro)
    if relleno == "medido" and _resolver_capas(capas):
        pv.grupos += _grupos_de_capas(img, calco, tol, ibp, niveles, escala)
    if fiel is not None and lineas_txt:
        for ln in lineas_txt:
            cs = corridas_de[id(ln)]
            pv.textos.append(TextoVec(ln, (0, 0, 0), True, cs[0].tam_pt, False, [
                replace(c, color=_norm_color(c.color, "pura")) if relleno == "pura" else c for c in cs]))
    elif modo != "calco" and lineas_txt:
        # el MISMO tamaño por línea que el transcrito: por ancho AFM, agrupado por mediana, negrita solo confirmada
        topes = _topes_de_fuente(lineas_txt, esc)
        para_medir = [medida.get(id(ln), ln) for ln in lineas_txt]
        negritas = _negritas_de_pagina(para_medir, pagina, esc)
        if modo == "mixto" and not nativa:
            estilos, familia = _estilos_de_pagina(pagina, img, esc)       # familia y estilo por palabra, como el transcrito
        tams = (tamanos_por_palabras(para_medir, esc, negritas) if nativa
                else _tamanos_de_linea(para_medir, pagina, esc, negritas, familia, estilos))
        visible = modo == "mixto"
        papel_t = None
        for ln in lineas_txt:
            x0, y0, x1, y1 = ln.caja
            tam = max(TAM_MIN_PT, min(tams.get(id(medida.get(id(ln), ln))) or (y1 - y0) * esc * 0.96, topes.get(id(ln), float("inf"))))
            xa, ya = max(int(x0), 0), max(int(y0), 0)
            caja_l = (xa, ya, min(int(np.ceil(x1)), ancho), min(int(np.ceil(y1)), alto))
            if visible and neutro is not None and relleno == "medido":
                if papel_t is None:
                    papel_t = _papel_medido(img, calco.cov)
                col, p90 = _color_y_pureza(img, calco.cov, *caja_l, papel_t, defecto=(20, 20, 20))
                col = _neutralizar(col, p90, papel_t, neutro)
            else:
                col = _color_tinta(img, calco.cov, *caja_l, defecto=(20, 20, 20)) if visible else np.zeros(3)
            pv.textos.append(TextoVec(ln, _norm_color(col, "pura" if relleno == "pura" else "medido")
                                      if visible else (0, 0, 0), visible, tam, id(medida.get(id(ln), ln)) in negritas,
                                      None, familia, estilos or None))
    return pv


MAX_BYTES_PAGINA_DEFECTO = 64 * 1024 * 1024
MAX_BYTES_DOC_DEFECTO = 1024 * 1024 * 1024
AVISO_BYTES_DOC = ("el documento pasó de {} bytes de salida vectorial (LEGERE_SVG_MAX_BYTES_DOC): la página sale sin "
                   "dibujo (resultado parcial)")
AVISO_PLAZO = ("el documento agotó su presupuesto de tiempo (LEGERE_MAX_SEGUNDOS): la página sale sin dibujo "
               "(resultado parcial)")


def _tope_con_plazo(tope: Limites | None, restante: float) -> Limites:
    base = tope or limites_del_entorno()
    segundos = restante if not base.max_segundos else min(base.max_segundos, restante)
    return Limites(base.max_contornos, base.max_curvas, max(segundos, 1e-6))


class PresupuestoBytes:
    """Bytes de salida vectorial de UN documento (``LEGERE_SVG_MAX_BYTES_DOC``; 0 = sin tope).

    El tope por página (``LEGERE_SVG_MAX_BYTES``) no acota el documento: N páginas de ruido son N x 64 MiB en disco
    (SVG) o en RAM hasta guardar (PDF), con una entrada de pocos KB (un TIFF o PDF que repite la misma página)."""

    def __init__(self, tope: int | None = None) -> None:
        self.tope = (limites._entero_no_negativo("LEGERE_SVG_MAX_BYTES_DOC", MAX_BYTES_DOC_DEFECTO)
                     if tope is None else max(0, int(tope)))
        self.usados = 0

    @property
    def agotado(self) -> bool:
        return bool(self.tope) and self.usados >= self.tope

    def tope_pagina(self) -> int:
        """Tope de la página siguiente: el de ``LEGERE_SVG_MAX_BYTES`` sin pasar de lo que le queda al documento."""
        por_pagina = limites._entero_no_negativo("LEGERE_SVG_MAX_BYTES", MAX_BYTES_PAGINA_DEFECTO)
        if not self.tope:
            return por_pagina
        restante = max(self.tope - self.usados, 1)
        return min(por_pagina, restante) if por_pagina else restante


def paginas_vectoriales(doc, imagenes, plazo: float | None = None, bytes_doc: PresupuestoBytes | None = None,
                        **opciones):
    """Itera ``(pagina, PaginaVectorial | None)``: None si la página no tiene imagen o vino con error.

    ``plazo``: instante (``time.monotonic()``) en que vence el presupuesto del DOCUMENTO (``LEGERE_MAX_SEGUNDOS``).
    La página en curso recorta su tope de tiempo a lo que queda; vencido, las siguientes salen sin dibujo, con aviso.
    ``bytes_doc``: el presupuesto de bytes del documento, que el escritor va sumando; agotado, ídem.
    """
    for pagina in doc.paginas:
        imagen = (imagenes or {}).get(pagina.indice)
        if imagen is None or pagina.ancho <= 0 or pagina.alto <= 0:
            yield pagina, None
            continue
        if bytes_doc is not None and bytes_doc.agotado:
            pagina.diagnostico["vectorial"] = {"modo": opciones.get("modo", "calco_buscable"),
                                               "avisos": [AVISO_BYTES_DOC.format(bytes_doc.tope)]}
            yield pagina, None
            continue
        opciones.setdefault("ruta_pdf", getattr(doc, "ruta", None))
        if plazo is None:
            yield pagina, construir(imagen, pagina, **opciones)
            continue
        restante = plazo - time.monotonic()
        if restante <= 0:
            pagina.diagnostico["vectorial"] = {"modo": opciones.get("modo", "calco_buscable"), "avisos": [AVISO_PLAZO]}
            yield pagina, None
            continue
        yield pagina, construir(imagen, pagina, **dict(opciones, tope=_tope_con_plazo(opciones.get("tope"), restante)))
