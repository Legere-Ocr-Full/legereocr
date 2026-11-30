"""Figuras de una página para el Word: logos, sellos, firmas, fotos y gráficos.

``figuras_de_pagina`` devuelve ``FiguraDoc`` listas para incrustar: caja AJUSTADA A LA TINTA,
PNG con el fondo de papel llevado a blanco puro y las palabras OCR que la figura tapa (la
maqueta las saca del flujo de texto).

Por qué no basta el layout (causa de los logos perdidos, oct-2026)
------------------------------------------------------------------
El transcrito PDF decide «imagen o texto» contando palabras OCR dentro de la región del layout;
un logo con texto (escudo + «República de…», logotipo en letras) arrastra palabras y se lee
como texto, y el layout ni siquiera marca muchos logos que viven dentro de la celda de una
cabecera. Aquí la decisión se toma sobre la TINTA:

1. máscara de «masa gráfica» = lo no blanco que no es regla recta ni palabra OCR de alta
   confianza (las palabras de baja confianza —letras de logotipo— se conservan);
2. cada grupo de masa es candidato; si arrastra palabras de baja confianza, solo vale con
   masa residual real fuera de las palabras (un rótulo de texto sucio no se vuelve imagen);
3. las regiones de figura del layout (modelo ``layout_s``) se aceptan con el mismo criterio de
   masa residual, así que un recuadro «ENTIDAD RECEPTORA» (marco fino + texto) se descarta y un
   logo con relleno gris se conserva;
4. con ``fuente_pdf`` y una imagen embebida que coincida, el recorte sale NÍTIDO del PDF a
   resolución nativa.

Las figuras dentro de una caja de ``cajas_excluir`` (tablas) se conservan si son pequeñas
frente a la tabla (el logo de la celda de cabecera) y llevan ``en_tabla`` = índice de la caja;
la que cubre casi toda la tabla es la tabla misma y se excluye.
"""
from __future__ import annotations
from .. import _entorno

import copy
import logging
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from legereocr.tipos import Palabra

_log = logging.getLogger("legereocr.salidas.figuras_doc")

# --- umbrales (fracciones del lado mayor de la página salvo que diga otra cosa) ---
_CONF_TEXTO_FIRME = 0.90        # palabra por encima: texto de verdad, se borra de la masa
_BLANCO_MASA = 205              # gris normalizado bajo el cual hay «masa» (relleno gris incluido)
_REGLA_LARGO_FRAC = 0.03        # largo mínimo de una regla recta
_REGLA_GROSOR_MAX = 12          # px: más grueso no es regla (barra de logo)
_UNION_FRAC = 0.012             # dilatación que une las piezas de un mismo logo
_LADO_MIN_FRAC = 0.02           # lado mínimo de la figura
_MASA_MIN_FRAC = 0.00004        # masa mínima (fracción del área de página)
_ASPECTO_MAX = 10.0             # más alargado = regla o borde
_AREA_MAX_FRAC = 0.30           # más grande = sombra, borde o página entera
_RESIDUAL_MIN = 0.18            # masa fuera de palabras / masa total para un blob con letras de baja confianza
_MAX_PALABRAS_LAYOUT = 12       # región del layout con más palabras: texto, salvo masa gráfica grande
_RESIDUAL_LAYOUT_AREA = 0.12    # masa residual / área de la región del layout (foto o gráfico grande)
_LINEAL_GROSOR = 14             # px: pieza más fina que esto y larga = resto de regla
_LINEAL_LARGO = 30
_LINEAL_MAX = 0.6               # fracción de masa en piezas lineales a partir de la cual no es figura
_OSCURO_RASGO = 120             # gris normalizado de la tinta propia de una figura
_RASGOS_MIN = 0.02              # fracción mínima de tinta oscura fuera de palabras y reglas
_PARCIAL_MIN = 0.15             # palabra solapada por la figura al menos así: entera o nada
_LINEAL_RALO = 0.30            # con masa rala (< _FILL_RALO de la caja) basta esta fracción lineal
_FILL_RALO = 0.07               # medido: escalerillas de reglas 0.05-0.06; firmas y marcas >= 0.09
_LINEAL_FINO = 8                # grosor máximo de lo que se quita antes de agrupar
_PARCIAL_FIRME = 0.20           # ídem para palabras de confianza alta (el texto vecino roza la figura)
_CONTRASTE_MIN = 18.0           # desviación del gris de la tinta propia: un relleno plano da < 10
_CROMA_TINTA_MIN = 30           # max(B,G,R)-min(B,G,R) mínimo de la tinta de color (sobre el croma del papel)
_RELLENO_COLOR_MAX = 0.45       # tinta de color / caja: más lleno es un logo, no un sello ni una firma
_CROMA_PALABRA = 0.50           # fracción de tinta cromática de una palabra para ser de la tinta de color
_SOLAPE_TEXTO_COLOR = 0.15      # la tinta de color solo se aísla si pasa sobre palabras (texto debajo)
_CLASES_FIGURA = ("image", "chart", "seal", "header_image", "footer_image")
_CONF_LAYOUT_MIN = 0.25
_ENTERA_DEFECTO = False         # LEGERE_FIGURA_ENTERA=0/1 fuerza; sin variable manda esto (opt-in: en el corpus
                                # real pasa a imagen membretes y tablas con reglas de formularios escaneados)
_CONF_ENTERA_MIN = 0.40         # confianza mínima de la región chart/image del layout para salir ENTERA
_CLASES_ENTERA = ("chart", "image")
_CLASES_PIE = ("figure_title", "chart_title")
_ENTERA_PAL_AREA_MAX = 0.40     # fracción del área de la región cubierta por cajas de palabras: más es prosa
_ENTERA_MASA_FUERA_MIN = 0.015  # tinta fuera de las palabras / área de la región: menos no es un gráfico
_ENTERA_RENGLON_LARGO = 6       # palabras de un renglón para contarlo como prosa
_ENTERA_DENSIDAD_MIN = 0.6       # fracción del tramo del renglón cubierta por palabras para contarlo como prosa
_ENTERA_RENGLONES_MAX = 12      # renglones largos que tolera una figura (leyendas, pies pegados)
_CLASES_TEXTO_ENTERA = ("text", "paragraph_title", "abstract", "content", "doc_title", "reference", "footnote",
                        "aside_text", "table", "number")
_ENTERA_CONF_TEXTO = 0.35       # una región de texto del layout con al menos esta confianza cuenta como texto de verdad
_ENTERA_TEXTOS_MAX = 2          # regiones de texto confiables DENTRO de la «figura»: más es una página mixta, no una figura
_ENTERA_TEXTO_FRAC_MAX = 0.30   # fracción de las palabras de la región que caen en regiones de texto confiables: más es mixta
_ENTERA_COLUMNAS_MIN = 3        # columnas de texto angostas a partir de las cuales la página es de periódico/revista
_PARRAFO_CONF_MIN = 0.80        # palabra firme de un párrafo
_PARRAFO_PALABRAS_MIN = 6       # palabras por renglón de un párrafo
_PARRAFO_DENSIDAD_MIN = 0.55    # fracción del tramo del renglón cubierta por palabras
_PARRAFO_RENGLONES_MIN = 3      # renglones apilados mínimos
_PARRAFO_HUECO_MAX = 1.2        # hueco vertical máximo entre renglones (en alturas de palabra)
_PARRAFO_ALINEA = 3.0          # renglones del mismo párrafo: mismo borde izquierdo o derecho (en alturas de palabra; cabe la sangría)
_PARRAFO_HUECO_X = 2.5          # hueco horizontal (en alturas de palabra) que parte un renglón visual en dos tramos
_PARRAFO_MARGEN = 4.0           # px entre el párrafo y lo que queda de la figura
_PARRAFO_TINTA_MIN = 40         # px de masa gráfica para contar que hay figura encima o debajo de un párrafo
_TEXTO_TINTA_CONF = 0.85        # confianza de las palabras cuya tinta cuenta como «texto leído»
_TEXTO_TINTA_PAL_MIN = 30        # y al menos tantas palabras dentro (un título sobre fondo gráfico tiene pocas)
_TEXTO_TINTA_MAX = 0.70         # tinta bajo texto leído / tinta total: más es texto, no figura
_BORDE_ALTURAS = 3.0            # texto firme a más de tantas alturas de palabra de lo gráfico: fuera de la figura
_BORDE_CONF = 0.85
_BORDE_AREA_MIN = 0.00002         # componente gráfico mínimo (fracción de la página) para fijar el marco de la figura
_REJILLA_CONF_MIN = 0.70
_REJILLA_PALABRAS_MIN = 12
_REJILLA_FILAS_MIN = 4
_REJILLA_COLS_MIN = 3
_REJILLA_COBERTURA_MIN = 0.60   # fracción de las palabras en filas con el número modal de columnas
_TABLA_CONF_LAYOUT = 0.20       # novena vuelta: una region ``table`` del layout, aun de confianza baja, sobre la figura es indicio
_TABLA_CONF_PAL = 0.70          # confianza minima de las palabras que cuentan como texto tabular
_TABLA_PAL_MIN = 9              # y al menos tantas dentro de la figura
_TABLA_GRUPOS = 3               # un renglon tabular tiene al menos tantos grupos de palabras separados por hueco
_TABLA_HUECO = 1.5              # hueco entre grupos, en alturas de palabra
_TABLA_FILAS_CON_LAYOUT = 2     # renglones tabulares que bastan si el layout tambien ve una tabla
_TABLA_NUM_FRAC = 0.50          # fraccion de tokens numericos que basta (con el layout) para ser tabla
_TABLA_RACHA = 4                # renglones tabulares consecutivos que bastan sin el layout
_TABLA_FILAS_REGLAS = 3         # renglones tabulares que bastan si ademas hay reglas de rejilla parciales
_REGLAS_LARGO_FRAC = 0.40       # H1: una regla de rejilla cubre al menos esta fraccion del lado de la region
_REGLAS_PUENTE_FRAC = 0.03      # H1: hueco que se puentea en una regla punteada o rota (fraccion del lado)
_REGLAS_H_MIN = 4               # H1: reglas horizontales (>= 3 filas)
_REGLAS_V_MIN = 3               # H1: reglas verticales (>= 2 columnas)
_REGLAS_CRUCES_MIN = 9          # H1: cruces de reglas horizontales y verticales
_MEMBRETE_ALTURAS = 1.0         # H2: texto firme a mas de tantas alturas del marco grafico ESTRECHO sale del recorte
_MEMBRETE_PALABRAS_MIN = 2      # H2: palabras firmes lejos (un renglon suelto no cuenta)
_PIE_CONF = 0.85                # H3: confianza de las palabras del pie
_PIE_INICIO = re.compile(r"^(figure|fig\.?|figura|tabla|table|gr[aá]fico|chart|source|fuente)(?![a-zá-ú])", re.I)
_PIE_CENTRADO = False            # H3: la regla del renglon corto centrado saca tambien la leyenda de un grafico: apagada
_PIE_CENTRO_FRAC = 0.12         # H3: renglon corto centrado: su centro a menos de esta fraccion del ancho del centro de la region
_PIE_ANCHO_MAX = 0.75           # H3: ... y de ancho menor que esta fraccion de la region
_PIE_HUECO_MIN = 0.5            # H3: hueco (en alturas de palabra) entre lo grafico y el renglon corto centrado
_CLASES_PARRAFO = ("text", "abstract", "content", "reference", "footnote", "aside_text")
_ENTERA_ALT_MAX = 600           # caracteres del texto alternativo
_CONF_LAYOUT_DIRECTA = 0.50      # región del layout que se acepta aunque la masa sin palabras no la vea
_AJUSTE_PUENTE = 7              # px: hueco blanco que se puentea al ajustar la caja a la tinta cruda (marco de logo)
_EN_TABLA_MAX = 0.40            # figura dentro de una tabla: hasta esta fracción del área de la tabla
_TRAZO_ALTO_MIN = 1.6           # un trazo (firma) mide al menos esto por el alto de una línea de texto firme
_CONF_TRAZO_MIN = 0.5            # palabra de tamaño normal con al menos esta confianza: texto, no basura de trazo
_TEXTO_FIRME_EN_CELDA = 2       # una «figura» en una tabla con tantas palabras firmes dentro es una celda, no figura
_PAPEL_BLANCO_MIN = 235         # figura entera: el papel del anillo con algun canal por debajo no es papel blanco: no se blanquea
_PAPEL_CROMA_MAX = 25           # ídem con mas dispersion entre canales que esto (foto a sangre, fondo de color)
_DPI_NATIVO_MAX = 450.0         # tope de resolución del recorte nítido
_MAX_PX_RECORTE = 12_000_000    # tope de píxeles del recorte nítido


@dataclass
class FiguraDoc:
    """Figura lista para el Word.

    ``caja``: px de la imagen CORREGIDA, ajustada a la tinta. ``png``: recorte con el papel en
    blanco puro. ``clase``: ``logo|foto|sello|firma|grafico``. ``palabras``: palabras OCR que la
    figura tapa. ``en_tabla``: índice de la caja de ``cajas_excluir`` que la contiene (-1 = suelta).
    """

    caja: tuple[float, float, float, float]
    png: bytes
    clase: str
    palabras: list[Palabra] = field(default_factory=list)
    en_tabla: int = -1
    alt: str = ""                    # texto alternativo (el texto leído de un sello, si se pidió ``sellos``)
    transparente: bool = False       # PNG con alfa: solo la tinta de color, el texto de debajo sigue siendo texto
    entera: bool = False             # región de figura del layout entera: sus palabras no se teclean, van de texto alternativo


# ------------------------------------------------------------------ geometría básica

def _area(c) -> float:
    return max(0.0, c[2] - c[0]) * max(0.0, c[3] - c[1])


def _interseccion(a, b) -> float:
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def _frac_en(a, b) -> float:
    """Fracción del área de ``a`` que cae dentro de ``b``."""
    return _interseccion(a, b) / _area(a) if _area(a) > 0 else 0.0


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _palabras_de(pagina) -> list[Palabra]:
    pals: list[Palabra] = []
    for ln in pagina.lineas or []:
        if ln.palabras:
            pals.extend(p for p in ln.palabras if p.texto.strip())
        elif ln.texto.strip() and ln.caja[2] > ln.caja[0]:
            pals.append(Palabra(ln.texto, tuple(ln.caja), ln.confianza))
    return pals


# ------------------------------------------------------------------ masas de tinta

def _gris_normalizado(imagen) -> np.ndarray:
    """Gris con el papel llevado a ~255 (corrige sombras suaves de iluminación)."""
    import cv2

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    pequena = cv2.resize(gris, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    papel_global = float(np.percentile(pequena, 90)) or 255.0
    k = max(3, int(0.06 * max(pequena.shape)) | 1)
    fondo = cv2.dilate(pequena, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    fondo = cv2.GaussianBlur(fondo, (0, 0), max(1.0, k / 3.0))
    if float(np.percentile(fondo, 98) - np.percentile(fondo, 2)) < 30.0:
        fondo = np.full_like(fondo, papel_global, dtype=np.float32)       # papel uniforme
    fondo = cv2.resize(fondo.astype(np.float32), (gris.shape[1], gris.shape[0]),
                       interpolation=cv2.INTER_LINEAR)
    return np.clip(gris.astype(np.float32) * 255.0 / np.maximum(fondo, 60.0), 0, 255
                   ).astype(np.uint8)


def _por_etiqueta(etiquetas: np.ndarray, elegidas) -> np.ndarray:
    """Máscara de los píxeles cuya componente está en ``elegidas`` (bool por etiqueta; la 0 es el fondo), en UNA pasada.
    Un ``mascara[etiquetas == i]`` por componente recorre la imagen entera cada vez: con ruido (miles de componentes) el
    costo era cuadrático (7.7 Mpx: 17 s; 75 Mpx: más de 600 s)."""
    elegidas = np.array(elegidas, dtype=bool)
    elegidas[0] = False
    return elegidas[etiquetas]


def _mascara_reglas(norm: np.ndarray, lado: int) -> np.ndarray:
    """Pixeles de líneas rectas finas (bordes de tabla/recuadro), tolerantes a ~1° de giro."""
    import cv2

    _, tinta = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    largo = max(40, int(lado * _REGLA_LARGO_FRAC))
    reglas = np.zeros_like(tinta)
    for eje in ("h", "v"):
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (largo, 1) if eje == "h" else (1, largo))
        morf = cv2.morphologyEx(tinta, cv2.MORPH_OPEN, kernel)
        n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(morf, 8)
        grosor = stats[:, cv2.CC_STAT_HEIGHT if eje == "h" else cv2.CC_STAT_WIDTH]
        reglas[_por_etiqueta(etiquetas, grosor <= _REGLA_GROSOR_MAX)] = 255
    return cv2.dilate(reglas, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))


def _borrar_cajas(mascara: np.ndarray, cajas) -> None:
    """Borra las cajas de palabra con un margen del 20 % de su alto (3 a 14 px): la caja del OCR
    queda justa y deja halos de las letras que, agrupados, parecerían figura."""
    alto, ancho = mascara.shape
    for x0, y0, x1, y1 in cajas:
        margen = int(min(14, max(3, 0.2 * (y1 - y0))))
        mascara[max(0, int(y0) - margen):min(alto, int(y1) + margen),
                max(0, int(x0) - margen):min(ancho, int(x1) + margen)] = 0


def _abrir(mascara: np.ndarray, k: int = 5) -> np.ndarray:
    import cv2

    return cv2.morphologyEx(mascara, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))


@dataclass
class _Cand:
    caja: tuple[float, float, float, float]
    origen: str                       # "tinta" | "layout" | "layout_dir" | "pdf" | "traza"
    clase_layout: str = ""
    conf: float = 0.0
    region: tuple | None = None       # caja de la región del layout (figura entera): el papel se mide fuera de ELLA
    tinta: tuple | None = None        # (máscara bool de tinta, x0, y0) de la figura entera: para la guarda de cruce


def _agrupar(masa: np.ndarray, alto: int, ancho: int) -> list[tuple]:
    """Grupos de masa (dilatación) que pasan los filtros de tamaño: ``[(caja, masa_px)]``."""
    import cv2

    lado = max(alto, ancho)
    k = max(9, int(lado * _UNION_FRAC)) | 1
    unida = cv2.dilate(masa, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(unida, 8)
    grupos = []
    for i in range(1, n):
        x, y, w, h, _a = stats[i]
        sub = (masa[y:y + h, x:x + w] > 0) & (etiquetas[y:y + h, x:x + w] == i)
        pts = cv2.findNonZero(sub.astype(np.uint8))
        if pts is None:
            continue
        bx, by, bw, bh = cv2.boundingRect(pts)
        bx += x
        by += y
        tinta = int(sub.sum())
        if (min(bw, bh) < lado * _LADO_MIN_FRAC or tinta < alto * ancho * _MASA_MIN_FRAC
                or max(bw, bh) > min(bw, bh) * _ASPECTO_MAX
                or bw * bh > _AREA_MAX_FRAC * alto * ancho):
            continue
        grupos.append(((float(bx), float(by), float(bx + bw), float(by + bh)), tinta))
    return grupos


def _quitar_lineal(masa: np.ndarray) -> np.ndarray:
    """Quita de la masa los tramos rectos y finos (restos de reglas, aun alabeadas) que se pegan a
    los logos y los agrandan; los trazos de un logo o una firma, curvos o gruesos, sobreviven."""
    import cv2

    lineal = np.zeros_like(masa)
    for dim, kernel in ((3, (_LINEAL_LARGO, 1)), (2, (1, _LINEAL_LARGO))):
        morf = cv2.morphologyEx(masa, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        n, et, stats, _ = cv2.connectedComponentsWithStats(morf, 8)
        lineal[_por_etiqueta(et, stats[:, dim] <= _LINEAL_FINO)] = 255
    lineal = cv2.dilate(lineal, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return _abrir(np.where(lineal > 0, 0, masa).astype(np.uint8))


def _fraccion_lineal(masa: np.ndarray, caja) -> float:
    """Fracción de la masa de ``caja`` que son tramos rectos y finos (restos de reglas, aun curvas).

    Aperturas con kernels cortos (30 px) en horizontal y vertical, quedándose con las piezas de
    grosor <= ``_LINEAL_GROSOR``: tolera el alabeo de la página y no depende de que los tramos
    estén desconectados (una escalerilla de reglas rotas es un solo componente).
    """
    import cv2

    x0, y0, x1, y1 = (int(v) for v in caja)
    sub = (masa[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    total = int((sub > 0).sum())
    if total == 0:
        return 1.0
    lineal = np.zeros_like(sub)
    for dim, kernel in ((3, (_LINEAL_LARGO, 1)), (2, (1, _LINEAL_LARGO))):
        morf = cv2.morphologyEx(sub, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        n, et, stats, _ = cv2.connectedComponentsWithStats(morf, 8)
        lineal[_por_etiqueta(et, stats[:, dim] <= _LINEAL_GROSOR)] = 255
    return int((lineal > 0).sum()) / total


def _cubierta_por_palabras(caja, palabras: list[Palabra]) -> float:
    """Fracción de ``caja`` tapada por las cajas de palabras (suma, cajas de texto no se solapan)."""
    a = _area(caja)
    if a <= 0:
        return 0.0
    return min(1.0, sum(_interseccion(p.caja, caja) for p in palabras) / a)


def _blobs_de_masa(masa: np.ndarray, masa_total: np.ndarray, reglas: np.ndarray,
                   palabras: list[Palabra], alto: int, ancho: int) -> list[_Cand]:
    """Grupos de masa gráfica sin ayuda del layout (logo, sello, firma, foto no marcados)."""
    import cv2

    cerca = cv2.dilate(reglas, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    flojas = [p for p in palabras if p.confianza < _CONF_TEXTO_FIRME]
    salida: list[_Cand] = []
    for caja, tinta in _agrupar(masa, alto, ancho):
        bx, by, bx1, by1 = (int(v) for v in caja)
        if bx <= 2 or by <= 2 or bx1 >= ancho - 2 or by1 >= alto - 2:
            continue                                      # borde del escáner
        sub = masa[by:by1, bx:bx1] > 0
        if float((sub & (cerca[by:by1, bx:bx1] > 0)).sum()) > 0.4 * max(1, tinta):
            continue                                      # resto de una regla torcida
        lineal = _fraccion_lineal(masa, caja)
        if lineal > _LINEAL_MAX or (lineal >= _LINEAL_RALO
                                    and tinta < _FILL_RALO * (bx1 - bx) * (by1 - by)):
            continue                                      # resto de reglas curvas (página alabeada)
        dentro = [p for p in flojas if _frac_en(p.caja, caja) >= 0.5
                  or _interseccion(p.caja, caja) / max(1.0, _area(p.caja)) >= 0.3]
        if dentro:
            # letras de logotipo (baja confianza) o rótulo sucio: solo vale con masa propia
            # fuera de las palabras y sin ser, casi entero, una palabra
            residual = int((masa_total[by:by1, bx:bx1] > 0).sum())
            if residual < _RESIDUAL_MIN * max(1, tinta):
                continue
            if _cubierta_por_palabras(caja, [p for p in palabras
                                             if _frac_en(p.caja, caja) >= 0.3]) >= 0.5:
                continue
            if ((by1 - by) <= 1.5 * max(p.caja[3] - p.caja[1] for p in dentro)
                    or (bx1 - bx) >= 7.0 * (by1 - by)):
                continue                                  # del tamaño de una palabra o tira de texto
        salida.append(_Cand(caja, "tinta"))
    return salida


# ------------------------------------------------------------------ trazos en tablas

def _centro_dentro(caja, region) -> bool:
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def trazos_en_region(imagen, palabras: list[Palabra], region, *, norm=None, reglas=None) -> list[tuple]:
    """Cajas de trazos de tinta propia (firmas, rúbricas, manuscrito) dentro de ``region``.

    Tinta oscura (no el relleno gris de una celda) fuera de las reglas y de las palabras firmes, agrupada;
    solo vale un grupo bastante más alto que una línea de texto (``_TRAZO_ALTO_MIN``): un rótulo borroso
    mide como una línea y no es trazo. Es la fuente común de ``figuras_de_pagina`` (la figura) y de
    ``tablas_doc`` (las palabras basura que el trazo hizo leer al OCR no entran en las celdas).
    """
    import cv2

    if imagen is None:
        return []
    firmes = [p for p in palabras if p.confianza >= _CONF_TEXTO_FIRME and _centro_dentro(p.caja, region)]
    if not firmes:
        return []
    alto, ancho = imagen.shape[:2]
    x0, y0 = max(0, int(region[0])), max(0, int(region[1]))
    x1, y1 = min(ancho, int(region[2])), min(alto, int(region[3]))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return []
    if norm is None:
        norm = _gris_normalizado(imagen)
    if reglas is None:
        reglas = _mascara_reglas(norm, max(alto, ancho))
    oscura = ((norm[y0:y1, x0:x1] < _OSCURO_RASGO).astype(np.uint8) * 255)
    oscura[reglas[y0:y1, x0:x1] > 0] = 0
    alto_texto = float(np.median([p.caja[3] - p.caja[1] for p in firmes]))
    # texto leído con menos firmeza pero del tamaño de una línea (borroso, subrayado) es texto, no trazo;
    # la basura de una firma sale con cajas grandes o con confianza muy baja
    normales = [p for p in palabras if _CONF_TRAZO_MIN <= p.confianza < _CONF_TEXTO_FIRME
                and _centro_dentro(p.caja, region) and (p.caja[3] - p.caja[1]) <= _TRAZO_ALTO_MIN * 0.9 * alto_texto]
    _borrar_cajas(oscura, [(p.caja[0] - x0, p.caja[1] - y0, p.caja[2] - x0, p.caja[3] - y0)
                           for p in firmes + normales])
    oscura = cv2.medianBlur(oscura, 3)
    k = max(9, int(max(alto, ancho) * _UNION_FRAC)) | 1
    unida = cv2.dilate(oscura, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, et, stats, _ = cv2.connectedComponentsWithStats(unida, 8)
    salida = []
    for i in range(1, n):
        sub = (oscura > 0) & (et == i)
        pts = cv2.findNonZero(sub.astype(np.uint8))
        if pts is None:
            continue
        bx, by, bw, bh = cv2.boundingRect(pts)
        if (bh < _TRAZO_ALTO_MIN * alto_texto or bw < _TRAZO_ALTO_MIN * alto_texto
                or int(sub.sum()) < alto * ancho * _MASA_MIN_FRAC
                or max(bw, bh) > _ASPECTO_MAX * min(bw, bh)):
            continue
        if _fraccion_lineal(oscura, (bx, by, bx + bw, by + bh)) > _LINEAL_MAX:
            continue
        salida.append((float(bx + x0), float(by + y0), float(bx + bw + x0), float(by + bh + y0)))
    return salida


def _texto_firme_dentro(caja, palabras: list[Palabra]) -> int:
    return sum(1 for p in palabras if p.confianza >= _CONF_TEXTO_FIRME and _frac_en(p.caja, caja) >= 0.5)


# ------------------------------------------------------------------ layout

def _regiones_layout_todas(imagen, modelos_dir, perfil) -> list:
    """Todas las regiones del modelo de layout (cualquier clase; vacío si el modelo no está)."""
    try:
        import legereocr.tablas as mod_tablas

        ext = mod_tablas._extractor(modelos_dir, perfil)
        return list(ext._detector.regiones(imagen, _CONF_LAYOUT_MIN))
    except Exception as exc:                       # noqa: BLE001
        _log.warning("figuras_doc: sin layout (%s: %s)", type(exc).__name__, exc)
        return []


def _regiones_layout(imagen, modelos_dir, perfil) -> list:
    """Regiones crudas de figura del modelo de layout (vacío si el modelo no está)."""
    return [r for r in _regiones_layout_todas(imagen, modelos_dir, perfil) if r.clase in _CLASES_FIGURA]


def _cands_layout(regiones, masa_total: np.ndarray, palabras: list[Palabra],
                  alto: int, ancho: int) -> list[_Cand]:
    """Grupos de masa gráfica (sin palabras) cuyo centro cae en una región de figura del layout.

    El layout da el permiso (un logo con texto no se descarta por sus palabras); la caja sale de
    la masa, no del marco de la región, y una región de texto (muchas palabras, poca masa) o un
    marco fino sin relleno (rótulo) no aporta nada.
    """
    permitidas = []
    for r in sorted(regiones, key=lambda r: -r.confianza):
        x0, y0 = max(0, int(r.caja[0])), max(0, int(r.caja[1]))
        x1, y1 = min(ancho, int(r.caja[2])), min(alto, int(r.caja[3]))
        area = (x1 - x0) * (y1 - y0)
        if area <= 0 or area >= 0.6 * alto * ancho:
            continue
        masa = int((masa_total[y0:y1, x0:x1] > 0).sum())
        n_pal = sum(1 for p in palabras if _frac_en(p.caja, r.caja) >= 0.5)
        if n_pal > _MAX_PALABRAS_LAYOUT and masa < _RESIDUAL_LAYOUT_AREA * area:
            continue
        permitidas.append(r)
    salida: list[_Cand] = []
    for caja, _tinta in _agrupar(masa_total, alto, ancho):
        if _fraccion_lineal(masa_total, caja) > _LINEAL_MAX:
            continue
        cx, cy = (caja[0] + caja[2]) / 2.0, (caja[1] + caja[3]) / 2.0
        for r in permitidas:
            if r.caja[0] <= cx <= r.caja[2] and r.caja[1] <= cy <= r.caja[3]:
                salida.append(_Cand(caja, "layout", r.clase, r.confianza))
                break
    return salida


def _compuerta(nombre: str) -> bool:
    return os.environ.get(nombre, "").strip().lower() not in ("0", "false", "no", "off")


def _parrafos_activo() -> bool:
    """``LEGERE_FIGURA_ENTERA_PARRAFOS=0`` apaga el recorte de párrafos del borde de la figura entera."""
    return _compuerta("LEGERE_FIGURA_ENTERA_PARRAFOS")


def _rejilla_activa() -> bool:
    """``LEGERE_FIGURA_ENTERA_REJILLA=0`` apaga la compuerta de rejilla (tabla) de la figura entera."""
    return _compuerta("LEGERE_FIGURA_ENTERA_REJILLA")


def _borde_activo() -> bool:
    """``LEGERE_FIGURA_ENTERA_BORDE=0`` apaga el recorte del texto firme alejado de lo gráfico."""
    return _compuerta("LEGERE_FIGURA_ENTERA_BORDE")


def _texto_activo() -> bool:
    """``LEGERE_FIGURA_ENTERA_TEXTO=0`` apaga la compuerta de tinta-de-texto de la figura entera."""
    return _compuerta("LEGERE_FIGURA_ENTERA_TEXTO")


def _tabla_activa() -> bool:
    """``LEGERE_FIGURA_ENTERA_TABLA=0`` apaga la compuerta de tabla de la figura entera (texto tabular, region ``table``)."""
    return _compuerta("LEGERE_FIGURA_ENTERA_TABLA")


def _reglas_activo() -> bool:
    """``LEGERE_FIGURA_ENTERA_REGLAS=0`` apaga la compuerta de rejilla de reglas (tabla de formulario con celdas vacias)."""
    return _compuerta("LEGERE_FIGURA_ENTERA_REGLAS")


def _membrete_activo() -> bool:
    """``LEGERE_FIGURA_ENTERA_MEMBRETE=1`` enciende la salida del texto firme junto al logo (membrete) del recorte.
    Apagada por defecto: medida a 1 altura de palabra saca tambien los rotulos de los ejes de un grafico."""
    return _entorno.booleano("LEGERE_FIGURA_ENTERA_MEMBRETE", False)


def _cortes_activo() -> bool:
    """``LEGERE_FIGURA_ENTERA_CORTES=0`` apaga el barrido final de renglones cortados por el borde de la figura entera."""
    return _compuerta("LEGERE_FIGURA_ENTERA_CORTES")


def _pies_activo() -> bool:
    """``LEGERE_FIGURA_ENTERA_PIES=0`` apaga la salida del pie de figura del recorte."""
    return _compuerta("LEGERE_FIGURA_ENTERA_PIES")


def figura_entera_activa() -> bool:
    """``LEGERE_FIGURA_ENTERA``: ``0`` la apaga, ``1`` la enciende; sin variable manda ``_ENTERA_DEFECTO``."""
    v = os.environ.get("LEGERE_FIGURA_ENTERA", "").strip().lower()
    if v in ("0", "false", "no", "off"):
        return False
    if v in ("1", "true", "si", "on"):
        return True
    return _ENTERA_DEFECTO


def _es_prosa(region_caja, palabras_dentro: list[Palabra], ink_fuera_frac: float) -> bool:
    """¿La región de «figura» del layout es en realidad texto (párrafo mal etiquetado)?"""
    area = max(1.0, _area(region_caja))
    cubierto = sum(_interseccion(p.caja, region_caja) for p in palabras_dentro) / area
    if cubierto > _ENTERA_PAL_AREA_MAX or ink_fuera_frac < _ENTERA_MASA_FUERA_MIN:
        return True
    ancho = max(1.0, region_caja[2] - region_caja[0])
    filas: list[list[Palabra]] = []
    for p in sorted(palabras_dentro, key=lambda p: (p.caja[1] + p.caja[3]) / 2):
        cy, alto = (p.caja[1] + p.caja[3]) / 2, p.caja[3] - p.caja[1]
        if filas and abs((filas[-1][-1].caja[1] + filas[-1][-1].caja[3]) / 2 - cy) <= 0.5 * alto:
            filas[-1].append(p)
        else:
            filas.append([p])
    def _prosa(f):     # renglón largo y DENSO: un rótulo de interfaz o una fila de leyendas tiene huecos grandes
        span = max(p.caja[2] for p in f) - min(p.caja[0] for p in f)
        return (len(f) >= _ENTERA_RENGLON_LARGO and span >= 0.5 * ancho
                and sum(p.caja[2] - p.caja[0] for p in f) >= _ENTERA_DENSIDAD_MIN * span)
    largos = sum(1 for f in filas if _prosa(f))
    return largos > _ENTERA_RENGLONES_MAX


def _pagina_de_columnas(todas, alto: int, ancho: int) -> bool:
    """Página de periódico o revista: varias columnas angostas de texto confiable. Una figura entera en línea
    dentro de una banda de columnas empuja el resto a otra página en Word; ahí se deja el camino de siempre."""
    n = sum(1 for q in todas if q.clase in ("text", "paragraph_title", "abstract", "content")
            and (q.caja[2] - q.caja[0]) < 0.4 * ancho
            and (q.caja[3] - q.caja[1]) > 0.10 * alto)
    return n >= _ENTERA_COLUMNAS_MIN


def _filas_de_palabras(palabras: list[Palabra]) -> list[list[Palabra]]:
    """Renglones visuales (centro vertical dentro de media altura), de arriba abajo."""
    filas: list[list[Palabra]] = []
    for p in sorted(palabras, key=lambda p: (p.caja[1] + p.caja[3]) / 2):
        cy, alto = (p.caja[1] + p.caja[3]) / 2, p.caja[3] - p.caja[1]
        if filas:
            ult = filas[-1]
            if abs(sum((q.caja[1] + q.caja[3]) / 2 for q in ult) / len(ult) - cy) <= 0.5 * alto:
                ult.append(p)
                continue
        filas.append([p])
    return filas


def _caja_de(ps) -> tuple[float, float, float, float]:
    return (min(p.caja[0] for p in ps), min(p.caja[1] for p in ps),
            max(p.caja[2] for p in ps), max(p.caja[3] for p in ps))


def _apilados(f1: list[Palabra], f2: list[Palabra]) -> bool:
    """Dos renglones consecutivos de un mismo párrafo: se solapan en x y el hueco vertical es de un interlineado."""
    a, b = _caja_de(f1), _caja_de(f2)
    alto = max(1.0, min(a[3] - a[1], b[3] - b[1]))
    ox = min(a[2], b[2]) - max(a[0], b[0])
    alineados = abs(a[0] - b[0]) <= _PARRAFO_ALINEA * alto or abs(a[2] - b[2]) <= _PARRAFO_ALINEA * alto
    return (alineados and ox >= 0.5 * min(a[2] - a[0], b[2] - b[0])
            and (b[1] - a[3]) <= _PARRAFO_HUECO_MAX * alto)


def _tramos_de_renglon(palabras: list[Palabra]) -> list[list[Palabra]]:
    """Renglones visuales partidos donde hay un hueco muy ancho (texto de una portada junto a un párrafo)."""
    tramos: list[list[Palabra]] = []
    for fila in _filas_de_palabras(palabras):
        fila = sorted(fila, key=lambda p: p.caja[0])
        alto = float(np.median([p.caja[3] - p.caja[1] for p in fila]))
        actual = [fila[0]]
        for p in fila[1:]:
            if p.caja[0] - max(q.caja[2] for q in actual) > _PARRAFO_HUECO_X * alto:
                tramos.append(actual)
                actual = []
            actual.append(p)
        tramos.append(actual)
    return tramos


def _bloques_de_parrafo(palabras: list[Palabra]) -> list[tuple[float, float, float, float]]:
    """Cajas de los párrafos de texto corrido: >= ``_PARRAFO_RENGLONES_MIN`` renglones apilados, cada uno largo
    (>= ``_PARRAFO_PALABRAS_MIN`` palabras de confianza alta), denso (sin huecos grandes) y con el mismo borde. Un
    rótulo de gráfico o una leyenda tienen huecos o pocas palabras y no cuentan."""
    tramos = []
    for t in _tramos_de_renglon([p for p in palabras if p.confianza >= _PARRAFO_CONF_MIN]):
        c = _caja_de(t)
        if (len(t) >= _PARRAFO_PALABRAS_MIN
                and sum(p.caja[2] - p.caja[0] for p in t) >= _PARRAFO_DENSIDAD_MIN * max(1.0, c[2] - c[0])):
            tramos.append(t)
    n = len(tramos)
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i in range(n):
        for j in range(n):
            if i != j and _caja_de(tramos[j])[1] > _caja_de(tramos[i])[1] and _apilados(tramos[i], tramos[j]):
                padre[raiz(i)] = raiz(j)
    grupos: dict[int, list[int]] = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(i)
    return [_caja_de([p for i in g for p in tramos[i]]) for g in grupos.values() if len(g) >= _PARRAFO_RENGLONES_MIN]


def _tinta_en(norm: np.ndarray, caja, excluir=()) -> bool:
    """¿Hay masa gráfica en ``caja`` (sin contar las cajas de ``excluir``)?"""
    h, w = norm.shape
    x0, y0 = max(0, int(caja[0])), max(0, int(caja[1]))
    x1, y1 = min(w, int(np.ceil(caja[2]))), min(h, int(np.ceil(caja[3])))
    if x1 <= x0 or y1 <= y0:
        return False
    sub = norm[y0:y1, x0:x1] < _BLANCO_MASA
    for e in excluir:
        a, b = max(0, int(e[0]) - x0), max(0, int(e[1]) - y0)
        c, d = min(x1 - x0, int(np.ceil(e[2])) - x0), min(y1 - y0, int(np.ceil(e[3])) - y0)
        if c > a and d > b:
            sub[b:d, a:c] = False
    return int(sub.sum()) >= _PARRAFO_TINTA_MIN


def _bloques_en_region(reg, todas, palabras: list[Palabra]) -> list[tuple[float, float, float, float]]:
    """Párrafos que tocan la región: los de las regiones de texto del layout que la solapan (cada una agrupa sus
    propias palabras, así dos columnas no se funden) y los de las palabras que caen DENTRO de la región."""
    grupos = [[p for p in palabras if _centro_dentro(p.caja, reg)]]
    for q in todas:
        if q.clase in _CLASES_PARRAFO and q.confianza >= _ENTERA_CONF_TEXTO and _interseccion(q.caja, reg) > 0:
            grupos.append([p for p in palabras if _centro_dentro(p.caja, q.caja)])
    bloques: list[tuple] = []
    for g in grupos:
        for B in _bloques_de_parrafo(g):
            if _interseccion(B, reg) > 0 and not any(_frac_en(B, b) >= 0.7 or _frac_en(b, B) >= 0.7 for b in bloques):
                bloques.append(B)
    return bloques


def _trocear_por_parrafos(reg, todas, palabras: list[Palabra], norm: np.ndarray) -> list[tuple]:
    """Regiones de la figura SIN sus párrafos. Un párrafo en el borde de la región (nada gráfico encima o debajo
    de él) sale de la figura: la región se parte en lo que queda a su izquierda, a su derecha, encima y debajo.
    Un párrafo en MEDIO (gráficos por ambos lados) no se parte: la región no sale entera (lista vacía)."""
    firmes = [p.caja for p in palabras if p.confianza >= _PARRAFO_CONF_MIN]
    piezas = [tuple(reg)]
    for B in _bloques_en_region(reg, todas, palabras):
        nuevas = []
        for r in piezas:
            if _interseccion(B, r) <= 0:
                nuevas.append(r)
                continue
            g = _PARRAFO_MARGEN
            enc = (max(r[0], B[0] - g), max(r[1], B[1] - g), min(r[2], B[2] + g), min(r[3], B[3] + g))
            arriba = (enc[0], r[1], enc[2], enc[1])
            abajo = (enc[0], enc[3], enc[2], r[3])
            if _tinta_en(norm, arriba, firmes) and _tinta_en(norm, abajo, firmes):
                return []                                   # párrafo en medio de la figura
            nuevas += [(r[0], r[1], enc[0], r[3]), (enc[2], r[1], r[2], r[3]), arriba, abajo]
        piezas = [q for q in nuevas if q[2] - q[0] > 8 and q[3] - q[1] > 8]
    return piezas


def _fraccion_tinta_de_texto(tinta: np.ndarray, x0: int, y0: int, palabras: list[Palabra]) -> float:
    """Fracción de la tinta de la región que cae bajo palabras de confianza alta (texto leído)."""
    total = int(tinta.sum())
    if total == 0:
        return 0.0
    bajo = np.zeros(tinta.shape, bool)
    for p in palabras:
        if p.confianza < _TEXTO_TINTA_CONF:
            continue
        a, b = max(0, int(p.caja[0]) - x0), max(0, int(p.caja[1]) - y0)
        c, d = min(tinta.shape[1], int(np.ceil(p.caja[2])) - x0), min(tinta.shape[0], int(np.ceil(p.caja[3])) - y0)
        if c > a and d > b:
            bajo[b:d, a:c] = True
    return float((tinta & bajo).sum()) / total


def _hay_rejilla_de_tabla(palabras: list[Palabra], reg) -> bool:
    """Texto confiable alineado en filas Y columnas (con o sin reglas): es una tabla, no un gráfico con rótulos.
    Usa la misma rejilla por alineación del nivel 3 (``tablas.alineacion``)."""
    from legereocr.tablas.alineacion import _filas_visuales, _grupos_de_fila, rejilla_por_alineacion
    from legereocr.tablas.cruce import PalabraEnTabla
    from legereocr.tablas.verificacion import _alto_mediano

    pt = [PalabraEnTabla(p.texto, tuple(p.caja), p.confianza, 0) for p in palabras
          if p.confianza >= _REJILLA_CONF_MIN and p.texto.strip()]
    if len(pt) < _REJILLA_PALABRAS_MIN:
        return False
    rj = rejilla_por_alineacion(pt, tuple(reg))
    if rj is None or rj.n_filas < _REJILLA_FILAS_MIN or rj.n_columnas < _REJILLA_COLS_MIN:
        return False
    alto = _alto_mediano(pt)
    filas = _filas_visuales(pt, alto)
    grupos = [len(_grupos_de_fila(f, alto)) for f in filas]
    moda = max(set(grupos), key=grupos.count)
    cubierto = sum(len(f) for f, n in zip(filas, grupos) if n == moda) / len(pt)
    return cubierto >= _REJILLA_COBERTURA_MIN


_NUMERICO = re.compile(r"^[\d.,%$()\-/:+]+$")


def _hay_tabla_en_figura(reg, todas, dentro, norm_reg) -> bool:
    """Novena vuelta: la figura entera NO se traga una tabla. Indicios: una region ``table`` del layout (de cualquier
    confianza) sobre la figura, renglones consecutivos de >= 3 grupos de palabras (texto tabular), mayoria de tokens
    numericos y reglas de rejilla parciales."""
    fiables = [p for p in dentro if p.confianza >= _TABLA_CONF_PAL and p.texto.strip()]
    if len(fiables) < _TABLA_PAL_MIN:
        return False
    from legereocr.tablas.alineacion import _filas_visuales, _grupos_de_fila
    from legereocr.tablas.cruce import PalabraEnTabla
    from legereocr.tablas.verificacion import _alto_mediano

    pt = [PalabraEnTabla(p.texto, tuple(p.caja), p.confianza, 0) for p in fiables]
    alto = _alto_mediano(pt)
    filas = sorted(_filas_visuales(pt, alto), key=lambda f: sum((p.caja[1] + p.caja[3]) / 2 for p in f) / len(f))
    tab = [len(_grupos_de_fila(f, _TABLA_HUECO * alto)) >= _TABLA_GRUPOS for f in filas]
    racha = cur = 0
    for t in tab:
        cur = cur + 1 if t else 0
        racha = max(racha, cur)
    n_tab = sum(tab)
    num = sum(1 for p in fiables if _NUMERICO.match(p.texto.strip())) / len(fiables)
    layout = any(q.clase == "table" and q.confianza >= _TABLA_CONF_LAYOUT
                 and (_frac_en(q.caja, reg) >= 0.5 or _frac_en(reg, q.caja) >= 0.6) for q in todas)
    if layout and (n_tab >= _TABLA_FILAS_CON_LAYOUT or num >= _TABLA_NUM_FRAC):
        return True
    if racha >= _TABLA_RACHA:
        return True
    return n_tab >= _TABLA_FILAS_REGLAS and _hay_reglas_parciales(norm_reg)


def _hay_reglas_parciales(norm_reg) -> bool:
    """Reglas largas (rotas por el escaneo) en ambos sentidos: marco de tabla aunque ``_hay_rejilla_de_reglas`` no cierre."""
    import cv2

    alto, ancho = norm_reg.shape[:2]
    if min(alto, ancho) < 40:
        return False
    h, v = _reglas_hv(norm_reg, max(40, int(0.20 * ancho)), max(40, int(0.12 * alto)))
    nh = cv2.connectedComponents(_bandas_h(h))[0] - 1
    nv = cv2.connectedComponents(_bandas_v(v))[0] - 1
    return nh >= 2 and nv >= 2


def _reglas_hv(norm: np.ndarray, largo_h: int, largo_v: int) -> tuple[np.ndarray, np.ndarray]:
    """Mascaras de reglas horizontales y verticales (misma morfologia que ``_mascara_reglas``)."""
    import cv2

    _, tinta = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    salida = []
    for eje, largo in (("h", largo_h), ("v", largo_v)):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (largo, 1) if eje == "h" else (1, largo))
        g = max(3, int(_REGLAS_PUENTE_FRAC * largo / _REGLAS_LARGO_FRAC))      # une los puntos de una regla punteada
        puente = cv2.getStructuringElement(cv2.MORPH_RECT, (g, 1) if eje == "h" else (1, g))
        morf = cv2.morphologyEx(cv2.morphologyEx(tinta, cv2.MORPH_CLOSE, puente), cv2.MORPH_OPEN, kernel)
        n, et, st, _ = cv2.connectedComponentsWithStats(morf, 8)
        m = np.zeros_like(morf)
        m[_por_etiqueta(et, st[:, cv2.CC_STAT_HEIGHT if eje == "h" else cv2.CC_STAT_WIDTH] <= _REGLA_GROSOR_MAX)] = 255
        salida.append(m)
    return salida[0], salida[1]


def _hay_rejilla_de_reglas(norm_reg: np.ndarray) -> bool:
    """Reglas horizontales y verticales que forman una rejilla (>= 3 filas, >= 2 columnas) aunque las celdas esten
    vacias: una lista de chequeo o un formulario, no un grafico. Las reglas cubren >= 40 % del lado de la region."""
    import cv2

    alto, ancho = norm_reg.shape[:2]
    if min(alto, ancho) < 40:
        return False
    h, v = _reglas_hv(norm_reg, max(40, int(_REGLAS_LARGO_FRAC * ancho)), max(40, int(_REGLAS_LARGO_FRAC * alto)))
    nh = cv2.connectedComponents(_bandas_h(h))[0] - 1
    nv = cv2.connectedComponents(_bandas_v(v))[0] - 1
    if nh < _REGLAS_H_MIN or nv < _REGLAS_V_MIN:
        return False
    cruces = cv2.dilate(h, np.ones((5, 5), np.uint8)) & cv2.dilate(v, np.ones((5, 5), np.uint8))
    return cv2.connectedComponents(cruces)[0] - 1 >= _REGLAS_CRUCES_MIN


def _bandas_h(h: np.ndarray) -> np.ndarray:
    """Une las filas de pixeles de una misma regla gruesa o partida (hueco vertical <= 3 px)."""
    import cv2

    return cv2.dilate(h, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))


def _bandas_v(v: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.dilate(v, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))


def _palabras_de_pie(propias: list[Palabra], tinta: np.ndarray, x0: int, y0: int, reg) -> list[Palabra]:
    """H3: renglones del borde inferior de la figura que son un pie: empiezan por Figure/Fig./Figura/Tabla/... o son un
    renglon corto, centrado y firme bajo lo grafico. Si el primero lo es, todo lo que queda debajo (pie de varios
    renglones) tambien."""
    import cv2

    firmes = [p for p in propias if p.confianza >= _PIE_CONF]
    if not firmes:
        return []
    libre = tinta.astype(np.uint8)
    for p in propias:
        a, b = max(0, int(p.caja[0]) - x0), max(0, int(p.caja[1]) - y0)
        c, d = min(libre.shape[1], int(np.ceil(p.caja[2])) - x0), min(libre.shape[0], int(np.ceil(p.caja[3])) - y0)
        if c > a and d > b:
            libre[b:d, a:c] = 0
    n, _, st, _ = cv2.connectedComponentsWithStats(libre, connectivity=8)
    ys = [st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] for i in range(1, n)
          if st[i, cv2.CC_STAT_AREA] >= _BORDE_AREA_MIN * libre.size * 8]
    fondo_grafico = (y0 + max(ys)) if ys else None      # borde inferior de lo grafico (sin palabras)
    if fondo_grafico is None:
        return []
    filas = _filas_de_palabras(propias)
    abajo = [f for f in filas if (min(p.caja[1] for p in f) + max(p.caja[3] for p in f)) / 2 >= fondo_grafico - 2]
    if not abajo or any(p.confianza < _PIE_CONF for f in abajo for p in f):
        return []
    primera = sorted(abajo[0], key=lambda p: p.caja[0])
    texto = " ".join(p.texto for p in primera)
    alto_p = float(np.median([p.caja[3] - p.caja[1] for p in propias]))
    empieza = bool(_PIE_INICIO.match(texto.strip()))
    cj = _caja_de(primera)
    ancho_reg = reg[2] - reg[0]
    centrado = (abs((cj[0] + cj[2]) / 2 - (reg[0] + reg[2]) / 2) <= _PIE_CENTRO_FRAC * ancho_reg
                and (cj[2] - cj[0]) <= _PIE_ANCHO_MAX * ancho_reg
                and (cj[1] - fondo_grafico) >= _PIE_HUECO_MIN * alto_p and len(abajo) <= 2)
    if not (empieza or (_PIE_CENTRADO and centrado)):
        return []
    return [p for f in abajo for p in f]


# ------------------------------------------------------------------ guarda de cruce parcial (5.a vuelta)
_CRUCE_CONF = 0.85              # renglón firme: palabras con al menos esta confianza
_CRUCE_CHARS = 3                # y al menos tantos caracteres
_CRUCE_MIN, _CRUCE_MAX = 0.05, 0.95   # fracción de su núcleo dentro de la caja: entre ambas, el renglón está CORTADO
_CRUCE_MARGEN = 3               # px (más 10 % de la altura del renglón) que separan del borde nuevo al renglón que se deja fuera
_CRUCE_AREA_MAX = 0.35          # fracción del área que puede perder el recorte; más, se abandona
_CRUCE_TINTA_MIN = 0.85         # fracción de la tinta gráfica que debe conservar el recorte (6.a vuelta: 0.85; con 0.50 se llevaba media figura)
_CRUCE_EXT_MAX = 0.05           # una palabra casi toda dentro se incluye entera si eso suma menos de esta fracción del área
_CRUCE_VUELTAS = 12
# D3-1 (auditoría delta 3): rectángulos distintos que la búsqueda de cortes visita por figura. Cada uno cuesta un barrido de los
# renglones firmes de la página y, con n palabras cruzando el borde de arriba y n el de abajo a alturas distintas, los
# rectángulos son ~n² (n = 160 con 3000 palabras más: 71 s por figura). En 73 páginas de OmniDocBench el máximo fue 5. Agotado,
# la figura se abandona (sale como con ``LEGERE_FIGURA_ENTERA=0``, igual que cuando ningún corte basta).
_CRUCE_NODOS_MAX = 500
_CRUCE_ROTULO_ALTURAS = 0.0      # H3: un rótulo corto que asoma menos de tantas alturas de letra es de la figura (0 = apagado)
_CRUCE_DIVIDIR = False           # si ningún corte basta, partir la figura en piezas sin renglones cortados
_FIRMA_AREA_MAX = 1.0           # una figura de color firma/sello solo es la firma tragada si cabe en esta fracción de la entera
_CRUCE_ROTULO_ANCHO = 8.0       # y mide a lo sumo tantas alturas de ancho
_CRUCE_CORTE_UNO = True          # 8.a vuelta: ademas del corte que saca todos los renglones, el de cada uno por separado (el menos costoso)
_CRUCE_UNO_AREA = 0.03          # el corte de un solo renglon quita a lo sumo esta fraccion del area (un renglon que asoma por el borde)
_CRUCE_ABSORBER = True           # 8.a vuelta: un RÓTULO (renglón corto que no es de un párrafo) cortado por el borde se ABSORBE
_ROT_FRAC_COL = 1.0 / 3.0        # rótulo: su lado largo mide a lo sumo esta fracción del ancho de columna
_ROT_AREA_MAX = 1.25             # la caja crece como mucho a esta fracción de su área original al absorber
_ROT_TINTA_MIN = 1.0             # tinta gráfica en el anillo junto al rótulo, en px por px de su largo
_ROT_HUECO = 1.5                 # un vecino de párrafo está a menos de tantas alturas de renglón, arriba o abajo
_ROT_ALINEA = 3.0                # ... con el mismo borde izquierdo o derecho (en alturas)


def _cruce_modo() -> str:
    """``LEGERE_FIGURA_ENTERA_CRUCE``: ``recortar`` (defecto) quita de la figura entera el borde que corta un renglón firme;
    ``abandonar`` suelta la figura (sale como con ``LEGERE_FIGURA_ENTERA=0``); ``0`` apaga la guarda."""
    v = os.environ.get("LEGERE_FIGURA_ENTERA_CRUCE", "").strip().lower()
    return v if v in ("0", "abandonar", "recortar") else "recortar"


def _firmas_modo() -> str:
    """``LEGERE_FIGURA_ENTERA_FIRMAS``: ``fuerte`` (defecto) suelta la figura entera que se traga una firma o un sello con prueba
    firme (tinta de color, trazo suelto o región ``seal`` del layout); ``siempre`` también con la forma de la tinta (un
    manómetro circular cuenta como sello); ``cruce`` como ``siempre`` pero solo si cruza un renglón firme; ``0`` no distingue
    firmas. La firma soltada sale como pedazo, como con la figura entera apagada."""
    v = os.environ.get("LEGERE_FIGURA_ENTERA_FIRMAS", "").strip().lower()
    return v if v in ("0", "siempre", "cruce", "fuerte") else "fuerte"


def _nucleo(caja):
    """Caja de una palabra o renglón sin el relleno que le deja el OCR: 20 % del lado angosto en el sentido que cruza el
    texto (arriba y abajo en un renglón horizontal, a los lados en uno vertical) y 10 % en el otro."""
    ancho, alto = caja[2] - caja[0], caja[3] - caja[1]
    s = min(ancho, alto)
    dx, dy = (0.1 * s, 0.2 * s) if ancho >= alto else (0.2 * s, 0.1 * s)
    return (caja[0] + dx, caja[1] + dy, caja[2] - dx, caja[3] - dy)


def _es_firme(p: Palabra) -> bool:
    return p.confianza >= _CRUCE_CONF and len(p.texto.strip()) >= _CRUCE_CHARS and p.caja[2] > p.caja[0] and p.caja[3] > p.caja[1]


def _renglones_firmes(palabras: list[Palabra], lineas=None) -> list[tuple]:
    """``(núcleo, centros)`` de las palabras firmes y de los renglones que las contienen. Un renglón es una línea del OCR
    (``lineas``; sin ella, un tramo visual de ``_tramos_de_renglon``), así que el vertical que el OCR parte en tiras de pocos
    px sigue siendo un solo renglón."""
    firmes = [p for p in palabras if _es_firme(p)]
    if not firmes:
        return []
    out = [(_nucleo(p.caja), []) for p in firmes]
    if lineas is not None:
        grupos = [[p for p in (ln.palabras or []) if p.texto.strip() and _es_firme(p)] for ln in lineas]
    else:
        grupos = _tramos_de_renglon(firmes)
    for g in grupos:
        if len(g) > 1:             # los centros de sus palabras: parte dentro y parte fuera de la caja es un renglón cortado
            out.append((_nucleo(_caja_de(g)), [((p.caja[0] + p.caja[2]) / 2, (p.caja[1] + p.caja[3]) / 2) for p in g]))
    return [(c, ctr) for c, ctr in out if c[2] > c[0] and c[3] > c[1]]


def _cruces(caja, nucleos) -> list[tuple]:
    """Núcleos cortados por ``caja``: entre el 5 % y el 95 % dentro, o con palabras de su renglón a ambos lados del borde."""
    cr = []
    for n, centros in nucleos:
        if _CRUCE_MIN < _frac_en(n, caja) < _CRUCE_MAX:
            cr.append(n)
        elif centros and 0 < sum(1 for cx, cy in centros if caja[0] <= cx <= caja[2] and caja[1] <= cy <= caja[3]) < len(centros):
            cr.append(n)
    return cr


def _grupos_de_renglon(palabras: list[Palabra], lineas=None) -> list[list[Palabra]]:
    if lineas is not None:
        g = [[p for p in (ln.palabras or []) if p.texto.strip() and _es_firme(p)] for ln in lineas]
    else:
        g = _tramos_de_renglon([p for p in palabras if _es_firme(p)])
    return [x for x in g if x]


def _rotulos_de(palabras: list[Palabra], lineas, ancho_pagina: float) -> set:
    """Núcleos (de palabra y de renglón) de los RÓTULOS: renglones firmes cortos (lado largo a lo sumo
    ``_ROT_FRAC_COL`` del ancho de columna, que son los renglones largos de prosa) que no pertenecen a un párrafo: sin otro
    renglón de ancho parecido justo arriba o abajo con la misma sangría. Un renglón vertical se mide girado."""
    grupos = _grupos_de_renglon(palabras, lineas)
    if not grupos:
        return set()
    cajas = [_caja_de(g) for g in grupos]
    largos = sorted(c[2] - c[0] for c, g in zip(cajas, grupos) if len(g) >= _ENTERA_RENGLON_LARGO)
    col = largos[len(largos) // 2] if len(largos) >= 3 else 0.4 * ancho_pagina
    out = set()
    for i, (g, c) in enumerate(zip(grupos, cajas)):
        w, h = c[2] - c[0], c[3] - c[1]
        vert = h > 1.5 * w
        largo, grueso = (h, w) if vert else (w, h)
        if grueso <= 0 or largo > _ROT_FRAC_COL * col:
            continue
        par = False
        for j, o in enumerate(cajas):
            if j == i:
                continue
            ow, oh = o[2] - o[0], o[3] - o[1]
            ol, og = (oh, ow) if vert else (ow, oh)
            if not (0.5 * largo <= ol <= 2.0 * largo):
                continue
            a0, a1, b0, b1 = (c[1], c[3], c[0], c[2]) if vert else (c[0], c[2], c[1], c[3])
            oa0, oa1, ob0, ob1 = (o[1], o[3], o[0], o[2]) if vert else (o[0], o[2], o[1], o[3])
            hueco = max(ob0 - b1, b0 - ob1)                       # vertical (en el eje del grosor); <0 = se pisan
            if 0 <= hueco < _ROT_HUECO * grueso and (abs(oa0 - a0) <= _ROT_ALINEA * grueso or abs(oa1 - a1) <= _ROT_ALINEA * grueso):
                par = True
                break
        if par:
            continue
        for p in g:
            out.add(_nucleo(p.caja))
        out.add(_nucleo(c))
    return out


def _incluir_rotulo(cur, cr, area0: float):
    """Un rótulo corto (eje, «Lorentzian», cifras) que asoma de la figura menos de ``_CRUCE_ROTULO_ALTURAS`` alturas de
    letra es parte del gráfico: se ensancha la caja para llevárselo entero. ``None`` si no hay ninguno."""
    if _CRUCE_ROTULO_ALTURAS <= 0:
        return None
    for t in cr:
        alto, ancho = t[3] - t[1], t[2] - t[0]
        if alto <= 0 or _frac_en(t, cur) < 0.5 or ancho > _CRUCE_ROTULO_ANCHO * alto:
            continue
        ext = _union(cur, t)
        sale = max(cur[0] - ext[0], cur[1] - ext[1], ext[2] - cur[2], ext[3] - cur[3])
        if sale < _CRUCE_ROTULO_ALTURAS * alto:
            return ext
    return None


def _cortes_de(cur, cr):
    """Los cuatro cortes de ``cur`` que dejan fuera TODOS los núcleos cruzados ``cr`` (borde izquierdo al derecho de
    ellos, derecho al izquierdo, superior al inferior, inferior al superior)."""
    m = [_CRUCE_MARGEN + 0.1 * min(t[2] - t[0], t[3] - t[1]) for t in cr]
    ops = [(max(t[2] + k for t, k in zip(cr, m)), cur[1], cur[2], cur[3]),
           (cur[0], cur[1], min(t[0] - k for t, k in zip(cr, m)), cur[3]),
           (cur[0], max(t[3] + k for t, k in zip(cr, m)), cur[2], cur[3]),
           (cur[0], cur[1], cur[2], min(t[1] - k for t, k in zip(cr, m)))]
    return [o for o in ops if o[2] - o[0] > 0 and o[3] - o[1] > 0 and _area(o) < _area(cur)]


def _recortar_piezas(caja, nucleos, tinta, x0: int, y0: int, dividir: bool = True, rotulos=None):
    """Deja la figura sin renglones firmes cortados. Prueba los cuatro cortes que sacan TODOS los renglones cruzados (y los
    cortes en cadena si el corte deja otros a medias) y elige el que conserva más tinta gráfica (la de fuera de las cajas de
    texto cruzado): una leyenda a la izquierda se resuelve con un corte vertical. ``None`` si el mejor pierde más del
    ``_CRUCE_AREA_MAX`` del área o más de la fracción ``1 - _CRUCE_TINTA_MIN`` de la tinta gráfica (la figura se abandona)."""
    area0 = _area(caja)
    cr0 = _cruces(caja, nucleos)
    ink = np.array(tinta, dtype=bool, copy=True)
    for n in cr0:                                             # el texto cruzado no cuenta como tinta gráfica
        a, b = max(0, int(n[0]) - x0), max(0, int(n[1]) - y0)
        c, d = min(ink.shape[1], int(np.ceil(n[2])) - x0), min(ink.shape[0], int(np.ceil(n[3])) - y0)
        if c > a and d > b:
            ink[b:d, a:c] = False
    tinta0 = int(ink.sum())
    if tinta0 <= 0:
        return None
    # integral de la tinta: la tinta de cualquier caja en O(1)
    integral = np.pad(ink.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def retenida(cj) -> int:
        a, b = max(0, int(cj[0]) - x0), max(0, int(cj[1]) - y0)
        c, d = min(ink.shape[1], int(np.ceil(cj[2])) - x0), min(ink.shape[0], int(np.ceil(cj[3])) - y0)
        if c <= a or d <= b:
            return 0
        return int(integral[d, c] - integral[b, c] - integral[d, a] + integral[b, a])

    def _tinta_junto(t) -> bool:
        """Hay tinta gráfica pegada al rótulo (un eje, una escala, una curva): un renglón suelto en el vacío (encabezado,
        número de página) no es de la figura."""
        g = max(1.0, min(t[2] - t[0], t[3] - t[1]))
        ring = retenida((t[0] - 2.5 * g, t[1] - 2.5 * g, t[2] + 2.5 * g, t[3] + 2.5 * g))             - retenida((t[0] - 0.5 * g, t[1] - 0.5 * g, t[2] + 0.5 * g, t[3] + 0.5 * g))
        return ring >= _ROT_TINTA_MIN * max(t[2] - t[0], t[3] - t[1])

    def buscar(rect, limite_area: bool):
        finales, vistos = [], set()
        pila = [(tuple(float(v) for v in rect), 0)]
        while pila:
            cur, prof = pila.pop()
            k = tuple(round(v, 1) for v in cur)
            if k in vistos or prof > 6:
                continue
            if len(vistos) >= _CRUCE_NODOS_MAX:
                _log.info("figuras_doc: guarda de cruce sin presupuesto (%d rectángulos): la figura entera se abandona", len(vistos))
                return None, -1
            vistos.add(k)
            cr = _cruces(cur, nucleos)
            if not cr:
                finales.append(cur)
                continue
            ext = None
            if rotulos:
                rr = [t for t in cr if t in rotulos and _tinta_junto(t)]
                if rr:
                    e3 = cur
                    for t in rr:
                        e3 = _union(e3, t)
                    if _area(e3) <= _ROT_AREA_MAX * area0 and e3 != tuple(cur):
                        pila.append((e3, prof + 1))
                        continue
            ext = _incluir_rotulo(cur, cr, area0)
            if ext is None:                                   # la palabra asoma unos px por el borde: se incluye entera
                t = max(cr, key=_area)
                e2 = _union(cur, t)
                if _frac_en(t, cur) >= 0.5 and _area(e2) - _area(cur) <= _CRUCE_EXT_MAX * area0:
                    ext = e2
            if ext is not None:
                pila.append((ext, prof + 1))
                continue
            for o in _cortes_de(cur, cr):
                pila.append((o, prof + 1))
            if _CRUCE_CORTE_UNO and len(cr) > 1:             # un renglón arriba y otro abajo: cada uno se corta por su lado
                for t in cr:
                    uno = [o for o in _cortes_de(cur, [t]) if o[0] == cur[0] and o[2] == cur[2]       # solo arriba o abajo
                           and _area(cur) - _area(o) <= _CRUCE_UNO_AREA * area0]                     # y un recorte de borde
                    if uno:
                        pila.append((max(uno, key=_area), prof + 1))
        mejor, mejor_tinta = None, -1
        for cj in finales:
            if limite_area and _area(cj) < (1.0 - _CRUCE_AREA_MAX) * area0:
                continue
            r = retenida(cj)
            if r > mejor_tinta:
                mejor, mejor_tinta = cj, r
        return mejor, mejor_tinta

    def apretar(cur, caja_ref):
        a, b = max(0, int(cur[0]) - x0), max(0, int(cur[1]) - y0)
        c, d = min(tinta.shape[1], int(np.ceil(cur[2])) - x0), min(tinta.shape[0], int(np.ceil(cur[3])) - y0)
        if c <= a or d <= b:
            return None
        sub = tinta[b:d, a:c]
        if not sub.any():
            return None
        ys, xs = np.nonzero(sub)
        ink_c = (x0 + a + xs.min(), y0 + b + ys.min(), x0 + a + xs.max() + 1, y0 + b + ys.max() + 1)
        # solo se aprietan al borde de la tinta los lados que el recorte metió hacia adentro
        return (max(cur[0], ink_c[0]) if cur[0] > caja_ref[0] else cur[0], max(cur[1], ink_c[1]) if cur[1] > caja_ref[1] else cur[1],
                min(cur[2], ink_c[2]) if cur[2] < caja_ref[2] else cur[2], min(cur[3], ink_c[3]) if cur[3] < caja_ref[3] else cur[3])

    mejor, mejor_tinta = buscar(caja, True)
    if mejor is not None and mejor_tinta >= _CRUCE_TINTA_MIN * tinta0:
        c1 = apretar(mejor, caja)
        return [c1] if c1 is not None else None
    if not (dividir and _CRUCE_DIVIDIR and mejor is not None):
        return None
    # el corte pierde demasiado: la figura se parte en la parte buena y en lo que sobra, cada una sin renglones cortados
    x_a, y_a, x_b, y_b = caja
    restos = [(x_a, y_a, mejor[0], y_b), (mejor[2], y_a, x_b, y_b), (mejor[0], y_a, mejor[2], mejor[1]),
              (mejor[0], mejor[3], mejor[2], y_b)]
    piezas, total = [(mejor, mejor_tinta)], mejor_tinta
    for rz in restos:
        if rz[2] - rz[0] < 8 or rz[3] - rz[1] < 8 or retenida(rz) < 0.01 * tinta0:
            continue
        m2, t2 = buscar(rz, False)
        if m2 is not None and t2 >= 0.01 * tinta0:
            piezas.append((m2, t2))
            total += t2
    if len(piezas) < 2 or total < _CRUCE_TINTA_MIN * tinta0:
        return None
    out = [apretar(c, caja) for c, _ in piezas]
    return [c for c in out if c is not None] or None


def _recortar_cruces(caja, nucleos, tinta, x0: int, y0: int):
    """La caja recortada (una sola) o ``None``; ver ``_recortar_piezas``."""
    r = _recortar_piezas(caja, nucleos, tinta, x0, y0, dividir=False)
    return r[0] if r else None


_GRAFICO_ANIDADAS = 3            # 8.a vuelta: curvas cerradas anidadas (contorno-hueco-contorno) en la tinta de color: mapa de contornos
_FIRMA_NO_GRAFICO = True         # (medido: ejes largos y rotulos numericos NO distinguen: una firma gruesa y un anillo tambien los dan)


def _anidadas_de(fig) -> int:
    """Profundidad máxima de curvas cerradas anidadas (contorno dentro de hueco dentro de contorno) de la tinta de color de
    ``fig`` (PNG con alfa). Un trazo de firma no pasa de 2; un mapa de contornos da 3 o más."""
    import cv2

    datos = getattr(fig, "png", None)
    if not datos:
        return 0
    png = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_UNCHANGED)
    if png is None or png.ndim != 3 or png.shape[2] < 4:
        return 0
    m = (png[:, :, 3] > 64).astype(np.uint8)
    cont, jer = cv2.findContours(m, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if jer is None or len(cont) < 3:
        return 0
    jer = jer[0]
    prof = 0
    for i in range(len(cont)):
        d, j = 0, i
        while jer[j][3] >= 0:
            j = jer[j][3]
            d += 1
        prof = max(prof, d + 1)
    return prof


def _es_grafico_de_color(fig, palabras: list[Palabra] | None = None) -> bool:
    return _anidadas_de(fig) >= _GRAFICO_ANIDADAS


def _traga_firma(e: _Cand, cands: list[_Cand], imagen, palabras: list[Palabra], de_color=(), fuerte: bool = False) -> bool:
    """¿Los pedazos que la figura entera se traga incluyen una firma o un sello (clasificación de ``_clase``; las figuras de
    tinta de color ya vienen clasificadas)?"""
    alto, ancho = imagen.shape[:2]
    if any(f.clase in ("firma", "sello") and _centro_dentro(f.caja, e.caja) and _area(f.caja) <= _FIRMA_AREA_MAX * _area(e.caja)
           and not (_FIRMA_NO_GRAFICO and _es_grafico_de_color(f, palabras))
           for f in de_color):
        return True
    for c in cands:
        if c.origen == "entera" or not (_frac_en(c.caja, e.caja) >= 0.5 or _centro_dentro(c.caja, e.caja)):
            continue
        if c.origen == "traza" or c.clase_layout == "seal":
            return True
        if fuerte:
            continue
        x0, y0 = max(0, int(c.caja[0])), max(0, int(c.caja[1]))
        x1, y1 = min(ancho, int(np.ceil(c.caja[2]))), min(alto, int(np.ceil(c.caja[3])))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        recorte = _blanquear(imagen[y0:y1, x0:x1], _papel_alrededor(imagen, (float(x0), float(y0), float(x1), float(y1))))
        n_pal = sum(1 for p in palabras if _frac_en(p.caja, c.caja) >= 0.5)
        if _clase(c, recorte, alto, ancho, n_pal) in ("firma", "sello"):
            return True
    return False


_CORTE_MIN, _CORTE_MAX = 0.02, 0.98   # decima vuelta: fraccion del nucleo estricto de un renglon/palabra dentro de la caja: entre ambas, CORTADO
_CORTE_CONF = 0.2                      # y solo cuentan palabras leidas con al menos esta confianza (y 2 caracteres)
_CORTE_CRECE_MAX = 0.25                # la caja puede crecer a lo sumo esta fraccion de su area para contener un renglon cortado
_CORTE_VUELTAS = 8


def _nucleo_estricto(caja):
    """Nucleo de un renglon/palabra para decidir si el borde lo corta: solo 3 % del lado angosto de margen por todos los lados
    (vuelta 11: antes 20 % a lo alto/ancho de las palabras angostas, y un digito cortado por 5 px pasaba)."""
    s = min(caja[2] - caja[0], caja[3] - caja[1])
    d = 0.03 * s
    return (caja[0] + d, caja[1] + d, caja[2] - d, caja[3] - d)


def _cajas_de_texto_cortables(palabras: list[Palabra], lineas=None) -> list[tuple]:
    """Cajas de palabras y de renglones leidos cuyo borde no debe cruzar la figura. Vuelta 11: cuentan tambien las de confianza
    baja (>= ``_CORTE_CONF``) y las de un caracter, y los renglones de UNA palabra: el verificador cuenta como cortado cualquier
    renglon del OCR con tinta a medias."""
    ok = lambda p: (p.confianza >= _CORTE_CONF and len(p.texto.strip()) >= 1 and p.caja[2] > p.caja[0] and p.caja[3] > p.caja[1])
    out = [tuple(p.caja) for p in palabras if ok(p)]
    for ln in lineas or []:
        ps = [p for p in (ln.palabras or []) if ok(p)]
        if len(ps) > 1:
            out.append(_caja_de(ps))
    return out


def _sin_cortes(caja, cajas_texto: list[tuple], ancho: int, alto: int):
    """Decima vuelta: NINGUN renglon ni palabra leida queda cortado por el borde de la figura entera. Lo que cae dentro en
    >= 50 % se contiene (la caja crece, si eso suma menos de ``_CORTE_CRECE_MAX`` de su area); lo demas se deja fuera (la caja se
    encoge por el lado que menos area pierde). ``None`` si no se logra sin perder mas del ``_CRUCE_AREA_MAX`` (se abandona la figura)."""
    area0 = _area(caja)
    cur = tuple(float(v) for v in caja)
    for _ in range(_CORTE_VUELTAS):
        cortes = [(c, _frac_en(_nucleo_estricto(c), cur)) for c in cajas_texto
                  if _CORTE_MIN < _frac_en(_nucleo_estricto(c), cur) < _CORTE_MAX]
        if not cortes:
            return cur
        c, fr = max(cortes, key=lambda t: abs(t[1] - 0.5) * -1)          # el mas a medias primero
        if fr >= 0.5:
            nueva = _union(cur, c)
            nueva = (max(0.0, nueva[0]), max(0.0, nueva[1]), min(float(ancho), nueva[2]), min(float(alto), nueva[3]))
            if _area(nueva) - _area(cur) <= _CORTE_CRECE_MAX * area0:
                cur = nueva
                continue
        n = _nucleo_estricto(c)
        opciones = [(cur[0], cur[1], cur[2], n[1] - 1.0), (cur[0], n[3] + 1.0, cur[2], cur[3]),
                    (cur[0], cur[1], n[0] - 1.0, cur[3]), (n[2] + 1.0, cur[1], cur[2], cur[3])]
        opciones = [o for o in opciones if o[2] - o[0] > 8 and o[3] - o[1] > 8 and _interseccion(o, n) <= 0]
        if not opciones:
            return None
        cur = max(opciones, key=_area)
        if _area(cur) < (1.0 - _CRUCE_AREA_MAX) * area0:
            return None
    return None


def _guardar_cruces(enteras: list[_Cand], cands: list[_Cand], imagen, palabras: list[Palabra], lineas=None,
                    de_color=()) -> list[_Cand]:
    """Una figura entera que cruza A MEDIAS un renglón firme (parte dentro, parte fuera) deja palabras mutiladas: se recorta
    hasta dejar el renglón fuera o, si no se puede sin perder mucho, se suelta (sale como con la figura entera apagada)."""
    modo, firmas = _cruce_modo(), _firmas_modo()
    if modo == "0" or not enteras:
        return enteras
    nucleos = _renglones_firmes(palabras, lineas)
    rotulos = _rotulos_de(palabras, lineas, float(imagen.shape[1])) if _CRUCE_ABSORBER else None
    salida: list[_Cand] = []
    for e in enteras:
        cruza = bool(_cruces(e.caja, nucleos))
        if firmas != "0" and (cruza or firmas != "cruce") and _traga_firma(e, cands, imagen, palabras, de_color,
                                                                          firmas == "fuerte"):
            continue                                        # firmas y sellos no se recortan: van como pedazos
        if not cruza:
            salida.append(e)
            continue
        if modo == "abandonar" or e.tinta is None:
            continue
        piezas = _recortar_piezas(e.caja, nucleos, e.tinta[0], e.tinta[1], e.tinta[2], rotulos=rotulos)
        for nueva in piezas or []:
            if min(nueva[2] - nueva[0], nueva[3] - nueva[1]) >= _LADO_MIN_FRAC * max(imagen.shape[:2]):
                salida.append(_Cand(nueva, e.origen, e.clase_layout, e.conf, e.region, e.tinta))
    if modo == "0" or not _cortes_activo():
        return salida
    texto = _cajas_de_texto_cortables(palabras, lineas)
    final: list[_Cand] = []
    for e in salida:
        caja = _sin_cortes(e.caja, texto, int(imagen.shape[1]), int(imagen.shape[0]))
        if caja is None:
            continue                                         # no se puede sin cortar un renglon: la figura se suelta
        e.caja = caja
        final.append(e)
    return final


def _cands_figura_entera(todas, norm: np.ndarray, palabras: list[Palabra], cajas_excluir,
                         alto: int, ancho: int) -> list[_Cand]:
    """Una región ``chart``/``image`` del layout con masa gráfica clara sale ENTERA: la caja es la tinta de la región
    (con sus ejes, leyendas y números dentro), no los pedazos de masa sin palabras.

    Las palabras de dentro dejan de teclearse (van de texto alternativo). Los pies (``figure_title`` /
    ``chart_title``) y las palabras cuyo centro cae fuera quedan fuera del recorte y se siguen tecleando.
    Una región que es mayormente prosa (cajas de palabras, renglones largos, poca tinta propia) no cuenta, ni una
    que es una tabla (rejilla de texto) ni una cuya tinta es casi toda texto leído; los párrafos del borde salen
    de la figura (``_trocear_por_parrafos``).
    """
    pies = [r for r in todas if r.clase in _CLASES_PIE and r.confianza >= _CONF_LAYOUT_MIN]
    salida: list[_Cand] = []
    for r in sorted((r for r in todas if r.clase in _CLASES_ENTERA and r.confianza >= _CONF_ENTERA_MIN),
                    key=lambda r: -r.confianza):
        x0, y0 = max(0, int(r.caja[0])), max(0, int(r.caja[1]))
        x1, y1 = min(ancho, int(np.ceil(r.caja[2]))), min(alto, int(np.ceil(r.caja[3])))
        reg0 = (float(x0), float(y0), float(x1), float(y1))
        regiones = _trocear_por_parrafos(reg0, todas, palabras, norm) if _parrafos_activo() else [reg0]
        for reg in regiones:
            c = _evaluar_entera(r, reg, todas, norm, palabras, pies, cajas_excluir, alto, ancho, salida)
            if c is not None:
                salida.append(c)
    # una entera cuya caja cae casi toda dentro de otra (el layout parte una figura en regiones y trozos) sobra
    return [c for c in salida if not any(o is not c and _frac_en(c.caja, o.caja) >= 0.8
                                         and (_area(c.caja) < _area(o.caja) or id(o) < id(c))
                                         for o in salida)]


def _evaluar_entera(r, reg, todas, norm, palabras, pies, cajas_excluir, alto, ancho, salida) -> "_Cand | None":
    x0, y0 = max(0, int(reg[0])), max(0, int(reg[1]))
    x1, y1 = min(ancho, int(np.ceil(reg[2]))), min(alto, int(np.ceil(reg[3])))
    reg = (float(x0), float(y0), float(x1), float(y1))
    area = _area(reg)
    if area <= 0 or area >= 0.6 * alto * ancho or min(x1 - x0, y1 - y0) < _LADO_MIN_FRAC * max(alto, ancho):
        return None
    if any(_frac_en(reg, t) >= 0.6 or _frac_en(t, reg) >= 0.6 for t in cajas_excluir):
        return None
    if any(_interseccion(reg, c.caja) >= 0.5 * area for c in salida):
        return None
    if any(q.clase == "table" and q.confianza >= _ENTERA_CONF_TEXTO and _frac_en(reg, q.caja) >= 0.6
           for q in todas):
        return None                                       # el layout ve ahí una tabla (formulario): no es una figura
    textos = [q for q in todas if q.clase in _CLASES_TEXTO_ENTERA and q.confianza >= _ENTERA_CONF_TEXTO
              and _area(q.caja) < 0.9 * area and _frac_en(q.caja, reg) >= 0.7]
    dentro = [p for p in palabras if _centro_dentro(p.caja, reg)]
    en_texto = sum(1 for p in dentro if any(_centro_dentro(p.caja, q.caja) for q in textos))
    if len(textos) > _ENTERA_TEXTOS_MAX or en_texto > _ENTERA_TEXTO_FRAC_MAX * max(1, len(dentro)):
        return None                                       # página mixta (figuras + texto): no es UNA figura
    if _rejilla_activa() and _hay_rejilla_de_tabla(dentro, reg):
        return None                                       # texto en filas y columnas: tabla (ruta de tabla o de texto)
    if _reglas_activo() and _hay_rejilla_de_reglas(norm[y0:y1, x0:x1]):
        return None                                       # reglas en rejilla (formulario con celdas vacias): tabla
    if _tabla_activa() and _hay_tabla_en_figura(reg, todas, dentro, norm[y0:y1, x0:x1]):
        return None                                       # texto tabular o region de tabla: sale como texto, no como imagen
    fuera_pal = [p for p in palabras if not _centro_dentro(p.caja, reg)]
    ajenas = list(fuera_pal)
    for q in pies:                                        # el pie va tecleado debajo, en su orden
        if _frac_en(q.caja, reg) >= 0.5 and _area(q.caja) < 0.5 * area:
            ajenas += [p for p in palabras if _centro_dentro(p.caja, q.caja) and p not in ajenas]
    tinta = norm[y0:y1, x0:x1] < _BLANCO_MASA
    for p in ajenas:
        a, b = max(0, int(p.caja[0]) - x0), max(0, int(p.caja[1]) - y0)
        c, d = min(x1 - x0, int(np.ceil(p.caja[2])) - x0), min(y1 - y0, int(np.ceil(p.caja[3])) - y0)
        if c > a and d > b:
            tinta[b:d, a:c] = False
    if not tinta.any():
        return None
    propias = [p for p in palabras if p not in ajenas and _centro_dentro(p.caja, reg)]
    # una region cuya tinta es casi toda texto leido NO se rescata quitando palabras (pie, membrete): seguiria siendo
    # texto, y la compuerta de abajo ya no la veria con menos de 30 palabras
    es_texto = (_texto_activo() and len(propias) >= _TEXTO_TINTA_PAL_MIN
                and _fraccion_tinta_de_texto(tinta, x0, y0, propias) >= _TEXTO_TINTA_MAX)
    if _pies_activo() and propias and not es_texto:
        pie = _palabras_de_pie(propias, tinta, x0, y0, reg)
        if pie:                                            # el pie de figura se teclea debajo, fuera del recorte
            ajenas += pie
            for p in pie:
                a, b = max(0, int(p.caja[0]) - x0), max(0, int(p.caja[1]) - y0)
                c, d = min(x1 - x0, int(np.ceil(p.caja[2])) - x0), min(y1 - y0, int(np.ceil(p.caja[3])) - y0)
                if c > a and d > b:
                    tinta[b:d, a:c] = False
            propias = [p for p in propias if p not in pie]
            if not tinta.any():
                return None
    if (_borde_activo() or _membrete_activo()) and propias:
        # texto firme alejado de lo gráfico (encabezado, números de renglón, «-continued» que el layout metió en la
        # región): no es rótulo de la figura, queda tecleado fuera de ella
        import cv2

        gris = tinta.astype(np.uint8)
        for p in propias:                                  # con holgura: el borde suave de las letras no es gráfico
            h = p.caja[3] - p.caja[1]
            pad = max(2, int(0.3 * h))
            a, b = max(0, int(p.caja[0]) - pad - x0), max(0, int(p.caja[1]) - pad - y0)
            c, d = min(x1 - x0, int(np.ceil(p.caja[2])) + pad - x0), min(y1 - y0, int(np.ceil(p.caja[3])) + pad - y0)
            if c > a and d > b:
                gris[b:d, a:c] = 0
        n_c, et, st, _ = cv2.connectedComponentsWithStats(gris, connectivity=8)
        grandes = [i for i in range(1, n_c) if st[i, cv2.CC_STAT_AREA] >= _BORDE_AREA_MIN * alto * ancho]
        gris = np.isin(et, grandes)
        if gris.any():
            ys, xs = np.nonzero(gris)
            alto_med = float(np.median([p.caja[3] - p.caja[1] for p in propias]))
            def _marco(m):
                return (x0 + xs.min() - m, y0 + ys.min() - m, x0 + xs.max() + 1 + m, y0 + ys.max() + 1 + m)
            lejos = []
            if _borde_activo():
                marco = _marco(_BORDE_ALTURAS * alto_med)
                lejos = [p for p in propias if p.confianza >= _BORDE_CONF and not _centro_dentro(p.caja, marco)]
            if _membrete_activo() and not es_texto:        # texto al lado del logo (membrete): sale del recorte
                marco = _marco(_MEMBRETE_ALTURAS * alto_med)
                cerca = [p for p in propias if p.confianza >= _BORDE_CONF and not _centro_dentro(p.caja, marco)
                         and p not in lejos]
                if len(cerca) + len(lejos) >= _MEMBRETE_PALABRAS_MIN:
                    lejos = lejos + cerca
            if lejos:
                ajenas += lejos
                for p in lejos:
                    pad = max(2, int(0.3 * (p.caja[3] - p.caja[1])))
                    a, b = max(0, int(p.caja[0]) - pad - x0), max(0, int(p.caja[1]) - pad - y0)
                    c, d = min(x1 - x0, int(np.ceil(p.caja[2])) + pad - x0), min(y1 - y0, int(np.ceil(p.caja[3])) + pad - y0)
                    if c > a and d > b:
                        tinta[b:d, a:c] = False
                propias = [p for p in propias if p not in lejos]
                if not tinta.any():
                    return None
    if (_texto_activo() and len(propias) >= _TEXTO_TINTA_PAL_MIN
            and _fraccion_tinta_de_texto(tinta, x0, y0, propias) >= _TEXTO_TINTA_MAX):
        return None                                       # la tinta es casi toda texto leído: firmas, membretes, títulos
    sin_pal = tinta.copy()
    for p in propias:
        a, b = max(0, int(p.caja[0]) - x0), max(0, int(p.caja[1]) - y0)
        c, d = min(x1 - x0, int(np.ceil(p.caja[2])) - x0), min(y1 - y0, int(np.ceil(p.caja[3])) - y0)
        if c > a and d > b:
            sin_pal[b:d, a:c] = False
    if _es_prosa(reg, propias, float(sin_pal.sum()) / area):
        return None
    ys, xs = np.nonzero(tinta)
    caja = (float(x0 + xs.min()), float(y0 + ys.min()), float(x0 + xs.max() + 1), float(y0 + ys.max() + 1))
    return _Cand(caja, "entera", r.clase, r.confianza, reg, (tinta, x0, y0))


def _cands_layout_directas(regiones, norm: np.ndarray, reglas: np.ndarray, palabras: list[Palabra],
                           existentes: list[_Cand], cajas_excluir, alto: int, ancho: int) -> list[_Cand]:
    """Figuras que el layout marca y la masa sin palabras no ve.

    Un logo de una sola letra o sigla que el OCR lee con una caja que lo cubre entero (la masa «sin
    palabras» queda vacía) o un aro grueso que la limpieza de reglas desarma. La caja sale de la tinta
    cruda dentro de la región (sin reglas ni texto firme); una región con texto firme (dos palabras o
    más) es texto, y una dentro de una tabla se deja al flujo de celdas.
    """
    lado = max(alto, ancho)
    firmes = [p for p in palabras if p.confianza >= _CONF_TEXTO_FIRME]
    cruda = (norm < _BLANCO_MASA) & (reglas == 0)
    salida: list[_Cand] = []
    for r in sorted(regiones, key=lambda r: -r.confianza):
        if r.confianza < _CONF_LAYOUT_DIRECTA:
            continue
        x0, y0 = max(0, int(r.caja[0])), max(0, int(r.caja[1]))
        x1, y1 = min(ancho, int(r.caja[2])), min(alto, int(r.caja[3]))
        area = (x1 - x0) * (y1 - y0)
        if area <= 0 or area >= 0.25 * alto * ancho or min(x1 - x0, y1 - y0) < lado * _LADO_MIN_FRAC:
            continue
        if any(_frac_en(r.caja, t) >= 0.6 for t in cajas_excluir):
            continue
        if sum(1 for p in firmes if _frac_en(p.caja, r.caja) >= 0.5) >= 2:
            continue
        sub = cruda[y0:y1, x0:x1].copy()
        for p in firmes:
            if _frac_en(p.caja, r.caja) >= 0.5:
                a, b = max(0, int(p.caja[0]) - x0), max(0, int(p.caja[1]) - y0)
                sub[b:max(b, int(np.ceil(p.caja[3])) - y0), a:max(a, int(np.ceil(p.caja[2])) - x0)] = False
        ys, xs = np.nonzero(sub)
        if xs.size < alto * ancho * _MASA_MIN_FRAC:
            continue
        caja = (float(x0 + xs.min()), float(y0 + ys.min()), float(x0 + xs.max() + 1), float(y0 + ys.max() + 1))
        if (min(caja[2] - caja[0], caja[3] - caja[1]) < lado * _LADO_MIN_FRAC
                or max(caja[2] - caja[0], caja[3] - caja[1]) > _ASPECTO_MAX * min(caja[2] - caja[0], caja[3] - caja[1])):
            continue
        if any(_interseccion(caja, c.caja) >= 0.5 * _area(caja) for c in existentes + salida):
            continue
        salida.append(_Cand(caja, "layout_dir", r.clase, r.confianza))
    return salida


def _ajustar_a_tinta(caja, cruda: np.ndarray, reglas: np.ndarray | None = None):
    """Caja de la tinta cruda (sin abrir) que toca ``caja``, con huecos de ``_AJUSTE_PUENTE`` px puenteados.

    La apertura morfológica de la masa se come los marcos finos de un logo (aro exterior, filete) y
    la caja sale unos puntos más chica que la imagen original; aquí se recupera, con tope de una
    ``_UNION_FRAC`` de la página por lado.
    """
    import cv2

    alto, ancho = cruda.shape
    m = max(6, int(max(alto, ancho) * _UNION_FRAC))
    x0, y0, x1, y1 = (int(v) for v in caja)
    X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(ancho, x1 + m), min(alto, y1 + m)
    sub = (cruda[Y0:Y1, X0:X1] > 0).astype(np.uint8)
    if reglas is not None:
        # el filete exterior de un logo es una «regla» recta: vuelve si cabe entero junto a la figura
        # (una regla de tabla que pasa de largo sigue fuera)
        r = (reglas[Y0:Y1, X0:X1] > 0).astype(np.uint8)
        n_r, et_r, st_r, _ = cv2.connectedComponentsWithStats(r, connectivity=8)
        for i in range(1, n_r):
            x, y, w, h, _a = st_r[i]
            if x > 0 and y > 0 and x + w < X1 - X0 and y + h < Y1 - Y0:
                sub[et_r == i] = 1
    if not sub.any():
        return caja
    uni = cv2.dilate(sub, np.ones((_AJUSTE_PUENTE, _AJUSTE_PUENTE), np.uint8))
    n, et = cv2.connectedComponents(uni, connectivity=8)
    dentro = sub[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] > 0
    ids = np.unique(et[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0][dentro])
    ids = ids[ids > 0]
    if ids.size == 0:
        return caja
    ys, xs = np.nonzero((np.isin(et, ids)) & (sub > 0))
    nueva = (float(X0 + xs.min()), float(Y0 + ys.min()), float(X0 + xs.max() + 1), float(Y0 + ys.max() + 1))
    return (min(caja[0], nueva[0]), min(caja[1], nueva[1]), max(caja[2], nueva[2]), max(caja[3], nueva[3]))


# ------------------------------------------------------------------ combinar

def _con_rasgos(norm: np.ndarray, libre: np.ndarray, reglas: np.ndarray, caja) -> bool:
    """¿Hay tinta oscura propia (fuera de palabras y reglas)? Un relleno gris plano no es figura."""
    x0, y0, x1, y1 = (int(v) for v in caja)
    zona = (libre[y0:y1, x0:x1] > 0) & (reglas[y0:y1, x0:x1] == 0)
    if not zona.any():
        return False
    valores = norm[y0:y1, x0:x1][zona]
    return (float((valores < _OSCURO_RASGO).mean()) >= _RASGOS_MIN
            or float(valores.std()) >= _CONTRASTE_MIN)       # logo a color: tonos medios con contraste


def _fusionar(cands: list[_Cand]) -> list[_Cand]:
    """Une candidatos que se solapan (mismo logo visto por dos vías); conserva la clase del layout."""
    cands = sorted(cands, key=lambda c: -_area(c.caja))
    fuera: list[_Cand] = []
    for c in cands:
        for f in fuera:
            inter = _interseccion(c.caja, f.caja)
            if inter > 0 and inter / max(1.0, min(_area(c.caja), _area(f.caja))) >= 0.3:
                f.caja = _union(f.caja, c.caja)
                if c.clase_layout and not f.clase_layout:
                    f.clase_layout, f.conf = c.clase_layout, c.conf
                if c.origen == "traza":
                    f.origen = "traza"
                break
        else:
            fuera.append(_Cand(c.caja, c.origen, c.clase_layout, c.conf))
    return fuera


def _solape_x(palabra, caja) -> float:
    """Fracción del ancho de ``palabra`` que cae dentro del ancho de ``caja``."""
    return max(0.0, min(palabra[2], caja[2]) - max(palabra[0], caja[0])) / max(1.0, palabra[2] - palabra[0])


def _unir_por_palabra(cands: list[_Cand], palabras: list[Palabra]) -> list[_Cand]:
    """Dos candidatos alineados que una palabra firme cruza son UNA figura: las letras claras de un
    logo sobre fondo oscuro se borran de la masa y la parten en dos (la palabra quedaba duplicada:
    dentro de la imagen y como texto)."""
    firmes = [p for p in palabras if p.confianza >= _CONF_TEXTO_FIRME]
    cands = list(cands)
    unido = True
    while unido:
        unido = False
        for i, a in enumerate(cands):
            for b in cands[i + 1:]:
                solape_x = min(a.caja[2], b.caja[2]) - max(a.caja[0], b.caja[0])
                if solape_x < 0.8 * min(a.caja[2] - a.caja[0], b.caja[2] - b.caja[0]):
                    continue
                arriba, abajo = (a, b) if a.caja[1] <= b.caja[1] else (b, a)
                hueco = abajo.caja[1] - arriba.caja[3]
                if any(_solape_x(p.caja, arriba.caja) >= 0.5 and _solape_x(p.caja, abajo.caja) >= 0.5
                       and p.caja[1] <= abajo.caja[1] + 2 and p.caja[3] >= arriba.caja[3] - 2
                       and hueco <= 1.5 * (p.caja[3] - p.caja[1]) for p in firmes):
                    a.caja = _union(a.caja, b.caja)
                    if b.clase_layout and not a.clase_layout:
                        a.clase_layout, a.conf = b.clase_layout, b.conf
                    cands.remove(b)
                    unido = True
                    break
            if unido:
                break
    return cands


def _absorber_palabras(cand: _Cand, palabras: list[Palabra], cerca: float = 0.0) -> list[Palabra]:
    """Palabras que la figura tapa; la caja crece para cubrir las de baja confianza (letras del logo).

    Las de baja confianza pegadas a la caja (a menos de ``cerca`` px: letras del logotipo) entran
    enteras. El criterio se mide contra la caja ORIGINAL (sin cascada: una línea de texto cercana no arrastra
    a la siguiente) y el crecimiento por dimensión se acota a cinco veces la caja.
    """
    base = cand.caja
    caja = base
    for p in palabras:
        if cand.origen == "traza" and p.confianza >= _CONF_TEXTO_FIRME:
            continue                                  # un trazo nunca se traga el texto firme de la celda
        f = _frac_en(p.caja, base)
        minimo = _PARCIAL_MIN if p.confianza < _CONF_TEXTO_FIRME else _PARCIAL_FIRME
        junto = (p.confianza < _CONF_TEXTO_FIRME and f < 0.98 and _interseccion(
            p.caja, (base[0] - cerca, base[1] - cerca, base[2] + cerca, base[3] + cerca)) > 0)
        if junto or minimo <= f < 0.98:
            caja = _union(caja, p.caja)               # palabra cortada por el borde: entera o nada
    ancho_max, alto_max = 5.0 * (base[2] - base[0]), 5.0 * (base[3] - base[1])
    if cand.origen == "layout_dir":
        caja = base                                   # la caja sale de la tinta: la del OCR sobra
    if caja[2] - caja[0] <= ancho_max and caja[3] - caja[1] <= alto_max:
        cand.caja = caja
    tapadas = [p for p in palabras if _frac_en(p.caja, cand.caja) >= 0.5]
    return tapadas


def _absorber_y_ajustar(cand: _Cand, palabras: list[Palabra], cerca: float, cruda) -> list[Palabra]:
    """``_absorber_palabras`` y, con tinta cruda, la caja vuelve a la tinta: la caja de una palabra de
    logo (DBNet) sobra por los lados y no es parte de la figura."""
    previa = cand.caja
    tapadas = _absorber_palabras(cand, palabras, cerca)
    if cruda is not None and cand.origen in ("tinta", "layout") and cand.caja != previa:
        gx0, gy0, gx1, gy1 = (max(0, int(v)) for v in cand.caja)
        ys, xs = np.nonzero(cruda[gy0:gy1, gx0:gx1])
        if xs.size:
            tinta = (gx0 + xs.min(), gy0 + ys.min(), gx0 + xs.max() + 1, gy0 + ys.max() + 1)
            cand.caja = _union(previa, tuple(float(v) for v in tinta))
    return tapadas


# ------------------------------------------------------------------ recorte y clase

def _papel_alrededor(imagen, caja) -> np.ndarray:
    """Color (BGR) del papel en el anillo alrededor de ``caja`` (mediana de lo claro)."""
    alto, ancho = imagen.shape[:2]
    m = 40
    x0, y0 = max(0, int(caja[0]) - m), max(0, int(caja[1]) - m)
    x1, y1 = min(ancho, int(caja[2]) + m), min(alto, int(caja[3]) + m)
    zona = imagen[y0:y1, x0:x1].reshape(-1, imagen.shape[2] if imagen.ndim == 3 else 1)
    if imagen.ndim == 2:
        zona = zona.reshape(-1, 1)
    claro = zona.mean(axis=1) >= np.percentile(zona.mean(axis=1), 55)
    return np.maximum(np.median(zona[claro], axis=0), 120.0)


def _papel_en_anillo(imagen, caja) -> np.ndarray:
    """Color (BGR) del papel SOLO en el anillo de fuera de ``caja`` (la figura entera ya llena su caja: su interior
    no es papel). Sin anillo útil (figura a sangre) cae a ``_papel_alrededor``."""
    alto, ancho = imagen.shape[:2]
    m = 40
    x0, y0, x1, y1 = (int(caja[0]), int(caja[1]), int(np.ceil(caja[2])), int(np.ceil(caja[3])))
    X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(ancho, x1 + m), min(alto, y1 + m)
    zona = imagen[Y0:Y1, X0:X1].reshape(Y1 - Y0, X1 - X0, -1)
    fuera = np.ones(zona.shape[:2], bool)
    fuera[max(0, y0 - Y0):y1 - Y0, max(0, x0 - X0):x1 - X0] = False
    px = zona[fuera]
    if px.shape[0] < 200:
        return _papel_alrededor(imagen, caja)
    claro = px.mean(axis=1) >= np.percentile(px.mean(axis=1), 55)
    return np.maximum(np.median(px[claro], axis=0), 120.0)


def _blanquear(recorte: np.ndarray, papel: np.ndarray) -> np.ndarray:
    """Lleva el papel a blanco puro: divide por el color del papel y satura lo casi blanco."""
    r = recorte.astype(np.float32) * 255.0 / np.asarray(papel, dtype=np.float32)
    r = np.clip(r * (255.0 / 232.0), 0, 255)           # lo >= 232 queda en 255 exacto
    return r.astype(np.uint8)


def _papel_blanco(papel: np.ndarray) -> bool:
    """¿El papel medido es casi blanco (cualquier escaneo o PDF)? Una foto a sangre o un fondo de color no."""
    p = np.asarray(papel, dtype=np.float32).ravel()
    return bool(p.min() >= _PAPEL_BLANCO_MIN and float(p.max() - p.min()) <= _PAPEL_CROMA_MAX)


def _png(recorte_bgr: np.ndarray) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", recorte_bgr)
    if not ok:
        raise ValueError("no se pudo codificar el PNG")
    return buf.tobytes()


def _clase(cand: _Cand, recorte: np.ndarray, alto: int, ancho: int, n_palabras: int) -> str:
    """logo|foto|sello|firma|grafico a partir de la clase del layout y de la forma de la tinta."""
    import cv2

    if cand.origen == "traza":
        return "firma"
    x0, y0, x1, y1 = cand.caja
    w, h = x1 - x0, y1 - y0
    gris = recorte if recorte.ndim == 2 else cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    oscura = float((gris < 200).mean())
    medios = float(((gris >= 60) & (gris < 200)).mean())    # tonos medios: fotografía o relleno
    cl = cand.clase_layout
    if cl == "seal":
        return "sello"
    if cl == "chart":
        return "grafico"
    en_banda = y1 < 0.2 * alto or y0 > 0.85 * alto
    grande = w * h > 0.05 * alto * ancho
    if not cl:
        circular = 0.75 <= w / max(h, 1.0) <= 1.33 and w * h > 0
        if oscura < 0.30 and n_palabras == 0 and not en_banda and medios < 0.15:
            return "firma"                      # trazos finos sueltos fuera de banda de logos
        if circular and not en_banda and oscura > 0.04:
            return "sello"
        return "logo" if (en_banda or not grande) else "grafico"
    if grande and medios > 0.25:
        return "foto"
    if en_banda or not grande:
        return "logo"
    return "foto" if medios > 0.25 else "grafico"


# ------------------------------------------------------------------ fuente PDF nativa

def _objetos_imagen_pdf(fuente_pdf, ancho_px: int):
    """``[(caja_px, dpi_nativo)]`` de las imágenes embebidas de la página y los px/pt."""
    import pypdfium2.raw as raw

    from legereocr.ingesta.pdf import caja_visual, pagina_validada

    ruta, indice = fuente_pdf
    with pagina_validada(ruta, int(indice)) as pg:
        w_pt, h_pt = pg.get_size()
        esc = ancho_px / w_pt
        objs = []
        for o in pg.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE]):
            crudo = o.get_bounds()
            l, t, r, bajo = caja_visual(pg, *crudo)
            ancho_o = crudo[2] - crudo[0]       # ancho en el espacio del objeto (sin /Rotate)
            caja = (l * esc, t * esc, r * esc, bajo * esc)
            try:
                px = o.get_px_size()
            except Exception:                          # noqa: BLE001
                px = (0, 0)
            ancho_pt = max(ancho_o, 1e-3)
            dpi = (px[0] / ancho_pt * 72.0) if px and px[0] else 0.0
            objs.append((caja, dpi))
        return objs, esc, (w_pt, h_pt)


def _bitmap_a_bgr(bitmap) -> np.ndarray:
    """``PdfBitmap`` de pdfium → BGR uint8 contiguo (cierra el bitmap)."""
    import cv2

    try:
        arr = np.ascontiguousarray(bitmap.to_numpy())
        modo = bitmap.mode
    finally:
        bitmap.close()
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if modo == "BGR":
        return arr
    if modo == "BGRA" or modo == "BGRx":
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if modo == "RGB":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)


def _render_pdf(fuente_pdf, ancho_px: int) -> np.ndarray | None:
    """Página nativa renderizada a la escala de ``pagina.ancho`` (BGR)."""
    from legereocr import limites
    from legereocr.ingesta.pdf import _pixeles_imagenes, dibujar_anotaciones, pagina_validada

    ruta, indice = fuente_pdf
    with pagina_validada(ruta, int(indice)) as pg:
        w_pt, h_pt = pg.get_size()
        escala = ancho_px / w_pt
        limites.verificar_pixeles(int(ancho_px), int(h_pt * escala), origen="figuras_doc")
        limites.verificar_pixeles_pagina(_pixeles_imagenes(pg, (str(ruta), int(indice), None)),
                                         origen="figuras_doc")
        return _bitmap_a_bgr(pg.render(scale=escala, draw_annots=dibujar_anotaciones(ruta, int(indice))))


def _recorte_nitido(fuente_pdf, caja, esc_px_pt: float, dpi: float, alto_pt: float):
    """Recorte de ``caja`` (px de página) renderizado del PDF a resolución nativa, o None."""
    from legereocr import limites
    from legereocr.ingesta.pdf import _pixeles_imagenes, dibujar_anotaciones, pagina_validada

    ruta, indice = fuente_pdf
    x0, y0, x1, y1 = (v / esc_px_pt for v in caja)          # a puntos, origen arriba-izq
    dpi = min(max(dpi, 72.0), _DPI_NATIVO_MAX)
    escala = dpi / 72.0
    while (x1 - x0) * (y1 - y0) * escala * escala > _MAX_PX_RECORTE and escala > 1.0:
        escala *= 0.8
    with pagina_validada(ruta, int(indice)) as pg:
        w_pt, h_pt = pg.get_size()
        limites.verificar_pixeles_pagina(_pixeles_imagenes(pg, (str(ruta), int(indice), None)),
                                         origen="figuras_doc (recorte)")
        crop = (max(0.0, x0), max(0.0, h_pt - y1), max(0.0, w_pt - x1), max(0.0, y0))
        return _bitmap_a_bgr(pg.render(scale=escala, crop=crop,
                                       draw_annots=dibujar_anotaciones(ruta, int(indice))))


def _caja_de_tinta(recorte: np.ndarray, umbral: int = 235):
    """Caja (x0, y0, x1, y1) de lo no blanco de un recorte ya blanqueado, o None."""
    import cv2

    gris = recorte if recorte.ndim == 2 else cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    pts = cv2.findNonZero((gris < umbral).astype(np.uint8))
    if pts is None:
        return None
    x, y, w, h = cv2.boundingRect(pts)
    return x, y, x + w, y + h


# ------------------------------------------------------------------ API

# ------------------------------------------------------------------ tinta de color sobre texto

def _croma_img(imagen) -> np.ndarray:
    import cv2

    b = cv2.blur(imagen, (3, 3)).astype(np.int16)
    return (b.max(axis=2) - b.min(axis=2)).astype(np.int16)


def _grupos_de_matiz(imagen) -> np.ndarray:
    """Matiz agrupado en 0 (rojo, naranja, amarillo), 1 (verde), 2 (azul, violeta): cada tinta por separado."""
    import cv2

    h = cv2.cvtColor(cv2.blur(imagen, (3, 3)), cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.int16)   # 0..179
    g = np.zeros(h.shape, np.uint8)
    g[(h >= 35) & (h < 85)] = 1
    g[(h >= 85) & (h < 150)] = 2
    return g


def _figuras_de_color(imagen, palabras: list[Palabra], cajas_excluir) -> tuple[list["FiguraDoc"], np.ndarray]:
    """Sellos y firmas de tinta de color que pasan sobre texto: PNG con alfa (solo la tinta) y su máscara.

    El sello va por encima de la firma y del texto: la imagen no puede cubrirlos ni llevarlos pegados.
    Cada matiz es un objeto aparte (sello rojo y firma azul que se cruzan siguen siendo dos), la caja
    es la de la tinta y las palabras que la figura se lleva son solo las de tinta cromática (las
    letras del propio sello). Devuelve ``(figuras, máscara de los píxeles de color usados)``.
    """
    import cv2

    vacio = np.zeros(imagen.shape[:2], np.uint8)
    if imagen.ndim != 3 or not palabras:
        return [], vacio
    alto, ancho = imagen.shape[:2]
    lado = max(alto, ancho)
    croma = _croma_img(imagen)
    umbral = max(float(_CROMA_TINTA_MIN), float(np.median(croma)) + 22.0)
    tinta = croma >= umbral
    if int(tinta.sum()) < alto * ancho * _MASA_MIN_FRAC:
        return [], vacio
    grupos = _grupos_de_matiz(imagen)
    k = max(3, int(0.003 * lado)) | 1
    figuras: list[FiguraDoc] = []
    usada = vacio.copy()
    for g in range(3):
        m = (tinta & (grupos == g)).astype(np.uint8) * 255
        if not m.any():
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        unida = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        unida = cv2.dilate(unida, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, et, st, _ = cv2.connectedComponentsWithStats(unida, 8)
        piezas: list[tuple] = []
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            sub = (m[y:y + h, x:x + w] > 0) & (et[y:y + h, x:x + w] == i)
            ink = int(sub.sum())
            if (min(w, h) < lado * _LADO_MIN_FRAC or ink < alto * ancho * _MASA_MIN_FRAC
                    or max(w, h) > min(w, h) * _ASPECTO_MAX or w * h > _AREA_MAX_FRAC * alto * ancho
                    or ink > _RELLENO_COLOR_MAX * w * h):
                continue
            caja0 = (float(x), float(y), float(x + w), float(y + h))
            if not any(_interseccion(p.caja, caja0) >= _SOLAPE_TEXTO_COLOR * max(1.0, _area(p.caja))
                       and _fraccion_cromatica(imagen, croma, umbral, p.caja) < _CROMA_PALABRA
                       for p in palabras):
                continue          # no pasa sobre texto de tinta oscura (o las letras son el propio color): camino normal
            if any(_frac_en(caja0, t) >= 0.6 for t in cajas_excluir):
                continue
            ys, xs = np.nonzero(sub)
            piezas.append((float(x + xs.min()), float(y + ys.min()), float(x + xs.max() + 1),
                           float(y + ys.max() + 1)))
        piezas = _anidar(piezas)
        for c in piezas:
            fig = _armar_transparente(imagen, croma, umbral, c, palabras)
            if fig is not None:
                figuras.append(fig)
                a0, b0, a1, b1 = (int(v) for v in c)
                zona = (croma[b0:b1, a0:a1] >= umbral) & (grupos[b0:b1, a0:a1] == g)
                usada[b0:b1, a0:a1][zona] = 255
    return figuras, usada


def _anidar(cajas: list[tuple]) -> list[tuple]:
    """Une las cajas que están (casi) dentro de otra: los anillos de un mismo sello."""
    cajas = sorted(cajas, key=lambda c: -_area(c))
    fuera: list[tuple] = []
    for c in cajas:
        for k, f in enumerate(fuera):
            if _interseccion(c, f) >= 0.7 * _area(c):
                fuera[k] = _union(f, c)
                break
        else:
            fuera.append(c)
    return fuera


def _fraccion_cromatica(imagen, croma: np.ndarray, umbral: float, caja) -> float:
    """Fracción de la tinta oscura de ``caja`` que es de color (0 si casi no hay tinta)."""
    import cv2

    a, b, c, d = (max(0, int(v)) for v in caja)
    zona = imagen[b:d, a:c]
    if zona.size == 0:
        return 0.0
    osc = cv2.cvtColor(zona, cv2.COLOR_BGR2GRAY) < 200
    if int(osc.sum()) < 8:
        return 0.0
    return float((osc & (croma[b:d, a:c] >= umbral)).sum()) / float(osc.sum())


def _armar_transparente(imagen, croma: np.ndarray, umbral: float, caja, palabras: list[Palabra]):
    import cv2

    x0, y0, x1, y1 = (int(v) for v in caja)
    rec = imagen[y0:y1, x0:x1].astype(np.float32)
    cr = croma[y0:y1, x0:x1].astype(np.float32)
    fuerte = cr[cr >= umbral]
    if fuerte.size < 20:
        return None
    ref = max(float(np.percentile(fuerte, 85)), umbral)
    alfa = np.clip(cr / ref, 0.0, 1.0)
    alfa[cr < 0.5 * umbral] = 0.0
    a3 = np.maximum(alfa, 1e-3)[:, :, None]
    color = np.clip((rec - 255.0 * (1.0 - a3)) / a3, 0, 255)       # tinta sobre papel blanco -> tinta pura
    rgba = np.dstack([color, alfa * 255.0]).astype(np.uint8)
    ok, buf = cv2.imencode(".png", rgba)
    if not ok:
        return None
    w, h = x1 - x0, y1 - y0
    circular = 0.75 <= w / max(h, 1) <= 1.33
    propias = [p for p in palabras if _frac_en(p.caja, (x0, y0, x1, y1)) >= 0.8
               and _fraccion_cromatica(imagen, croma, umbral, p.caja) >= _CROMA_PALABRA]
    return FiguraDoc(caja=(float(x0), float(y0), float(x1), float(y1)), png=buf.tobytes(),
                     clase="sello" if circular else "firma", palabras=propias, transparente=True)


# ------------------------------------------------------------------ figuras de una página
def figuras_de_pagina(pagina, imagen, cajas_excluir, *, modelos_dir="modelos", perfil=None,
                      fuente_pdf=None, con_layout: bool = True, entera: bool | None = None,
                      cache_layout: dict | None = None) -> list[FiguraDoc]:
    """Figuras (logos, sellos, firmas, fotos, gráficos) de UNA página, en orden de lectura.

    ``imagen``: BGR corregida de la página (``None`` en páginas nativas: con ``fuente_pdf`` se
    renderiza a la escala de ``pagina.ancho``). ``cajas_excluir``: cajas de tablas (px de la
    imagen). ``fuente_pdf=(ruta, indice)``: recorte nítido desde el PDF cuando hay una imagen
    embebida que coincide. Nunca lanza por un fallo de una figura: la omite y lo registra.
    """
    cajas_excluir = [tuple(c) for c in (cajas_excluir or [])]
    if imagen is None and fuente_pdf is not None:
        try:
            imagen = _render_pdf(fuente_pdf, int(pagina.ancho))
        except Exception as exc:                        # noqa: BLE001
            _log.warning("figuras_doc: no se pudo renderizar el PDF (%s)", type(exc).__name__)
            imagen = None
    if imagen is None or getattr(imagen, "size", 0) == 0:
        return []
    alto, ancho = imagen.shape[:2]
    lado = max(alto, ancho)
    palabras = _palabras_de(pagina)

    def _previo():
        norm = _gris_normalizado(imagen)
        reglas = _mascara_reglas(norm, lado)
        de_color, usada = _figuras_de_color(imagen, palabras, cajas_excluir)
        masa = ((norm < _BLANCO_MASA).astype(np.uint8) * 255)
        masa[reglas > 0] = 0
        if de_color:
            import cv2
            masa[cv2.dilate(usada, np.ones((3, 3), np.uint8)) > 0] = 0     # la tinta de color ya es una figura aparte
        masa_total = masa.copy()                                   # sin ninguna palabra
        _borrar_cajas(masa_total, [p.caja for p in palabras])
        masa_total = _quitar_lineal(_abrir(masa_total))
        _borrar_cajas(masa, [p.caja for p in palabras if p.confianza >= _CONF_TEXTO_FIRME])
        cruda = masa.copy()                                        # sin abrir: para ajustar la caja a la tinta
        # las letras de baja confianza se conservan (logotipo) pero se limpia el ruido
        masa = _quitar_lineal(_abrir(masa))

        cands = _blobs_de_masa(masa, masa_total, reglas, palabras, alto, ancho)
        if con_layout and cache_layout is not None and "todas" in cache_layout:
            todas_layout = cache_layout["todas"]
        else:
            todas_layout = _regiones_layout_todas(imagen, modelos_dir, perfil) if con_layout else []
            if cache_layout is not None:
                cache_layout["todas"] = todas_layout
        # D3-2: una región con una coordenada NaN/inf (``int(nan)`` en ``_cands_layout``) tumbaba TODAS las figuras de la página
        todas_layout = [r for r in todas_layout if all(math.isfinite(float(v)) for v in r.caja)]
        regiones_layout = [r for r in todas_layout if r.clase in _CLASES_FIGURA]
        cands += _cands_layout(regiones_layout, masa_total, palabras, alto, ancho)
        # una «figura» dentro de una tabla que encierra texto firme es una celda gris, no una figura
        cands = [c for c in cands
                 if not (any(_frac_en(c.caja, t) >= 0.6 for t in cajas_excluir)
                         and _texto_firme_dentro(c.caja, palabras) >= _TEXTO_FIRME_EN_CELDA)]
        for t in cajas_excluir:                                   # firmas y trazos sobre las celdas
            for caja in trazos_en_region(imagen, palabras, t, norm=norm, reglas=reglas):
                cands.append(_Cand(caja, "traza"))
        regiones = regiones_layout
        cands = _fusionar(cands)
        cands += _cands_layout_directas(regiones, norm, reglas, palabras, cands, cajas_excluir, alto, ancho)
        if de_color:
            cands = [c for c in cands
                     if not any(_interseccion(c.caja, f.caja) >= 0.5 * _area(c.caja) for f in de_color)]
        libre = np.full((alto, ancho), 255, np.uint8)
        _borrar_cajas(libre, [p.caja for p in palabras])
        cands = [c for c in cands if c.origen in ("traza", "layout_dir") or _con_rasgos(norm, libre, reglas, c.caja)]
        cands = _unir_por_palabra(cands, palabras)

        for c in cands:                                           # las letras de un logo parten su masa en dos
            _absorber_y_ajustar(c, palabras, 0.006 * lado, cruda)       # candidatos: ya con ellas se ve que es uno
        cands = _fusionar(cands)
        return norm, reglas, cruda, de_color, cands, todas_layout

    norm, reglas, cruda, de_color, cands, todas_layout = _previo()
    con_entera = figura_entera_activa() if entera is None else bool(entera)
    enteras = _cands_figura_entera(todas_layout, norm, palabras, cajas_excluir, alto, ancho)         if todas_layout and con_entera and not _pagina_de_columnas(todas_layout, alto, ancho) else []
    if enteras:
        enteras = _guardar_cruces(enteras, cands, imagen, palabras, getattr(pagina, "lineas", None) or [], de_color)
    if enteras:       # la figura entera manda: sus pedazos (masa, trazos, objetos) ya no son figuras aparte
        cands = [c for c in cands if not any(
            _frac_en(c.caja, e.caja) >= 0.5 or _centro_dentro(c.caja, e.caja) for e in enteras)]
        cands += enteras
        de_color = [f for f in de_color if not any(_centro_dentro(f.caja, e.caja) for e in enteras)]

    objetos, esc_pdf = [], 0.0
    if fuente_pdf is not None:
        try:
            objetos, esc_pdf, (_w, alto_pt) = _objetos_imagen_pdf(fuente_pdf, int(pagina.ancho))
        except Exception as exc:                        # noqa: BLE001
            _log.warning("figuras_doc: sin objetos del PDF (%s)", type(exc).__name__)
            objetos = []
    # imágenes embebidas sin candidato (logo de poco contraste): se añaden tal cual
    # la imagen que ES la página (escaneo) o un adorno diminuto no sirven como fuente de figuras
    objetos = [(c, d) for c, d in objetos if _area(c) < 0.7 * alto * ancho
               and min(c[2] - c[0], c[3] - c[1]) >= lado * _LADO_MIN_FRAC]
    if objetos:
        for caja, dpi in objetos:
            if not any(_interseccion(caja, c.caja) / max(1.0, _area(c.caja)) >= 0.5
                       for c in cands):
                cands.append(_Cand(tuple(float(v) for v in caja), "pdf"))

    figuras: list[FiguraDoc] = []
    for cand in cands:
        try:
            fig = _armar_figura(cand, imagen, palabras, cajas_excluir, objetos, esc_pdf,
                                fuente_pdf, [c.caja for c in cands], reglas, cruda)
        except Exception as exc:                        # noqa: BLE001
            _log.warning("figuras_doc: figura omitida (%s: %s)", type(exc).__name__, exc)
            continue
        if fig is not None:
            figuras.append(fig)
    papel = _casco_papel(imagen, [p.caja for p in palabras])
    figuras = _quitar_no_figuras(figuras, palabras, norm, papel)
    figuras += _quitar_no_figuras(de_color, palabras, norm, papel)
    figuras.sort(key=lambda f: (f.caja[1], f.caja[0]))
    return figuras


_TEXTO_EN_TINTA_MAX = 0.80      # tinta oscura de la figura que cae bajo palabras OCR: más es texto, no figura
_TINTA_MIN_FIGURA = 0.002       # sin esta fracción de tinta oscura es un parche gris (sombra, celda)
_COBERTURA_PARCHE = 0.10        # un parche gris solo se quita si pasa sobre tanto texto
_COBERTURA_TRANSPARENTE = 0.30  # figura de color: fracción de su caja bajo palabras para ser texto
_TEXTO_EN_TINTA_TRANSP = 0.90
_CONF_TEXTO_LEGIBLE = _CONF_TEXTO_FIRME   # letra manuscrita mal leida (confianza baja) NO cuenta: la imagen conserva lo que el OCR no lee
_DENTRO_DEL_PAPEL_MIN = 0.5     # fracción de la caja sobre el papel; menos es fondo de la foto (mesa)
_PAPEL_PAGINA_MAX = 0.97        # papel que ocupa casi todo: escaneo, no foto sobre una mesa


_LUZ_PAPEL_MIN = 0.80       # la mesa clara queda por debajo de esta fraccion de la luz del papel
_CROMA_PAPEL_MAX = 22.0     # distancia (a*, b*) al color del papel; la mesa estirada por el desabombado queda mas lejos


def _papel_por_croma_activo() -> bool:
    """OPT-IN ``LEGERE_PAPEL_CROMA=1`` (color y luz del papel, y apertura contra brillos de la mesa; sin ella el papel
    se separa de la mesa solo por brillo)."""
    return _entorno.booleano("LEGERE_PAPEL_CROMA", False)


def _mascara_croma_papel(p: np.ndarray, cajas=None, f: float = 1.0) -> np.ndarray:
    """Pixeles (uint8 0/1) cuyo color (a*, b*) esta cerca del del papel, asi una mesa CLARA y saturada (madera, tela
    verde) que el brillo no separa del papel queda fuera. El color del papel sale de los pixeles claros DENTRO de las
    cajas del OCR (``cajas``, en px de la imagen; ``f`` = escala a ``p``): ahi hay papel seguro. Sin cajas, del centro."""
    import cv2

    if p.ndim != 3:
        return np.ones(p.shape[:2], np.uint8)
    lab = cv2.cvtColor(p, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    c = None
    if cajas:
        trozos = []
        for x0, y0, x1, y1 in cajas:
            a, b = max(0, int(x0 * f)), max(0, int(y0 * f))
            e, d = min(w, int(np.ceil(x1 * f))), min(h, int(np.ceil(y1 * f)))
            if e > a and d > b:
                trozos.append(lab[b:d, a:e].reshape(-1, 3))
        if trozos:
            c = np.concatenate(trozos)
    if c is None or len(c) < 50:
        c = lab[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)].reshape(-1, 3)
    claros = c[c[:, 0] >= np.percentile(c[:, 0], 60)]
    ref = np.median(claros[:, 1:], axis=0)
    d = np.linalg.norm(cv2.GaussianBlur(lab[:, :, 1:], (0, 0), 1.5) - ref, axis=2)
    claro = cv2.GaussianBlur(lab[:, :, 0], (0, 0), 1.5) >= _LUZ_PAPEL_MIN * float(np.median(claros[:, 0]))
    return ((d < _CROMA_PAPEL_MAX) & claro).astype(np.uint8)


def _casco_papel(imagen, cajas=None) -> tuple[np.ndarray, float] | None:
    """Casco convexo del papel en una foto (escala reducida) o ``None`` si el papel es toda la
    imagen (escaneo, PDF): lo que cae fuera del casco es mesa, borde o fondo y nunca es figura."""
    import cv2

    alto, ancho = imagen.shape[:2]
    f = 320.0 / max(alto, ancho)
    p = cv2.resize(imagen, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    v = (p.max(axis=2) if p.ndim == 3 else p).astype(np.float32)
    v = cv2.GaussianBlur(v, (0, 0), 1.5)
    t, _ = cv2.threshold(np.clip(v, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (v > t).astype(np.uint8)
    if _papel_por_croma_activo():
        m &= _mascara_croma_papel(p, cajas, f)
    if _papel_por_croma_activo():                         # los brillos finos de la mesa (hojas, hilos) no unen la mesa al papel
        ko = max(3, int(0.03 * max(p.shape[:2]))) | 1
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
    k = max(3, int(0.04 * max(p.shape[:2])) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return None
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    contornos, _h = cv2.findContours((lab == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    casco = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(casco, cv2.convexHull(max(contornos, key=cv2.contourArea)), 1)
    if float(casco.mean()) >= _PAPEL_PAGINA_MAX:
        return None
    return casco, f


def casco_papel(imagen, cajas=None):
    """Casco del papel de una foto (``None`` si el papel es toda la imagen). ``cajas``: cajas del OCR (px de la imagen)
    de donde se toma el color del papel. Ver ``caja_fuera_del_papel``."""
    return _casco_papel(imagen, cajas)


def caja_fuera_del_papel(caja, papel) -> bool:
    """``True`` si la caja (px de la imagen) cae en su mayoria fuera del papel (mesa, borde estirado por el
    desabombado). ``papel`` es lo que devuelve ``casco_papel``; con ``None`` nada queda fuera."""
    if papel is None:
        return False
    casco, esc = papel
    x0, y0, x1, y1 = (int(v) for v in caja)
    a, b = max(0, int(x0 * esc)), max(0, int(y0 * esc))
    c, d = min(casco.shape[1], int(np.ceil(x1 * esc))), min(casco.shape[0], int(np.ceil(y1 * esc)))
    return bool(d > b and c > a and float(casco[b:d, a:c].mean()) < _DENTRO_DEL_PAPEL_MIN)


def _quitar_no_figuras(figuras: list, palabras: list[Palabra], norm: np.ndarray, papel) -> list:
    """Descarta lo que no es figura: (1) fuera del papel de una foto; (2) una «figura» cuya tinta
    oscura es en su mayoría texto leído por el OCR (el texto se transcribe, no se pega como imagen,
    y no se duplica); (3) un parche gris sin tinta propia sobre texto (sombra, celda)."""
    legibles = [p for p in palabras if p.confianza >= _CONF_TEXTO_LEGIBLE]
    salida = []
    for f in figuras:
        if getattr(f, "entera", False):
            salida.append(f)                      # ya pasó su propia compuerta de prosa
            continue
        x0, y0, x1, y1 = (int(v) for v in f.caja)
        if caja_fuera_del_papel(f.caja, papel):
            continue
        sub = norm[y0:y1, x0:x1]
        if sub.size == 0:
            continue
        texto = np.zeros(sub.shape, bool)
        for p in legibles:
            a, b = max(int(p.caja[0]), x0), max(int(p.caja[1]), y0)
            c, d = min(int(p.caja[2]), x1), min(int(p.caja[3]), y1)
            if c > a and d > b:
                texto[b - y0:d - y0, a - x0:c - x0] = True
        oscuro = sub < _OSCURO_RASGO
        if getattr(f, "transparente", False):
            # tinta de color que cruza texto (firma sobre el nombre) es figura; una mancha de color
            # que ES casi todo texto (números rojos, sombra de la foto) no
            if (texto.mean() >= _COBERTURA_TRANSPARENTE and oscuro.any()
                    and float((oscuro & texto).sum()) / int(oscuro.sum()) >= _TEXTO_EN_TINTA_TRANSP):
                continue
        elif oscuro.mean() >= _TINTA_MIN_FIGURA:
            if float((oscuro & texto).sum()) / max(1, int(oscuro.sum())) >= _TEXTO_EN_TINTA_MAX:
                continue
        elif texto.mean() >= _COBERTURA_PARCHE:
            continue
        salida.append(f)
    return salida


def _armar_figura(cand: _Cand, imagen, palabras, cajas_excluir, objetos, esc_pdf,
                  fuente_pdf, otras, reglas=None, cruda=None) -> FiguraDoc | None:
    alto, ancho = imagen.shape[:2]
    if cruda is not None and cand.origen in ("tinta", "layout"):
        cand.caja = _ajustar_a_tinta(cand.caja, cruda, reglas)
    entera = cand.origen == "entera"
    tapadas = [] if entera else _absorber_y_ajustar(cand, palabras, 0.006 * max(alto, ancho), cruda)
    x0, y0 = max(0, int(cand.caja[0])), max(0, int(cand.caja[1]))
    x1, y1 = min(ancho, int(np.ceil(cand.caja[2]))), min(alto, int(np.ceil(cand.caja[3])))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    caja = (float(x0), float(y0), float(x1), float(y1))
    en_tabla = -1
    for i, t in enumerate(cajas_excluir):
        if _frac_en(caja, t) >= 0.6:
            if _area(caja) > _EN_TABLA_MAX * _area(t):
                return None                         # es la tabla misma
            en_tabla = i
            break
    papel = _papel_en_anillo(imagen, cand.region or caja) if entera else _papel_alrededor(imagen, caja)
    recorte = _blanquear(imagen[y0:y1, x0:x1], papel)
    if cand.origen == "traza":                  # el texto firme de debajo no va dentro de la imagen de la firma
        for p in palabras:
            if p.confianza >= _CONF_TEXTO_FIRME and _interseccion(p.caja, caja) > 0:
                a0, b0 = max(0, int(p.caja[0]) - x0), max(0, int(p.caja[1]) - y0)
                a1, b1 = min(x1 - x0, int(np.ceil(p.caja[2])) - x0), min(y1 - y0, int(np.ceil(p.caja[3])) - y0)
                if a1 > a0 and b1 > b0:
                    recorte[b0:b1, a0:a1] = 255
    clase = _clase(cand, recorte, alto, ancho, len(tapadas))
    crudo = entera and (clase == "foto" or not _papel_blanco(papel))
    if crudo:                                   # foto a sangre o fondo de color: dividir por el «papel» la lava
        recorte = imagen[y0:y1, x0:x1].copy()
    # recorte nítido desde el PDF si una imagen embebida cubre la figura: con una sola figura en
    # la imagen se toma la imagen entera (el umbral de masa pierde trazos tenues) y se ajusta a la
    # tinta; con varias (cabecera con dos logos en una imagen), cada una con un margen
    if fuente_pdf is not None and objetos:
        for obj_caja, dpi in objetos:
            if _frac_en(caja, obj_caja) >= 0.85 and dpi > 0:
                solas = not entera and sum(1 for o in otras if _frac_en(o, obj_caja) >= 0.85) <= 1
                m = 0.0 if entera else 0.012 * max(alto, ancho)
                base = obj_caja if solas else (caja[0] - m, caja[1] - m, caja[2] + m, caja[3] + m)
                lim = (max(0.0, base[0]), max(0.0, base[1]), min(float(ancho), base[2]),
                       min(float(alto), base[3]))
                if not solas:
                    lim = (max(lim[0], obj_caja[0]), max(lim[1], obj_caja[1]),
                           min(lim[2], obj_caja[2]), min(lim[3], obj_caja[3]))
                nitido = _recorte_nitido(fuente_pdf, lim, esc_pdf, dpi, 0.0)
                if nitido is not None and nitido.size:
                    sub = nitido if crudo else _blanquear(nitido, _papel_alrededor_nitido(nitido))
                    tinta = _caja_de_tinta(sub, 246)
                    if tinta is not None:
                        f = sub.shape[1] / max(1.0, lim[2] - lim[0])
                        g = sub.shape[0] / max(1.0, lim[3] - lim[1])
                        tx0, ty0, tx1, ty1 = tinta
                        caja = (lim[0] + tx0 / f, lim[1] + ty0 / g,
                                lim[0] + tx1 / f, lim[1] + ty1 / g)
                        recorte = sub[ty0:ty1, tx0:tx1]
                break
    if entera:
        tapadas = [p for p in palabras if _centro_dentro(p.caja, caja)]
        alt = _alt_de_palabras(tapadas)
        return FiguraDoc(caja=caja, png=_png(recorte), clase=clase, palabras=tapadas, en_tabla=en_tabla,
                         alt=alt, entera=True)
    tapadas = [p for p in palabras if _frac_en(p.caja, caja) >= 0.5
               and not (cand.origen == "traza" and p.confianza >= _CONF_TEXTO_FIRME)]
    return FiguraDoc(caja=caja, png=_png(recorte), clase=clase, palabras=tapadas,
                     en_tabla=en_tabla)


def _alt_de_palabras(palabras: list[Palabra]) -> str:
    """Texto alternativo de una figura entera: sus palabras en orden de lectura, tope de caracteres."""
    if not palabras:
        return ""
    alto = float(np.median([p.caja[3] - p.caja[1] for p in palabras])) or 1.0
    orden = sorted(palabras, key=lambda p: (round(((p.caja[1] + p.caja[3]) / 2) / alto), p.caja[0]))
    texto = " ".join(p.texto for p in orden if p.texto.strip())
    return texto[:_ENTERA_ALT_MAX]


def _papel_alrededor_nitido(recorte: np.ndarray) -> np.ndarray:
    """Papel de un recorte nítido: percentil alto por canal (el recorte ya es casi todo figura)."""
    zona = recorte.reshape(-1, recorte.shape[2] if recorte.ndim == 3 else 1)
    return np.maximum(np.percentile(zona, 95, axis=0), 200.0)
