"""Maqueta de una página para Word: geometría PURA (sin ``docx``).

Convierte las líneas OCR, las tablas y las figuras de una página en una estructura
que un renderizador de Word solo tiene que volcar: márgenes, párrafos con sus
atributos (alineación, sangrías, espacio previo, interlineado EXACTO, tamaño de
fuente y negrita por tramo, tabuladores para los renglones fragmentados) y bandas
lado a lado (tabla de maquetación sin bordes).

Método:

* **Tinta, no cajas.** Con la imagen se mide la línea base, el alto de mayúscula
  y el grosor de trazo de cada fragmento; sin imagen se cae a las cajas OCR.
* **Tamaño de fuente** = de la tinta (alto de mayúscula / 0.716) y del ancho (métrica
  Helvetica de ``pdf_transcrito``); si discrepan manda el menor (la fuente de
  respaldo ensancharía y partiría el renglón). Se agrupa y redondea a 0.5 pt.
* **Negrita** por grosor de trazo relativo (transformada de distancia) frente a la
  mediana de la página.
* **XY-cut** por cortes grandes en y, columnas globales y cortes finos: lo apilado
  va al flujo; lo que va lado a lado con figuras o varios renglones, en bandas; un
  renglón suelto partido en fragmentos (formulario) es UN párrafo con tabuladores.
* **Posición vertical**: cada elemento lleva su ``y0`` (pt) y el espacio previo
  sale de un cursor, así el Word cae donde estaba el original aunque un elemento
  no se pudo agrupar.
"""
from __future__ import annotations
from .. import _entorno

import os
import re
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from statistics import mean, median, pstdev
from legereocr.salidas._comun import renglones_de

__all__ = ["preparar", "Tramo", "Renglon", "Parrafo", "FiguraM", "TablaM", "Columna", "Banda", "Regla",
           "Maqueta", "maquetar"]

_ASC = 0.716                      # alto de mayúscula/ascendente de Arial, en em
_DESC = 0.212                     # descendente de Arial, en em
_MARGEN_MIN_PT = 8.5              # 0.3 cm
_MARGEN_MAX_PT = 142.0            # 5 cm
_INTERLINEADO_SIMPLE = 1.15
_BASE_EXACTA = 0.79               # medido en LibreOffice: línea base a 0.79 del interlineado exacto


# ----------------------------------------------------------------------------
# Estructura de salida
# ----------------------------------------------------------------------------

@dataclass
class Tramo:
    texto: str
    tam: float                    # pt
    negrita: bool = False
    escala: float = 1.0           # ancho de carácter (1.0 = normal; <1 comprime una fuente más estrecha)
    cursiva: bool = False
    recuadro: bool = False        # el tramo va dentro de un recuadro de entrada (borde de tramo)
    mono: bool = False            # letra monoespaciada (Courier New: 0.6 em por carácter)
    serif: bool = False           # letra con remates (Times New Roman); mono manda sobre serif
    color: tuple | None = None    # (r, g, b) de la tinta si no es la negra de la pagina


@dataclass
class Renglon:
    """Un renglón original del párrafo. ``salto``: el renglón termina en salto duro."""

    tramos: list[Tramo]
    salto: bool = False


@dataclass
class Parrafo:
    renglones: list[Renglon]
    alineacion: str = "izq"       # izq | centro | der | just
    sangria_izq: float = 0.0      # pt
    sangria_der: float = 0.0      # pt (puede ser negativa)
    sangria_primera: float = 0.0  # pt (negativa = francesa)
    antes: float = 0.0            # pt, lo fija la pasada de cursor
    interlineado: float = 12.0    # pt, EXACTO
    tabuladores: list[tuple[float, str]] = field(default_factory=list)   # (pt, "izq"|"der")
    y0: float = 0.0               # pt, arriba de la caja del primer renglón
    alto: float = 0.0             # pt
    fondo: str = ""               # franja de sección: color de relleno RRGGBB del párrafo ("" = sin relleno)

    def texto(self) -> str:
        return "\n".join("".join(t.texto for t in r.tramos) for r in self.renglones)


@dataclass
class FiguraM:
    figura: object                # FiguraDoc (caja, png, clase, palabras)
    ancho: float                  # pt
    alto: float                   # pt
    x: float = 0.0                # pt, desde el borde izquierdo de la PÁGINA
    y0: float = 0.0               # pt, desde arriba de la PÁGINA
    alineacion: str = "izq"
    sangria_izq: float = 0.0
    antes: float = 0.0
    flotante: bool = False
    rodea: bool = False           # figura entera con texto a su lado: el Word lo ajusta alrededor (wrapSquare) en vez de montarlo


@dataclass
class TablaM:
    tabla: object                 # TablaDoc / TablaVisual / _TablaNivel3
    ancho: float
    alto: float
    sangria_izq: float = 0.0
    antes: float = 0.0
    y0: float = 0.0


@dataclass
class Columna:
    ancho: float                  # pt
    elementos: list = field(default_factory=list)


@dataclass
class Banda:
    """Elementos lado a lado: tabla de maquetación sin bordes, una celda por columna."""

    columnas: list[Columna]
    antes: float = 0.0
    y0: float = 0.0
    alto: float = 0.0
    sangria_izq: float = 0.0


@dataclass
class Regla:
    """Separador horizontal suelto: un párrafo vacío con BORDE INFERIOR (nunca una línea dibujada
    sobre el texto)."""

    sangria_izq: float            # pt
    sangria_der: float            # pt
    grosor: float = 0.75          # pt
    antes: float = 0.0
    y0: float = 0.0               # pt, donde está la línea en la página
    alto: float = 1.0             # pt (alto exacto del párrafo)


@dataclass
class Maqueta:
    ancho: float                  # pt
    alto: float
    margen_izq: float
    margen_der: float
    margen_sup: float
    margen_inf: float
    elementos: list = field(default_factory=list)
    flotantes: list[FiguraM] = field(default_factory=list)
    familia: str = "Arial"
    fuente: object = None                          # ``fuentes_id.Fuente`` identificada de la página o None
    muestras: list = field(default_factory=list)   # (tamaño medido pt, peso): para agrupar por documento

    @property
    def horizontal(self) -> bool:
        return self.ancho > self.alto


# ----------------------------------------------------------------------------
# Medición sobre la imagen
# ----------------------------------------------------------------------------

def _tinta(imagen):
    """Máscara de tinta (255) sin reglas largas (subrayados, bordes de tabla)."""
    import cv2

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    fondo = cv2.morphologyEx(gris, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    norm = cv2.divide(gris, fondo, scale=255)
    _, b = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    alto, ancho = b.shape
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, ancho // 40), 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(90, alto // 15)))
    reglas = cv2.bitwise_or(cv2.morphologyEx(b, cv2.MORPH_OPEN, kh),
                            cv2.morphologyEx(b, cv2.MORPH_OPEN, kv))
    reglas = cv2.dilate(reglas, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    b[reglas > 0] = 0
    return b


def _recorte(b, caja, margen=1):
    alto, ancho = b.shape
    x0 = max(0, int(caja[0]) - margen); x1 = min(ancho, int(round(caja[2])) + margen)
    y0 = max(0, int(caja[1]) - margen); y1 = min(alto, int(round(caja[3])) + margen)
    if x1 <= x0 or y1 <= y0:
        return None, 0, 0
    return b[y0:y1, x0:x1], x0, y0


_TOPE_FRAC = 0.005


def _ink_fragmento(b, caja):
    """``(x0, x1, tope, base)`` de la tinta de un fragmento, o ``None``."""
    import numpy as np

    rec, ox, oy = _recorte(b, caja)
    if rec is None:
        return None
    filas = (rec > 0).sum(axis=1).astype(float)
    pico = filas.max() if filas.size else 0.0
    if pico < 3:
        return None
    k = int(filas.argmax())
    umbral = max(_TOPE_FRAC * pico, 2.0)    # con 2 % un renglón ancho con pocos ascendentes pierde su tope
    a = k
    while a > 0 and filas[a - 1] > umbral:
        a -= 1
    z = k
    while z < len(filas) - 1 and filas[z + 1] > umbral:
        z += 1
    sub = filas[a:z + 1]
    grueso = np.nonzero(sub >= 0.45 * pico)[0]
    alto_ = np.nonzero(sub >= umbral)[0]
    base = oy + a + grueso[-1] + 1
    tope = oy + a + alto_[0]
    cols = np.nonzero((rec[a:z + 1] > 0).sum(axis=0) > 0)[0]
    if cols.size == 0:
        return None
    return ox + cols[0], ox + cols[-1] + 1, float(tope), float(base)


def _trazo(b, caja):
    """Grosor de trazo (px) de una palabra: 2 x área / perímetro de la tinta.

    Más estable que las crestas de la transformada de distancia (cuantizadas) a 10 pt.
    """
    import cv2
    import numpy as np

    rec, _, _ = _recorte(b, caja, margen=0)
    if rec is None or rec.size == 0:
        return None
    mk = (rec > 0).astype(np.uint8)
    area = int(mk.sum())
    if area < 12:
        return None
    er = cv2.erode(mk, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    perimetro = int((mk - er).sum())
    return 2.0 * area / perimetro if perimetro else None


# ----------------------------------------------------------------------------
# Fragmentos (unidad de texto) y tamaños
# ----------------------------------------------------------------------------

@dataclass
class _Frag:
    palabras: list                # [(texto, caja)]
    x0: float
    x1: float
    base: float                   # px, línea base
    em: float                     # px
    negrita: list = field(default_factory=list)   # una bandera por palabra
    cursiva: list = field(default_factory=list)   # una bandera por palabra
    color: list = field(default_factory=list)     # None o (r, g, b) por palabra (tipografia.colorear)
    tam: float = 10.0             # pt (ya agrupado)
    ink: bool = False
    escala: float = 1.0
    fiable: bool = True
    tabs_x: list = field(default_factory=list)   # px donde empieza lo que sigue a un tabulador interno
    recuadro: bool = False        # todas sus palabras caen dentro de un recuadro de entrada
    glifo: bool = False           # casilla («☐»/«☒»): no se reescala ni se une a otros fragmentos
    mono: bool = False            # la página es de letra monoespaciada
    serif: bool = False           # la página es de letra con remates (Times)

    @property
    def texto(self) -> str:
        return " ".join(p[0] for p in self.palabras).replace(" 	", "	")

    @property
    def y0(self) -> float:        # extensión de tinta para el corte
        return self.base - 0.62 * self.em

    @property
    def y1(self) -> float:
        return self.base + 0.12 * self.em


_ANCHO_MONO = 0.6                 # em por carácter de Courier New
_MONO_CV_MAX = 0.05               # variación del ancho por carácter dentro de una línea (medida en cv2/arnés)
_MONO_RELACION = 0.6              # ... y frente a la de Arial: la letra monoespaciada ajusta mejor «ancho / nº de letras»
_MONO_LINEAS_MIN = 5


_PASO_SCORE_MIN = 0.20            # mediana de la autocorrelación en el paso: sintético 3200, mono real mediana 0.27; proporcionales estrechas <= 0.17
_PASO_CJK_MAX = 0.30              # un renglón con mas de este % de CJK / ancho completo no vota (rejilla fija que no es letra mono)
_PASO_LINEAS_MIN = 4
_PASO_CARS_MIN = 10
_PASO_LETRAS_MIN = 6


def _paso_activo() -> bool:
    """``LEGERE_MONO_PASO=1`` enciende la detección de la monoespaciada por el paso de carácter sobre la imagen (opt-in)."""
    import os
    return _entorno.booleano("LEGERE_MONO_PASO", False)


def _score_paso_linea(gris, caja, n_chars: int):
    """Periodicidad del renglón en la imagen: autocorrelación (lags 1 a 5 pasos) del perfil binario de columnas con tinta,
    con el paso buscado cerca de ``ancho / nº de caracteres``. Una letra monoespaciada da picos en k·paso."""
    import cv2
    import numpy as np

    h, w = gris.shape
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 20 or y1 - y0 < 6:
        return None
    c = gris[y0:y1, x0:x1]
    if float(c.std()) < 8:
        return None
    t, _ = cv2.threshold(c, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tinta = (c < t) if float(c.mean()) > t else (c > t)
    prof = (tinta.sum(axis=0) > 0).astype(np.float32)
    n = len(prof)
    p0 = n / max(n_chars - 0.3, 1.0)
    if p0 < 4:
        return None
    x = prof - prof.mean()
    den = float((x * x).sum())
    if den <= 0:
        return None
    ac = np.correlate(x, x, "full")[n - 1:] / den
    mejor = None
    for p in np.arange(0.88 * p0, 1.12 * p0, 0.05 * max(p0 / 20, 0.2)):
        s = k = 0
        for m in (1, 2, 3, 4, 5):
            lag = m * p
            if lag >= n * 0.7:
                break
            i = int(lag)
            s += ac[i] * (1 - (lag - i)) + ac[i + 1] * (lag - i)
            k += 1
        if k and (mejor is None or s / k > mejor):
            mejor = s / k
    return mejor


def _es_cjk(ch: str) -> bool:
    o = ord(ch)
    return (0x2E80 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF
            or 0xFF00 <= o <= 0xFFEF or 0x3000 <= o <= 0x303F)


def _es_monoespaciada_por_paso(pagina, imagen) -> bool:
    """Monoespaciada vista en la IMAGEN: la mediana de la periodicidad de los renglones de texto (>= 10 caracteres, casi
    todo alfanumérico: no cuentan las rayas ``-----``) supera el umbral, en al menos ``_PASO_LINEAS_MIN`` renglones."""
    import cv2

    if imagen is None or not pagina.lineas:
        return False
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY) if getattr(imagen, "ndim", 2) == 3 else imagen
    if tuple(gris.shape[:2]) != (pagina.alto, pagina.ancho) and pagina.alto and pagina.ancho:
        gris = cv2.resize(gris, (pagina.ancho, pagina.alto), interpolation=cv2.INTER_AREA)
    sc: list[float] = []
    for ln in renglones_de(pagina.lineas):
        t = ln.texto.strip()
        if t and sum(_es_cjk(ch) for ch in t) > _PASO_CJK_MAX * len(t):
            continue
        alnum = sum(ch.isalnum() for ch in t)
        if (len(t) < _PASO_CARS_MIN or alnum < 8 or alnum < 0.7 * len(t.replace(" ", ""))
                or sum(ch.isalpha() for ch in t) < _PASO_LETRAS_MIN):   # las cifras son de ancho fijo en casi toda proporcional
            continue
        v = _score_paso_linea(gris, ln.caja, len(t))
        if v is not None:
            sc.append(v)
    return len(sc) >= _PASO_LINEAS_MIN and bool(median(sc) >= _PASO_SCORE_MIN)


def _es_monoespaciada(pagina, imagen=None) -> bool:
    """¿La página está en letra monoespaciada? Por geometría de palabras (ver ``_es_monoespaciada_por_cajas``) y, si hay
    imagen, también por el paso de carácter medido sobre ella (los tickets térmicos casi no tienen renglones con 4 palabras)."""
    if _es_monoespaciada_por_cajas(pagina):
        return True
    return imagen is not None and _paso_activo() and _es_monoespaciada_por_paso(pagina, imagen)


def _es_monoespaciada_por_cajas(pagina) -> bool:
    """En una línea, el ancho de cada palabra es proporcional a
    su número de letras (Courier) o a su ancho de Arial (cualquier proporcional): gana el que deja
    menos dispersión entre las palabras de la misma línea."""
    cm: list[float] = []
    ca: list[float] = []
    for ln in renglones_de(pagina.lineas):
        previa = getattr(ln, "original_traduccion", None)     # traducida: las cajas de sus palabras son sintéticas
        ws = [w for w in ((previa[1] if previa is not None else ln.palabras) or []) if len(w.texto) >= 3 and w.texto.isalnum()]
        if len(ws) < 4:
            continue
        m = [(w.caja[2] - w.caja[0]) / len(w.texto) for w in ws]
        a = [(w.caja[2] - w.caja[0]) / max(1e-6, _ancho_arial(w.texto, False)) for w in ws]
        if min(m) <= 0 or min(a) <= 0:
            continue
        cm.append(pstdev(m) / mean(m))
        ca.append(pstdev(a) / mean(a))
    if len(cm) < _MONO_LINEAS_MIN:
        return False
    cm_med, ca_med = median(cm), median(ca)
    return cm_med <= _MONO_CV_MAX and cm_med <= _MONO_RELACION * ca_med


_FUENTE_PAGINA: ContextVar = ContextVar("fuente_pagina", default=None)   # ``fuentes_id.Fuente`` de la página en curso


def _ajuste(clave: str, defecto: float = 0.0) -> float:
    from legereocr.salidas import fuentes_id
    if clave == "pal" and _SIN_PAL.get():
        return 0.0
    return fuentes_id.AJUSTES.get(clave, defecto)


def _ancho_arial(texto: str, negrita: bool, mono: bool = False, serif: bool = False, cursiva: bool = False) -> float:
    """Ancho (em) con la métrica de la familia que lleva el Word: Arial, Times New Roman (``serif``) o Courier;
    con la fuente identificada de la página (``fuentes_id``), la de SUS caras."""
    from legereocr.salidas.pdf_transcrito import _ancho_milesimas

    fu = _FUENTE_PAGINA.get()
    if fu is not None and (not mono or fu.clase == "mono"):
        return fu.ancho_em(texto, negrita, cursiva)

    if mono:
        return _ANCHO_MONO * len(texto)
    if serif:
        from legereocr.salidas.tipografia import ancho_times
        return ancho_times(texto, negrita, cursiva) / 1000.0
    return _ancho_milesimas(texto, negrita) / 1000.0


def _ancho_palabras(f) -> float:
    """Ancho (em) del fragmento con la métrica de su familia y el estilo de cada palabra."""
    n = len(f.palabras)
    negs = f.negrita or [False] * n
    curs = list(f.cursiva or []) + [False] * (n - len(f.cursiva or []))
    est = sum(_ancho_arial(t, bool(g), f.mono, f.serif, bool(c)) for (t, _), g, c in zip(f.palabras, negs, curs))
    return est + max(0, n - 1) * _ancho_arial(" ", False, f.mono, f.serif)


def _tiene_ascendente(texto: str) -> bool:
    return any(c.isupper() or c.isdigit() or c in "bdfhkl" for c in texto)


def _cubierta(caja, regiones, tol=1.0) -> bool:
    cx = (caja[0] + caja[2]) / 2; cy = (caja[1] + caja[3]) / 2
    return any(r[0] - tol <= cx <= r[2] + tol and r[1] - tol <= cy <= r[3] + tol
               for r in regiones)


def _en_recuadro(caja, recuadros) -> int:
    """Índice del recuadro que contiene el centro de ``caja``, o -1."""
    cx = (caja[0] + caja[2]) / 2; cy = (caja[1] + caja[3]) / 2
    for k, r in enumerate(recuadros):
        if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]:
            return k
    return -1


def _fragmentos(pagina, cubiertas, b, esc, cajas_figura=frozenset(), recuadros=(), mono=False) -> list[_Frag]:
    frags: list[_Frag] = []
    for ln in renglones_de(pagina.lineas):
        if not ln.texto.strip():
            continue
        pals = [(p.texto, tuple(p.caja)) for p in (ln.palabras or []) if p.texto.strip()]
        if pals:
            pals = [p for p in pals if not _cubierta(p[1], cubiertas)
                    and tuple(round(v, 1) for v in p[1]) not in cajas_figura]
            if not pals:
                continue
        else:
            if _cubierta(ln.caja, cubiertas):
                continue
            pals = [(ln.texto.strip(), tuple(ln.caja))]
        pals.sort(key=lambda p: p[1][0])
        alto = median(p[1][3] - p[1][1] for p in pals)
        grupos = [[pals[0]]]
        for previa, p in zip(pals, pals[1:]):
            if (p[1][0] - previa[1][2] > 1.6 * alto
                    or _en_recuadro(p[1], recuadros) != _en_recuadro(previa[1], recuadros)):
                grupos.append([p])
            else:
                grupos[-1].append(p)
        for g in grupos:
            f = _medir_fragmento(g, b, esc, mono)
            f.recuadro = _en_recuadro(g[0][1], recuadros) >= 0
            frags.append(f)
    return frags


def _medir_fragmento(g, b, esc, mono=False) -> _Frag:
    x0 = min(p[1][0] for p in g); x1 = max(p[1][2] for p in g)
    y0 = min(p[1][1] for p in g); y1 = max(p[1][3] for p in g)
    texto = " ".join(p[0] for p in g)
    h = y1 - y0
    base = y1 - 0.18 * h
    tope = None
    ink = None
    if b is not None:
        ink = _ink_fragmento(b, (x0, y0, x1, y1))
        if ink is not None and (ink[1] - ink[0] < 0.5 * (x1 - x0) or ink[3] - ink[2] < 0.3 * h):
            # letra borrosa: la binarización solo atrapa un pedazo de los trazos; medir con él da una letra
            # diminuta que el filtro de manchas descarta (un importe leído con 0.99 desaparecía del Word)
            ink = None
        if ink is not None:
            # la tinta solo corrige el borde si cae dentro de la caja OCR (recorte ±1 px)
            x0, x1 = float(ink[0]), float(ink[1])
            tope, base = ink[2], ink[3]
    em_w = None
    ancho_m = _ancho_arial(texto, False, mono)
    if ancho_m > 0 and len(texto.replace(" ", "")) >= 5:
        em_w = (x1 - x0) / ancho_m
    em_i = None
    if tope is not None and _tiene_ascendente(texto) and base > tope:
        em_i = (base - tope) / _ASC
    em = em_w if (mono and em_w) else _combinar_em(em_i, em_w, h)   # el ancho fijo de Courier da el em exacto; su ascendente no es el de Arial
    return _Frag(palabras=g, x0=x0, x1=x1, base=base, em=em, ink=ink is not None,
                 fiable=bool(em_i or em_w), mono=mono)


def _combinar_em(em_i, em_w, h) -> float:
    if em_i and em_w:
        # la tinta manda (la fuente puede ser más estrecha que Arial: eso lo absorbe la escala
        # de carácter); si la tinta se contaminó (subrayado, sello) gana el ancho
        return em_w if em_i > 1.6 * em_w else em_i
    return em_i or em_w or max(4.0, h * 0.62)


def _rellenar_em(frags) -> None:
    """Fragmentos sin medida fiable (2-3 letras sin ascendentes) toman la del vecino de su renglón."""
    buenos = [f for f in frags if f.fiable]
    if not buenos:
        return
    med = median(f.em for f in buenos)
    for f in frags:
        if f.fiable:
            continue
        cerca = min(buenos, key=lambda g: abs(g.base - f.base))
        f.em = cerca.em if abs(cerca.base - f.base) <= 1.5 * med else med


def _suavizar_em(frags) -> None:
    """La medida de una línea es ruidosa (±12 %): se lleva a la mediana de sus vecinas de tamaño parecido."""
    nuevos = []
    for f in frags:
        vecinos = [g.em for g in frags
                   if abs(g.base - f.base) <= 4.0 * f.em and 0.9 <= g.em / f.em <= 1.11]
        nuevos.append(median(vecinos) if len(vecinos) >= 3 else f.em)
    for f, em in zip(frags, nuevos):
        f.em = em


def _unir_misma_fila(frags) -> list:
    """Fragmentos pegados en el mismo renglón (viñeta «9.» + texto) pasan a ser UNO, con un
    tabulador interno si el hueco es notable (la sangría francesa lo alcanza solo)."""
    salida: list = []
    for f in sorted(frags, key=lambda f: f.x0):
        previo = next((g for g in reversed(salida)
                       if g.recuadro == f.recuadro and abs(g.base - f.base) <= 0.4 * min(g.em, f.em)
                       and -0.5 * g.em <= f.x0 - g.x1 <= 1.6 * g.em), None)
        if previo is None:
            salida.append(f)
            continue
        hueco = f.x0 - previo.x1
        primera = f.palabras[0]
        pals = list(previo.palabras)
        if hueco > 0.8 * previo.em:
            pals.append(("	" + primera[0], primera[1]))
            previo.tabs_x.append(f.x0)
        else:
            pals.append(primera)
        pals += f.palabras[1:]
        grande = f if len(f.texto) > len(previo.texto) else previo
        previo.palabras = pals
        previo.x1 = max(previo.x1, f.x1)
        previo.em, previo.base, previo.fiable = grande.em, grande.base, grande.fiable or previo.fiable
        previo.tabs_x += f.tabs_x
    return salida


_NEGRITA_TRAZO = 1.12             # trazo frente al de palabras de tamaño parecido
_NEGRITA_SIN_PARES = 1.2          # razón trazo/em exigida si no hay palabras de tamaño parecido (1.4 perdía los títulos en negrita)


def _marcar_negritas(frags, b) -> None:
    """Negrita por palabra: trazo/em frente a la mediana de la página."""
    if b is None:
        for f in frags:
            f.negrita = [False] * len(f.palabras)
        return
    razones = []
    trazos: list[tuple[float, float]] = []             # (em, trazo) de cada palabra medida
    for f in frags:
        rs = []
        for texto, caja in f.palabras:
            r = None
            if (len(texto) >= 3 or _empieza_item(texto + " X")) and f.em > 0:
                t = _trazo(b, caja)
                if t is not None:
                    r = (t / f.em, t)
                    trazos.append((f.em, t))
            rs.append(r)
        f.negrita = rs                                  # provisional: (razón, trazo)
        razones += [r[0] for r in rs if r is not None]
    if len(razones) < 8:
        for f in frags:
            f.negrita = [False] * len(f.palabras)
        return
    ref = median(razones)
    for f in frags:
        # el trazo es estable (±4 %), el em de un renglón no: la negrita pide además que el trazo
        # supere al de las palabras de tamaño parecido; sin pares, un margen mayor
        pares = [t for em, t in trazos if 0.75 <= em / f.em <= 1.33] if f.em > 0 else []
        tref = median(pares) if len(pares) >= 8 else None
        marcas = [None if r is None else
                  (r[0] >= 1.2 * ref and r[1] >= _NEGRITA_TRAZO * tref) if tref else r[0] >= _NEGRITA_SIN_PARES * ref
                  for r in f.negrita]
        ev = [m for m in marcas if m is not None]
        if ev and sum(ev) / len(ev) >= 0.75:
            marcas = [True] * len(marcas)
        previa = False
        for i, m in enumerate(marcas):                  # palabras cortas heredan
            if m is None:
                sig = next((x for x in marcas[i + 1:] if x is not None), previa)
                marcas[i] = previa and sig if previa != sig else previa
            previa = marcas[i]
        f.negrita = marcas


def _marcar_estilos(frags, b, imagen, mono: bool = False) -> str:
    """Negrita y cursiva por palabra y familia de la página (``salidas.tipografia``: trazo por masa/perímetro,
    inclinación por gradientes, remates por orientación de bordes). Devuelve ``sans`` | ``serif`` | ``mono``."""
    from legereocr.salidas import tipografia

    if not tipografia.activa():                      # LEGERE_TIPOGRAFIA=0: los estimadores anteriores, todo en Arial
        _marcar_negritas(frags, b)
        _marcar_cursivas(frags, b)
        return "mono" if mono else "sans"
    medidor = None
    if b is not None and imagen is not None and frags:
        medidor = tipografia.Medidor(imagen, b, tam_ref=median(f.em for f in frags))
    tipografia.marcar(frags, medidor)
    familia = tipografia.familia_de(frags, medidor, mono)
    for f in frags:
        f.serif = familia == "serif"
    return familia


def _inclinacion(b, caja) -> float | None:
    """Cuánto mejora la nitidez de la proyección vertical al enderezar la palabra hacia la
    izquierda (cizalla de 4° a 18°): > 1 = trazos inclinados a la derecha (cursiva)."""
    import numpy as np

    rec, _, _ = _recorte(b, caja, margen=0)
    if rec is None:
        return None
    ys, xs = np.nonzero(rec)
    if len(xs) < 60 or rec.shape[0] < 8:
        return None
    h = rec.shape[0]

    def nitidez(grados: float) -> float:
        xp = xs + (h - 1 - ys) * np.tan(np.radians(grados))
        hist = np.bincount((xp - xp.min()).astype(int)).astype(float)
        return float((hist ** 2).sum())

    base = nitidez(0.0)
    return max(nitidez(-g) for g in (4.0, 8.0, 12.0, 16.0)) / base if base > 0 else None


def _marcar_cursivas(frags, b) -> None:
    """Cursiva por palabra (nitidez de la proyección enderezada) con voto por fragmento."""
    for f in frags:
        if b is None:
            f.cursiva = [False] * len(f.palabras)
            continue
        marcas = []
        for texto, caja in f.palabras:
            g = _inclinacion(b, caja) if len(texto) >= 4 else None
            marcas.append(None if g is None else g >= 1.05)
        ev = [m for m in marcas if m is not None]
        if ev and sum(ev) / len(ev) >= 0.6:
            marcas = [True] * len(marcas)
        elif ev and sum(ev) / len(ev) <= 0.25:
            marcas = [False] * len(marcas)
        previa = False
        for i, m in enumerate(marcas):
            if m is None:
                sig = next((x for x in marcas[i + 1:] if x is not None), previa)
                marcas[i] = previa and sig
            previa = marcas[i]
        f.cursiva = marcas


def _muestras_tam(frags, esc) -> list[tuple[float, float]]:
    """``(tamaño en pt, peso)`` de cada fragmento; el peso es su cantidad de letras."""
    return [(f.em * esc, float(max(3, len(f.texto.replace(" ", "").replace("	", ""))))) for f in frags]


def segmentos_de_tamanos(muestras, ancho_banda: float = 0.035) -> list[tuple[float, float]]:
    """Agrupa tamaños medidos (ruidosos, ±10 %) en pocos tamaños de documento.

    Densidad ponderada en escala logarítmica: cada pico es un tamaño; dos picos con un valle
    poco profundo son el mismo tamaño. Devuelve ``[(corte_superior, representante_pt), ...]``
    (el último corte es infinito), con el representante redondeado a 0.5 pt.
    """
    import math

    if not muestras:
        return []
    xs = [math.log(max(v, 1.0)) for v, _ in muestras]
    ws = [w for _, w in muestras]
    lo, hi = min(xs) - 0.05, max(xs) + 0.05
    paso = 0.005
    n = max(3, int((hi - lo) / paso) + 1)
    dens = [0.0] * n
    for x, w in zip(xs, ws):
        c = int((x - lo) / paso)
        for k in range(max(0, c - 60), min(n, c + 61)):
            d = (lo + k * paso - x) / ancho_banda
            dens[k] += w * math.exp(-0.5 * d * d)
    picos = [k for k in range(n) if dens[k] > 0
             and (k == 0 or dens[k] > dens[k - 1]) and (k == n - 1 or dens[k] >= dens[k + 1])]
    # fusionar picos con valle poco profundo
    cambio = True
    while cambio and len(picos) > 1:
        cambio = False
        for a, b in zip(picos, picos[1:]):
            valle = min(dens[a:b + 1])
            if valle >= 0.8 * min(dens[a], dens[b]):
                picos.remove(a if dens[a] < dens[b] else b)
                cambio = True
                break
    maximo = max(dens[k] for k in picos)
    cambio = True
    while cambio and len(picos) > 1:                  # picos menores pegados a otro
        cambio = False
        for a, b in zip(picos, picos[1:]):
            menor = a if dens[a] < dens[b] else b
            if dens[menor] < 0.12 * maximo and (b - a) * paso < 0.09:
                picos.remove(menor)
                cambio = True
                break
    cortes = []
    for a, b in zip(picos, picos[1:]):
        k = min(range(a, b + 1), key=lambda k: dens[k])
        cortes.append(lo + k * paso)
    grupos: list[list[tuple[float, float]]] = [[] for _ in range(len(picos))]
    for (v, w), x in zip(muestras, xs):
        g = sum(1 for c in cortes if x > c)
        grupos[g].append((v, w))
    salida: list[tuple[float, float]] = []
    for g, vals in enumerate(grupos):
        if not vals:
            continue
        vals.sort()
        mitad, acum = sum(w for _, w in vals) / 2.0, 0.0
        rep = vals[-1][0]
        for v, w in vals:
            acum += w
            if acum >= mitad:
                rep = v
                break
        corte = math.exp(cortes[g]) if g < len(cortes) else float("inf")
        salida.append((corte, rep))
    return [(c, max(4.0, min(72.0, round(r * 2.0) / 2.0))) for c, r in salida]


def _asignar_tamanos(frags, esc, segmentos) -> None:
    for f in frags:
        v = f.em * esc
        f.tam = next((r for c, r in segmentos if v <= c), segmentos[-1][1])


def _agrupar_tamanos(frags, esc, segmentos=None) -> None:
    """Tamaños en pt: los de ``segmentos`` (del documento) o los de la propia página."""
    if not frags:
        return
    _asignar_tamanos(frags, esc, segmentos or segmentos_de_tamanos(_muestras_tam(frags, esc)))


# ----------------------------------------------------------------------------
# XY-cut
# ----------------------------------------------------------------------------

@dataclass
class _It:
    tipo: str                     # "t" fragmento | "f" figura | "b" tabla
    obj: object
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class _Fila:
    frags: list


@dataclass
class _Ctx:
    esc: float
    em: float                     # mediana de em (px)
    saltos: bool = False


def _grupos(its, eje: int, hueco: float):
    """Parte ``its`` en grupos separados por huecos > ``hueco`` en el eje (0=x, 1=y)."""
    if not its:
        return []
    clave = (lambda i: i.x0) if eje == 0 else (lambda i: i.y0)
    fin = (lambda i: i.x1) if eje == 0 else (lambda i: i.y1)
    orden = sorted(its, key=clave)
    grupos = [[orden[0]]]
    tope = fin(orden[0])
    for i in orden[1:]:
        if clave(i) - tope > hueco:
            grupos.append([i])
        else:
            grupos[-1].append(i)
        tope = max(tope, fin(i))
    return grupos


_GUTTER_MIN_EM = 0.8              # medianil mínimo (em) para columnas de texto con huecos estrechos
_COL_LINEAS_MIN = 5               # renglones mínimos por columna de texto corrido
_COL_LLENADO_MIN = 0.8            # ancho mediano del renglón / ancho de la columna: el texto corrido llena la columna


def _columnas_de_texto(its, ctx: _Ctx) -> list | None:
    """Columnas de prosa con medianil estrecho (12-40 pt) que ``_grupos`` no separa.

    Un medianil es un hueco vertical libre de palabras en TODOS los renglones del grupo. Las
    columnas deben ser texto corrido (renglones que llenan el ancho de su columna): una lista
    o tabla sin reglas con tabuladores tiene huecos parecidos pero renglones cortos y desiguales.
    Devuelve las columnas como listas de ``_It`` (los fragmentos que cruzan un medianil se parten)
    o ``None``.
    """
    if len(its) < 2 * _COL_LINEAS_MIN or any(i.tipo != "t" for i in its):
        return None
    cajas = sorted((p[1][0], p[1][2]) for i in its for p in i.obj.palabras)
    huecos, tope = [], cajas[0][1]
    for x0, x1 in cajas[1:]:
        if x0 - tope >= _GUTTER_MIN_EM * ctx.em:
            huecos.append((tope, x0))
        tope = max(tope, x1)
    if not huecos or len(huecos) > 3:
        return None
    cortes = [(a + b) / 2.0 for a, b in huecos]
    cols: list[list] = [[] for _ in range(len(cortes) + 1)]
    for i in its:
        f = i.obj
        trozos: dict[int, list] = {}
        for p in f.palabras:
            k = sum(1 for c in cortes if (p[1][0] + p[1][2]) / 2.0 > c)
            trozos.setdefault(k, []).append(p)
        for k, pals in trozos.items():
            if len(trozos) == 1:
                cols[k].append(i)
                continue
            g = replace(f, palabras=pals, x0=min(p[1][0] for p in pals), x1=max(p[1][2] for p in pals), tabs_x=[])
            cols[k].append(_It("t", g, g.x0, g.y0, g.x1, g.y1))
    for c in cols:
        if len(c) < _COL_LINEAS_MIN:
            return None
        x0 = min(i.x0 for i in c)
        ancho = max(i.x1 for i in c) - x0
        palabras = sorted(len(i.obj.palabras) for i in c)
        if palabras[len(palabras) // 2] < 3 or median(i.x1 - i.x0 for i in c) < _COL_LLENADO_MIN * ancho:
            return None
    return cols


def _region(its, ext, ctx: _Ctx, nivel: int) -> list:
    if not its:
        return []
    grandes = _grupos(its, 1, 1.3 * ctx.em)
    if len(grandes) > 1:
        out: list = []
        for g in grandes:
            out += _region(g, ext, ctx, nivel)
        return out
    if nivel == 0:
        cols = _columnas_de_texto(its, ctx)
        banda = _banda(cols, ext, ctx, nivel) if cols else None
        if banda is not None:
            return [banda]
        cols = _grupos(its, 0, 2.5 * ctx.em)
        textos = [sum(1 for i in c if i.tipo == "t") for c in cols]
        banda = _banda(cols, ext, ctx, nivel) if len(cols) >= 2 and all(t >= 4 for t in textos) else None
        if banda is not None:
            return [banda]
    piezas: list = []
    for g in _grupos(its, 1, 0.0):
        piezas += _pieza(g, ext, ctx, nivel)
    return _agrupar_parrafos(piezas, ext, ctx)


def _banda(cols, ext, ctx, nivel) -> Banda | None:
    """Banda de columnas, o ``None`` si los cortes no caben en el margen: una columna con contenido fuera de
    ``ext`` (numeración al borde, figura que desborda) saldría con ancho <= 0 y el Word no la admite."""
    cols = sorted(cols, key=lambda c: min(i.x0 for i in c))
    entera = any(i.tipo == "f" and getattr(i.obj, "entera", False) for c in cols for i in c)

    def _cortes(cs):
        out = [ext[0]]
        for a, b in zip(cs, cs[1:]):
            out.append((max(i.x1 for i in a) + min(i.x0 for i in b)) / 2.0)
        out.append(ext[1])
        return out
    cortes = _cortes(cols)
    while entera and len(cols) > 2:
        # novena vuelta: una columna con texto fuera de ``ext`` (rotulo vertical del margen, numeracion) no puede ser
        # columna propia: se une a su vecina; si no, la banda con la figura entera se cae y el parrafo de al lado
        # sale como UN renglon comprimido a 4 pt
        k = next((k for k, (a, b) in enumerate(zip(cortes, cortes[1:])) if b - a < 0.5 * ctx.em), None)
        if k is None:
            break
        j = k if k + 1 < len(cols) else k - 1
        cols = cols[:j] + [cols[j] + cols[j + 1]] + cols[j + 2:]
        cols.sort(key=lambda c: min(i.x0 for i in c))
        cortes = _cortes(cols)
    if any(b - a < 0.5 * ctx.em for a, b in zip(cortes, cortes[1:])):
        return None
    columnas = []
    for k, c in enumerate(cols):
        sub = _region(c, (cortes[k], cortes[k + 1]), ctx, nivel + 1)
        columnas.append(Columna(ancho=(cortes[k + 1] - cortes[k]) * ctx.esc, elementos=sub))
    y0 = min((e.y0 for c in columnas for e in c.elementos), default=0.0)
    return Banda(columnas=columnas, y0=y0)


def _pieza(g, ext, ctx: _Ctx, nivel: int) -> list:
    if len(g) == 1:
        return [_unitaria(g[0], ext, ctx)]
    no_texto = any(i.tipo != "t" for i in g)
    if not no_texto:
        filas = _filas_por_base(g, ctx)
        if len(filas) > 1:                              # renglones inclinados que se tocan
            salida: list = []
            for fila in filas:
                salida += _pieza(fila, ext, ctx, nivel)
            return salida
    if nivel == 0:
        solo_figuras = all(i.tipo == "f" for i in g)      # una fila de glifos o logos: una banda, no una escalera
        cols = _grupos(g, 0, 0.0 if solo_figuras else (0.6 if no_texto else 2.0) * ctx.em)
        if len(cols) > 1 and (no_texto or any(len(_grupos(c, 1, 0.0)) >= 2 for c in cols)):
            banda = _banda(cols, ext, ctx, nivel)
            if banda is not None:
                return [banda]
    if not no_texto:
        return [_Fila(sorted((i.obj for i in g), key=lambda f: f.x0))]
    salida: list = []
    texto: list = []
    entera = any(i.tipo == "f" and getattr(i.obj, "entera", False) for i in g)

    def _volcar(items):
        # novena vuelta: junto a una figura entera (alta) el texto de renglones distintos NO se funde en un solo renglon
        # (el nombre bajo una firma subia a la linea de arriba)
        if entera and len(items) > 1:
            for fila in _filas_por_base([_It("t", f, f.x0, 0.0, f.x1, 0.0) for f in items], ctx):
                salida.append(_Fila(sorted((i.obj for i in fila), key=lambda f: f.x0)))
        else:
            salida.append(_Fila(sorted(items, key=lambda f: f.x0)))
    for i in sorted(g, key=lambda i: i.y0):
        if i.tipo == "t":
            texto.append(i.obj)
        else:
            if texto:
                _volcar(texto); texto = []
            salida.append(_unitaria(i, ext, ctx))
    if texto:
        _volcar(texto)
    return salida


def _filas_por_base(g, ctx: _Ctx) -> list:
    """Texto agrupado por línea base: un renglón inclinado no se mezcla con el de al lado."""
    filas: list[list] = []
    for i in sorted(g, key=lambda i: i.obj.base):
        # dos fragmentos que se pisan en horizontal no caben en un mismo renglón: con cajas que se tocan, la letra
        # medida sale inflada (tinta del renglón vecino) y el umbral por base los fundiría en uno solo
        apilado = bool(filas) and any(
            min(i.obj.x1, j.obj.x1) - max(i.obj.x0, j.obj.x0) > 0.5 * min(i.obj.x1 - i.obj.x0, j.obj.x1 - j.obj.x0)
            and i.obj.base - j.obj.base > 0.3 * min(i.obj.em, j.obj.em) for j in filas[-1])
        if filas and not apilado and i.obj.base - median(j.obj.base for j in filas[-1]) <= 0.45 * min(
                i.obj.em, ctx.em * 1.5):
            filas[-1].append(i)
        else:
            filas.append([i])
    return filas


def _unitaria(i: _It, ext, ctx: _Ctx):
    if i.tipo == "t":
        return _Fila([i.obj])
    esc = ctx.esc
    if i.tipo == "f":
        centro = (i.x0 + i.x1) / 2.0
        ancho_e = ext[1] - ext[0]
        if (abs(centro - (ext[0] + ext[1]) / 2.0) <= 0.02 * ancho_e
                and i.x0 - ext[0] > 0.06 * ancho_e):
            ali, sang = "centro", 0.0
        else:
            ali, sang = "izq", max(0.0, (i.x0 - ext[0]) * esc)
        return FiguraM(figura=i.obj, ancho=(i.x1 - i.x0) * esc, alto=(i.y1 - i.y0) * esc,
                       x=i.x0 * esc, y0=i.y0 * esc, alineacion=ali, sangria_izq=sang)
    return TablaM(tabla=i.obj, ancho=(i.x1 - i.x0) * esc, alto=(i.y1 - i.y0) * esc,
                  sangria_izq=max(0.0, (i.x0 - ext[0]) * esc), y0=i.y0 * esc)


# ----------------------------------------------------------------------------
# Párrafos
# ----------------------------------------------------------------------------

def _compatibles(lineas: list[_Frag], ext, ctx: _Ctx) -> bool:
    """¿Las líneas forman UN párrafo? Mismo borde izquierdo (con sangría de 1.ª línea),
    o centradas entre sí, o pegadas a la derecha."""
    em = ctx.em
    n = len(lineas)
    lefts = [f.x0 for f in lineas]
    if n == 2:
        izq_ok = abs(lefts[0] - lefts[1]) <= 5.0 * em
    else:
        resto = lefts[1:]
        izq_ok = max(resto) - min(resto) <= 1.0 * em and abs(lefts[0] - median(resto)) <= 5.0 * em
    if izq_ok:
        return True
    tol = max(1.0 * em, 0.015 * (ext[1] - ext[0]))
    cs = [(f.x0 + f.x1) / 2.0 for f in lineas]
    if max(cs) - min(cs) <= tol:
        return True
    ds = [f.x1 for f in lineas]
    return max(ds) - min(ds) <= 1.0 * em and (max(lefts) - min(lefts)) > 2.0 * em


_MARCADOR = re.compile(r"^(?:\d{1,3}[.)](?!\d)|\(?[A-Za-z][.)](?!\d)|[•·▪■\-–—*])\s*(?=[A-ZÁÉÍÓÚÑ¿¡\"(0-9]|$)")


def _empieza_item(texto: str) -> bool:
    """¿El renglón abre un ítem de lista («1. Texto», «a) Texto», «• Texto»)?"""
    return bool(_MARCADOR.match(texto.strip().replace("	", " ")))


def _unir_o_no(actual: list[_Frag], nuevo: _Frag, rt, ext, ctx: _Ctx) -> bool:
    ultimo = actual[-1]
    if _empieza_item(nuevo.texto):
        return False                                    # cada ítem de lista es su propio párrafo
    if not (0.88 <= nuevo.tam / ultimo.tam <= 1.14):
        return False
    paso = nuevo.base - ultimo.base
    em = min(ultimo.em, nuevo.em)
    if not (0.8 * em <= paso <= 1.7 * em):
        return False
    if len(actual) >= 2:
        pasos = [b.base - a.base for a, b in zip(actual, actual[1:])]
        if abs(paso - median(pasos)) > 0.3 * median(pasos):
            return False
    ancho_ref = max(1.0, rt[1] - rt[0])
    centrado = _es_centrado(actual + [nuevo], ext)
    if not centrado and ultimo.x1 < rt[1] - 0.30 * ancho_ref:
        return False                                    # la línea previa quedó corta
    return _compatibles(actual + [nuevo], ext, ctx)


def _es_centrado(lineas, ext) -> bool:
    cs = [(f.x0 + f.x1) / 2.0 for f in lineas]
    ancho = ext[1] - ext[0]
    centro = (ext[0] + ext[1]) / 2.0
    return (all(abs(c - centro) <= max(0.02 * ancho, 4.0) for c in cs)
            and all(f.x0 - ext[0] > 0.05 * ancho for f in lineas))


def _agrupar_parrafos(piezas, ext, ctx: _Ctx) -> list:
    salida: list = []
    simples = [f for p in piezas if isinstance(p, _Fila) and len(p.frags) == 1
               for f in p.frags]
    rt = (min((f.x0 for f in simples), default=ext[0]),
          max((f.x1 for f in simples), default=ext[1]))
    actual: list[_Frag] = []

    def cerrar():
        nonlocal actual
        if actual:
            salida.append(_parrafo_de_lineas(actual, ext, rt, ctx))
            actual = []

    for p in piezas:
        if isinstance(p, _Fila) and len(p.frags) == 1:
            f = p.frags[0]
            if actual and not _unir_o_no(actual, f, rt, ext, ctx):
                cerrar()
            actual.append(f)
            continue
        cerrar()
        if isinstance(p, _Fila):
            salida.append(_parrafo_tabulado(p.frags, ext, ctx))
        else:
            salida.append(p)
    cerrar()
    return salida


def _ratio_ancho(f: _Frag, esc: float) -> float:
    """Ancho real / ancho en Arial del fragmento (a su tamaño final)."""
    est = _ancho_palabras(f) * f.tam
    return ((f.x1 - f.x0) * esc) / est if est > 0 else 1.0


def _ratio_palabras(f: _Frag, esc: float) -> float:
    """Ancho real / ancho en la métrica de la familia, contando SOLO las palabras (sin los espacios, que un
    renglón justificado estira): suma de las cajas de palabra contra la suma de sus anchos a tamaño ``f.tam``."""
    n = len(f.palabras)
    negs = f.negrita or [False] * n
    curs = list(f.cursiva or []) + [False] * (n - len(f.cursiva or []))
    est = 0.0
    real = 0.0
    for (t, c), g, cu in zip(f.palabras, negs, curs):
        t = t.strip()
        if len(t) < 2 or c is None:
            continue
        est += _ancho_arial(t, bool(g), f.mono, f.serif, bool(cu))
        real += float(c[2]) - float(c[0])
    if _ajuste("pal_ink") and len(f.palabras) > 1:
        # ancho de tinta del renglón menos los huecos entre cajas de palabra (la caja OCR lleva holgura: la tinta no)
        cs = [c for _, c in f.palabras if c is not None]
        huecos = sum(max(0.0, float(b[0]) - float(a[2])) for a, b in zip(cs, cs[1:]))
        real = max(0.0, (f.x1 - f.x0) - huecos)
    est *= f.tam
    return (real * esc) / est if est > 0 and real > 0 else _ratio_ancho(f, esc)


def _escala_de(razones: list[float], tam: float, tope: float | None = None) -> tuple[float, float]:
    """``(tam, escala)``: ancho de carácter que lleva Arial al ancho real (percentil 25 de las
    razones). Hasta 0.85 solo comprime; una fuente más estrecha aún (condensada) baja además el
    tamaño, para no ensanchar el renglón ni crecer en líneas."""
    r = sorted(razones)[max(0, (len(razones) - 1) // 4)]
    if _ajuste("pal"):
        # H1+H2 (fase 2c): tamaño = min(por altura, por ancho de las PALABRAS), acotado; nunca agranda
        lim = _ajuste("pal_lim", 0.2)
        rm = min(razones) if _ajuste("pal_min") else median(razones)
        nt = max(4.0, round(tam * min(1.0 + _ajuste("pal_up"), max(1.0 - lim, rm)) * 2.0) / 2.0)
        if tope is not None:
            nt = max(4.0, min(nt, tope))
        res = rm * tam / nt
        if res >= 0.97:
            return nt, 1.0
        return nt, max(0.85, round(res * 100) / 100.0)
    if _FUENTE_PAGINA.get() is not None and _ajuste("h2"):
        # H2: con una fuente identificada, el tamano sale del ANCHO medido (acotado), no solo de la altura
        lim = _ajuste("h2_lim", 0.15)
        nt = max(4.0, round(tam * min(1.0 + lim, max(1.0 - lim, r)) * 2.0) / 2.0)
        res = r * tam / nt
        if res >= 0.97:
            return nt, 1.0
        return nt, max(0.85, round(res * 100) / 100.0)
    if r >= 0.97:
        return tam, 1.0
    if r >= 0.85:
        return tam, round(r * 100) / 100.0
    return max(4.0, round(tam * max(r, 0.5) / 0.85 * 2.0) / 2.0), 0.85


def _tramos(f: _Frag) -> list[Tramo]:
    tramos: list[Tramo] = []
    n = len(f.palabras)
    for k, ((texto, _), neg) in enumerate(zip(f.palabras, f.negrita or [False] * n)):
        cur = bool(f.cursiva[k]) if k < len(f.cursiva) else False
        sig = f.palabras[k + 1][0] if k < n - 1 else None
        sep = "" if sig is None or sig.startswith("	") else " "
        col = f.color[k] if k < len(getattr(f, "color", None) or []) else None
        if tramos and tramos[-1].negrita == bool(neg) and tramos[-1].cursiva == cur and tramos[-1].mono == f.mono and tramos[-1].serif == f.serif and tramos[-1].color == col:
            tramos[-1].texto += texto + sep
        else:
            tramos.append(Tramo(texto + sep, f.tam, bool(neg), getattr(f, "escala", 1.0), cur,
                                recuadro=f.recuadro, mono=f.mono, serif=f.serif, color=col))
    return tramos


class _PorHilo(threading.local):
    def __init__(self) -> None:
        self.ok: list[bool] = []   # resultado de la ultima simulacion de cortes (``_ajustar_renglones``) de ESTE hilo


# Por hilo y por contexto: global, dos hilos que maquetaban a la vez leían la simulación del otro y el respaldo
# dejaba ``AJUSTES["pal"]`` en 0.0 para todo el proceso (guardaba el 0.0 del respaldo ajeno y lo restauraba).
_AJ = _PorHilo()
_SIN_PAL: ContextVar[bool] = ContextVar("_SIN_PAL", default=False)


def _parrafo_de_lineas(lineas: list[_Frag], ext, rt, ctx: _Ctx) -> Parrafo:
    """H1 (fase 2d, ajuste ``fit``): crecer solo hasta donde cabe. Si el tamano que sale del ancho hace que el corte
    simulado de los renglones NO reproduzca el del original, se baja de medio en medio punto hasta que lo haga; en
    el peor caso se vuelve a la logica de hoy (sin ``pal``)."""
    if not (_ajuste("fit") and _ajuste("pal") and len(lineas) >= 2):
        return _parrafo_de_lineas_(lineas, ext, rt, ctx, None)
    tams0 = [f.tam for f in lineas]
    escs0 = [f.escala for f in lineas]

    def restaurar():
        for f, t, e in zip(lineas, tams0, escs0):
            f.tam, f.escala = t, e
    _AJ.ok.clear()
    p = _parrafo_de_lineas_(lineas, ext, rt, ctx, None)
    if not _AJ.ok or _AJ.ok[-1]:
        return p
    base = round(median(tams0) * 2.0) / 2.0
    grande = lineas[0].tam
    t = grande - 0.5
    while t >= base - 1e-9 and t >= 4.0:
        restaurar()
        _AJ.ok.clear()
        p = _parrafo_de_lineas_(lineas, ext, rt, ctx, t)
        if _AJ.ok and _AJ.ok[-1]:
            return p
        t -= 0.5
    restaurar()
    marca = _SIN_PAL.set(True)       # sin ``pal`` solo en este contexto; el dict global no se toca
    try:
        return _parrafo_de_lineas_(lineas, ext, rt, ctx, None)
    finally:
        _SIN_PAL.reset(marca)


def _parrafo_de_lineas_(lineas: list[_Frag], ext, rt, ctx: _Ctx, tope) -> Parrafo:
    esc = ctx.esc
    n = len(lineas)
    tam = round(median(f.tam for f in lineas) * 2.0) / 2.0 if n > 1 else lineas[0].tam
    for f in lineas:
        f.tam = tam
    _rz = _ratio_palabras if _ajuste("pal") else _ratio_ancho
    tam, escala = _escala_de([_rz(f, esc) for f in lineas], tam, tope)
    for f in lineas:
        f.tam, f.escala = tam, escala
    lefts = [f.x0 for f in lineas]
    rights = [f.x1 for f in lineas]
    centros = [(f.x0 + f.x1) / 2.0 for f in lineas]
    em = median(f.em for f in lineas)
    ancho_e = ext[1] - ext[0]
    centro_e = (ext[0] + ext[1]) / 2.0
    tol_c = max(0.02 * ancho_e, 4.0)
    ali = "izq"
    izq_ref = median(lefts[1:]) if n >= 2 else lefts[0]
    der_ref = median(rights[:-1]) if n >= 2 else rights[0]
    primera = 0.0
    if all(abs(c - centro_e) <= tol_c for c in centros) and all(
            f.x0 - ext[0] > 0.05 * ancho_e for f in lineas):
        ali = "centro"
    elif (all(ext[1] - r <= max(tol_c, 1.5 * em) for r in rights)
          and min(lefts) - ext[0] > 0.12 * ancho_e):
        ali = "der"
    elif n >= 2:
        no_ultimas = rights[:-1]
        if (max(no_ultimas) - min(no_ultimas) <= 0.7 * em
                and der_ref >= rt[1] - 0.06 * max(1.0, rt[1] - rt[0])
                and n >= 3):
            ali = "just"
    if ali in ("izq", "just") and n >= 2:
        dif = lefts[0] - izq_ref
        if abs(dif) > 0.5 * em:
            primera = dif
    sang_izq = max(0.0, (izq_ref - ext[0]) * esc) if ali in ("izq", "just") else 0.0
    sang_der = 0.0
    if ali == "just" or (ali == "izq" and n >= 2):
        sang_der = (ext[1] - der_ref) * esc
        if ali == "izq" and sang_der < 2.0 * em * esc:
            sang_der = min(0.0, sang_der)
    elif ali == "izq":
        sang_der = min(0.0, (ext[1] - rights[0]) * esc)
    renglones: list[Renglon] = []
    for k, f in enumerate(lineas):
        ultimo = k == n - 1
        salto = False
        if not ultimo:
            salto = (ali in ("centro", "der")
                     or (ali == "izq" and f.x1 < rt[1] - 0.15 * max(1.0, rt[1] - rt[0])))
        renglones.append(Renglon(_tramos(f), salto))
    _desguionar(renglones)
    _proteger_ancho(renglones, (ext[1] - ext[0]) * esc - sang_izq - max(0.0, sang_der))
    if n >= 2:
        pasos = [(b.base - a.base) * esc for a, b in zip(lineas, lineas[1:])]
        inter = max(tam, min(3.0 * tam, median(pasos)))
    else:
        inter = _INTERLINEADO_SIMPLE * tam
    n_real = n
    if n >= 2:
        n_real = _ajustar_renglones(renglones, n, (ext[1] - ext[0]) * esc - sang_izq - sang_der,
                                    primera * esc)
    primera_f = lineas[0]
    y0 = primera_f.base * esc - _BASE_EXACTA * inter
    tabs = sorted({round((x - ext[0]) * esc, 1) for f in lineas for x in f.tabs_x})
    return Parrafo(renglones=renglones, alineacion=ali, sangria_izq=sang_izq,
                   tabuladores=[(t, "izq") for t in tabs],
                   sangria_der=sang_der, sangria_primera=primera * esc,
                   interlineado=round(inter, 1), y0=y0, alto=inter * n_real)


def _lineas_simuladas(renglones: list[Renglon], disponible: float, primera: float) -> list[int]:
    """Palabras por renglón que tendrá el párrafo en Word (corte voraz con métrica Arial)."""
    cuentas: list[int] = []
    palabras: list[tuple[float, float]] = []            # (ancho de palabra, ancho de espacio) en pt

    def cerrar_tramo() -> None:
        nonlocal palabras
        if palabras:
            cuentas.extend(_cortar_voraz(palabras, disponible, primera if not cuentas else 0.0))
        palabras = []

    for r in renglones:
        for t in r.tramos:
            esp = _ancho_arial(" ", t.negrita, t.mono, t.serif) * t.tam * t.escala
            for w in t.texto.replace("	", " ").split():
                palabras.append((_ancho_arial(w, t.negrita, t.mono, t.serif, t.cursiva) * t.tam * t.escala, esp))
        if r.salto:
            cerrar_tramo()
    cerrar_tramo()
    return cuentas or [1]


def _cortar_voraz(palabras, disponible: float, primera: float) -> list[int]:
    cuentas, n, x, ancho = [], 0, 0.0, disponible - primera
    for w, esp in palabras:
        if n and x + esp + w > ancho + 0.01:
            cuentas.append(n)
            n, x, ancho = 1, w, disponible
        else:
            x += (esp if n else 0.0) + w
            n += 1
    cuentas.append(n)
    return cuentas


def _palabras_de(r: Renglon) -> int:
    return sum(len(t.texto.replace("	", " ").split()) for t in r.tramos)


def _ajustar_renglones(renglones: list[Renglon], n: int, disponible: float, primera: float) -> int:
    """Que Word corte el párrafo en los MISMOS renglones que el original: se prueba el ancho de
    carácter (±8 % de lo que ya tenía) hasta que el corte voraz con métrica Arial reproduzca las
    palabras de cada renglón. Devuelve los renglones esperados."""
    if disponible <= 20:
        return n
    objetivo = [_palabras_de(r) for r in renglones]
    base = [[t.escala for t in r.tramos] for r in renglones]

    def aplicar(m: float) -> list[int]:
        for r, esc0 in zip(renglones, base):
            for t, e0 in zip(r.tramos, esc0):
                t.escala = round(e0 * m, 2)
        return _lineas_simuladas(renglones, disponible, primera)

    def costo(c: list[int]) -> float:
        if len(c) != len(objetivo):
            return 1000.0 * abs(len(c) - len(objetivo)) + sum(abs(a - b) for a, b in zip(c, objetivo))
        return float(sum(abs(a - b) for a, b in zip(c[:-1], objetivo[:-1])))

    mejor, mejor_c, mejor_n = 1.0, None, n
    for k in range(0, 9):
        for m in ((1.0,) if k == 0 else (1.0 - 0.01 * k, 1.0 + 0.01 * k)):
            c = aplicar(m)
            cc = costo(c) + 0.5 * k          # a igual costo, el cambio más pequeño
            if mejor_c is None or cc < mejor_c:
                mejor, mejor_c, mejor_n = m, cc, len(c)
        if mejor_c is not None and mejor_c <= 0.5 * k:
            break
    c_fin = aplicar(mejor)
    # solo vale el último: con append la lista crecía sin fin fuera del ajuste ``fit`` (nadie la vaciaba)
    _AJ.ok[:] = [len(c_fin) == len(objetivo) and c_fin[:-1] == objetivo[:-1]]
    return mejor_n


def _proteger_ancho(renglones: list[Renglon], disponible: float) -> None:
    """Un renglón que no fluye (suelto o con salto duro) no debe partirse: si en Arial no cabe
    (con 1.5 % de holgura: Word y LibreOffice difieren una fracción), se comprime el ancho de
    carácter (hasta 0.8) y, si no alcanza, el tamaño del párrafo."""
    if disponible <= 5:
        return
    peor = 1.0
    for k, r in enumerate(renglones):
        if len(renglones) > 1 and not r.salto and k < len(renglones) - 1:
            continue
        est = sum(_ancho_arial(t.texto.rstrip() if i == len(r.tramos) - 1 else t.texto, t.negrita, t.mono, t.serif,
                               t.cursiva) * t.tam * t.escala for i, t in enumerate(r.tramos))
        if est > 0.985 * disponible:
            peor = min(peor, 0.975 * disponible / est)
    if peor >= 1.0:
        return
    esc_min = min((t.escala for r in renglones for t in r.tramos), default=1.0)
    por_escala = max(peor, 0.8 / esc_min) if esc_min > 0 else peor
    resto = peor / por_escala
    for r in renglones:
        for t in r.tramos:
            t.escala = round(t.escala * por_escala, 2)
            if resto < 0.999:
                t.tam = max(4.0, round(t.tam * resto * 2.0) / 2.0)


def _desguionar(renglones: list[Renglon]) -> None:
    """Une «pala-» + «bra» al final de renglón (solo si el siguiente empieza en minúscula)."""
    for r, s in zip(renglones, renglones[1:]):
        if not r.tramos or not s.tramos:
            continue
        ult = r.tramos[-1].texto
        sig = s.tramos[0].texto
        if len(ult) >= 2 and ult.endswith("-") and ult[-2].isalpha() and sig[:1].islower():
            r.tramos[-1].texto = ult[:-1]
            r.salto = False
        elif not r.salto:
            r.tramos[-1].texto = ult + " "


def _ancho_frag_pt(f: _Frag) -> float:
    """Ancho en pt del fragmento con métrica Arial, a su tamaño y escala de carácter finales."""
    return _ancho_palabras(f) * f.tam * f.escala


def _proteger_tabulado(frags: list[_Frag], ext, esc: float) -> None:
    """Un renglón con tabuladores no debe pasarse de su hueco: el último trozo, si roza el margen
    derecho (líneas justificadas: su ancho real ES el de la columna), se parte en dos en Word y
    deja una palabra huérfana debajo; un trozo que pasa el siguiente tabulador lo empuja. Con 1.5 %
    de holgura se comprime el ancho de carácter (hasta 0.8) y, si no alcanza, el tamaño."""
    for k, f in enumerate(frags):
        if f.glifo:
            continue
        fin = frags[k + 1].x0 if k + 1 < len(frags) else ext[1]
        disponible = (fin - f.x0) * esc - (1.0 if k + 1 < len(frags) else 0.0)
        est = _ancho_frag_pt(f)
        if disponible <= 5.0 or est <= 0.985 * disponible:
            continue
        factor = 0.975 * disponible / est
        escala = max(0.8, round(f.escala * factor, 2))
        resto = f.escala * factor / escala
        f.escala = escala
        if resto < 0.999:
            f.tam = max(4.0, round(f.tam * resto * 2.0) / 2.0)


def _parrafo_tabulado(frags: list[_Frag], ext, ctx: _Ctx) -> Parrafo:
    """Renglón fragmentado (formulario): UN párrafo, tabuladores en las x originales."""
    esc = ctx.esc
    tabs: list[tuple[float, str]] = []
    tramos: list[Tramo] = []
    prev_fin = None
    largos = [f for f in frags if not f.glifo and len(f.texto.replace(" ", "")) >= 3] \
        or [f for f in frags if not f.glifo] or frags
    tam_fila = round(median(f.tam for f in largos) * 2.0) / 2.0
    for f in frags:
        if not f.glifo and abs(f.tam / tam_fila - 1.0) <= 0.35:
            f.tam = tam_fila                     # un renglón de formulario comparte tamaño
    for f in frags:
        if not f.glifo:
            f.tam, f.escala = _escala_de([(_ratio_palabras if _ajuste("pal") else _ratio_ancho)(f, esc)], f.tam)
    _proteger_tabulado(frags, ext, esc)
    for k, f in enumerate(frags):
        if k > 0:
            hueco_pt = (f.x0 - prev_fin) * esc
            ult = tramos[-1]
            previo = frags[k - 1]
            w_previo = _ancho_palabras(previo) * previo.tam
            pegado = (f.glifo or previo.glifo) and hueco_pt < 6.0    # casilla pegada al texto: un espacio, no un tab justo
            if hueco_pt > 1.5 and not pegado and (f.x0 - previo.x0) * esc > w_previo + 1.0:
                tramos.append(Tramo("\t", f.tam, False, mono=f.mono, serif=f.serif))
                derecha = k == len(frags) - 1 and k > 0 and ext[1] - f.x1 <= max(2.0 * ctx.em, 0.01 * (ext[1] - ext[0])) \
                    and f.x0 - prev_fin > 0.25 * (ext[1] - ext[0])
                tabs.append(((f.x1 - ext[0]) * esc, "der") if derecha
                            else ((f.x0 - ext[0]) * esc, "izq"))
            else:
                ult.texto += " "
        tramos += _tramos(f)
        for x in f.tabs_x:                       # tabuladores internos (viñeta + texto, valor tras etiqueta)
            if not any(abs(pos - (x - ext[0]) * esc) < 1.0 for pos, _ in tabs):
                tabs.append(((x - ext[0]) * esc, "izq"))
        prev_fin = f.x1
    tabs.sort()
    if not tabs and tramos:          # sin tabuladores es UN renglón corrido: si en Arial no cabe, Word lo parte y empuja todo
        sangria = max(0.0, (frags[0].x0 - ext[0]) * esc)
        _proteger_ancho([Renglon(tramos)], (ext[1] - ext[0]) * esc - sangria)
    tam_max = max(f.tam for f in frags)
    inter = _INTERLINEADO_SIMPLE * tam_max
    y0 = frags[0].base * esc - _BASE_EXACTA * inter
    return Parrafo(renglones=[Renglon(tramos)], alineacion="izq",
                   sangria_izq=max(0.0, (frags[0].x0 - ext[0]) * esc),
                   interlineado=round(inter, 1), tabuladores=tabs, y0=y0, alto=inter)


# ----------------------------------------------------------------------------
# Cursor vertical
# ----------------------------------------------------------------------------

_PISO_INTERLINEADO = 0.9          # el interlineado exacto de un renglón suelto no baja de esta fracción de su letra


def _afinar_interlineados(elementos: list) -> None:
    """Párrafos de un solo renglón apilados con el interlineado simple (1.15 de la letra) cuando el paso real entre
    líneas base es menor: cada uno se pasaría del siguiente y la deriva se acumularía hasta el pie. Con interlineado
    exacto la base cae a ``_BASE_EXACTA`` del renglón, así que dos vecinos no se pisan si ambos miden a lo sumo el paso
    entre sus bases; se baja cada uno a ese paso (sin pasar de ``_PISO_INTERLINEADO`` de su letra)."""
    for e in elementos:
        if isinstance(e, Banda):
            for c in e.columnas:
                _afinar_interlineados(c.elementos)
    pasos: dict[int, float] = {}
    for a, b in zip(elementos, elementos[1:]):
        if not (isinstance(a, Parrafo) and isinstance(b, Parrafo)):
            continue
        base_a = a.y0 + _BASE_EXACTA * a.interlineado + (len(a.renglones) - 1) * a.interlineado
        base_b = b.y0 + _BASE_EXACTA * b.interlineado
        paso = base_b - base_a
        if paso > 0:
            for x in (a, b):
                pasos[id(x)] = min(pasos.get(id(x), paso), paso)
    for e in elementos:
        if not isinstance(e, Parrafo) or len(e.renglones) != 1 or id(e) not in pasos:
            continue
        tam = max((t.tam for t in e.renglones[0].tramos), default=0.0)
        nuevo = max(_PISO_INTERLINEADO * tam, min(e.interlineado, pasos[id(e)]))
        if nuevo < e.interlineado - 0.05:
            base = e.y0 + _BASE_EXACTA * e.interlineado
            e.interlineado = round(nuevo, 1)
            e.y0 = base - _BASE_EXACTA * e.interlineado
            e.alto = e.interlineado


def _asignar_antes(elementos: list, inicio: float) -> float:
    """Fija ``antes`` de cada elemento según el cursor; devuelve el cursor final (pt)."""
    cursor = inicio
    for e in elementos:
        antes = max(0.0, e.y0 - cursor)
        e.antes = round(antes, 1)
        if isinstance(e, Banda):
            fin = e.y0
            for c in e.columnas:
                fin = max(fin, _asignar_antes(c.elementos, e.y0))
            e.alto = fin - e.y0
            cursor += e.antes + e.alto
        elif isinstance(e, FiguraM):
            cursor += e.antes + e.alto + 0.3
        else:
            cursor += e.antes + e.alto
    return cursor


def _y0(e) -> float:
    return e.y0


# ----------------------------------------------------------------------------
# Entrada
# ----------------------------------------------------------------------------

def _area(c) -> float:
    return max(0.0, c[2] - c[0]) * max(0.0, c[3] - c[1])


def _inter(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


# ----------------------------------------------------------------------------
# Reglas, recuadros y casillas (sobre la imagen)
# ----------------------------------------------------------------------------

def _lineas_largas(imagen, cajas_tabla):
    """Reglas horizontales de la imagen ``(x0, x1, y0, y1)`` fuera de las tablas, y la binaria."""
    import cv2

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    fondo = cv2.morphologyEx(gris, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    norm = cv2.divide(gris, fondo, scale=255)
    _, b = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    alto, ancho = b.shape
    largo = max(50, int(0.05 * ancho))
    h = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (largo, 1)))
    n, _, st, _ = cv2.connectedComponentsWithStats(h, connectivity=8)
    lineas = []
    for k in range(1, n):
        x, y, w, hh, _a = st[k]
        if w < largo or hh > max(10, int(0.004 * alto) + 3):
            continue
        c = (x + w / 2.0, y + hh / 2.0)
        if any(tb[0] - 3 <= c[0] <= tb[2] + 3 and tb[1] - 3 <= c[1] <= tb[3] + 3 for tb in cajas_tabla):
            continue
        lineas.append((int(x), int(x + w), int(y), int(y + hh)))
    return sorted(lineas, key=lambda l: l[2]), b


def _recuadros(lineas, b, alto_linea: float):
    """Pares de reglas de igual largo, a distancia de 1-5 líneas y unidas por dos lados: recuadros
    de entrada. Devuelve ``(recuadros, reglas_sueltas)``."""
    usadas: set[int] = set()
    cajas = []
    for ia, (ax0, ax1, ay0, ay1) in enumerate(lineas):
        if ia in usadas:
            continue
        w = ax1 - ax0
        for ib in range(ia + 1, len(lineas)):
            bx0, bx1, by0, by1 = lineas[ib]
            dy = by0 - ay1
            if dy > 5.0 * alto_linea:
                break
            if ib in usadas or dy < 0.7 * alto_linea:
                continue
            tol = 0.03 * w + 3
            if abs(bx0 - ax0) > tol or abs(bx1 - ax1) > tol:
                continue
            lado = [float((b[ay1:by0, max(0, x - 2):x + 3] > 0).any(axis=1).mean()) for x in (ax0, ax1 - 1)]
            if min(lado) >= 0.8 and _aislado(lineas, ia, ib, alto_linea):
                cajas.append((ax0, ay0, ax1, by1))
                usadas.update((ia, ib))
                break
    if len(cajas) > 14:                    # tantos «recuadros» son una rejilla de celdas, no entradas
        return [], list(lineas)
    return cajas, [l for k, l in enumerate(lineas) if k not in usadas]


def _aislado(lineas, ia: int, ib: int, alto_linea: float) -> bool:
    """Ni arriba ni abajo del par hay otra regla que se le solape: no es una celda de rejilla."""
    ax0, ax1, ay0, ay1 = lineas[ia]
    bx0, bx1, by0, by1 = lineas[ib]
    ancho = ax1 - ax0
    for k, (x0, x1, y0, y1) in enumerate(lineas):
        if k in (ia, ib):
            continue
        solape = min(x1, ax1) - max(x0, ax0)
        if solape < 0.3 * ancho:
            continue
        if ay0 - 2.5 * alto_linea <= y1 and y0 <= by1 + 2.5 * alto_linea and not (ay1 <= y0 and y1 <= by0):
            return False
    return True


def _glifo_casilla(c) -> str:
    forma, estado, marca = c[1], c[2], c[3]
    marcada = estado in ("marcada", "tachada")
    if forma == "redonda":
        return "\u25c9" if marcada else "\u25cb"
    if marcada and marca == "visto":
        return "\u2611"
    return "\u2612" if marcada else "\u2610"


def _frag_casilla(c, esc: float, em_texto: float | None = None) -> _Frag:
    x0, y0, x1, y1 = c[0]
    em = (y1 - y0) / 0.8
    if em_texto:                  # el glifo no debe agrandar la línea frente al texto que lo rodea
        em = min(em, 1.05 * em_texto)
    tam = max(6.0, round(em * esc * 2.0) / 2.0)
    return _Frag(palabras=[(_glifo_casilla(c), (x0, y0, x1, y1))], x0=x0, x1=x1, base=y1, em=em,
                 tam=tam, ink=True, fiable=True, glifo=True)


_SIMBOLOS_NO_CASILLA = frozenset("+±×÷=•·*%<>~^")


def _palabra_no_es_casilla(texto: str) -> bool:
    """La palabra OCR bajo una casilla delata un falso positivo: un «+», «±» o «•» (blob redondo
    de tinta) o una palabra con letras. Una casilla de verdad sale leída como nada o como «O», «0»,
    «X», «V», «[]»."""
    t = texto.strip()
    if not t:
        return False
    if any(ch in _SIMBOLOS_NO_CASILLA for ch in t):
        return True
    alnum = [ch for ch in t if ch.isalnum()]
    return len(alnum) >= 2 or any(ch not in "OoDdXxVv0" for ch in alnum)


def _ticket_activo() -> bool:
    """``LEGERE_CASILLAS_ROTULO=1`` (opt-in) exige a cada casilla del Word un rótulo en su renglón y un tamaño del orden de la letra."""
    import os
    return _entorno.booleano("LEGERE_CASILLAS_ROTULO", False)


_CAS_LADO_MAX = 2.6               # lado de la casilla / altura mediana de renglón: más grande es dibujo, no casilla
_CAS_LADO_MIN = 0.35
_CAS_HUECO = 6.0                  # distancia máxima al texto vecino, en lados de casilla


def _casilla_con_texto(caja, palabras, alto_linea: float | None) -> bool:
    """Una casilla de verdad tiene un rótulo en su mismo renglón y mide del orden de la letra. El borde de papel, el cruce
    de una firma o una esquina de mesa que la red tomó por «X» no tienen ni lo uno ni lo otro."""
    x0, y0, x1, y1 = caja
    lado = max(x1 - x0, y1 - y0, 1.0)
    if alto_linea:
        if lado > _CAS_LADO_MAX * alto_linea or lado < _CAS_LADO_MIN * alto_linea:
            return False
    cy = (y0 + y1) / 2
    for (a0, b0, a1, b1), t in palabras:
        if not t.strip():
            continue
        cyw = (b0 + b1) / 2
        if abs(cyw - cy) > 0.8 * max(lado, b1 - b0):
            continue
        hueco = a0 - x1 if a0 >= x1 else (x0 - a1 if a1 <= x0 else 0.0)
        if hueco <= _CAS_HUECO * lado:
            return True
    return False


def _normalizar_casillas(casillas, tablas, pagina=None) -> list:
    """Casillas como ``(caja, forma, estado, marca)``; se descartan las ``no``, las de tablas y las
    que son un símbolo de texto OCR («+» de «5 g + 3 g», que salía como «◉» al final del renglón)."""
    palabras = [(tuple(p.caja), p.texto) for ln in (getattr(pagina, "lineas", None) or [])
                for p in (ln.palabras or [])]
    con_texto = _ticket_activo()
    alturas = [ln.caja[3] - ln.caja[1] for ln in (getattr(pagina, "lineas", None) or []) if con_texto and ln.texto.strip()]
    alto_linea = float(median(alturas)) if alturas else None
    salida = []
    for c in casillas or []:
        if isinstance(c, dict):
            caja, forma, estado, marca = c["caja"], c.get("forma", "cuadrada"), c.get("estado", "vacia"), c.get("marca", "")
        else:
            caja, forma, estado, marca = c.caja, c.forma, c.estado, c.marca
        if estado == "dudosa":                  # sin certeza no se inventa un dato
            continue
        caja = tuple(float(v) for v in caja)
        cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
        if any(t.caja[0] <= cx <= t.caja[2] and t.caja[1] <= cy <= t.caja[3] for t in tablas):
            continue
        if any(a[0] <= cx <= a[2] and a[1] <= cy <= a[3] and _palabra_no_es_casilla(w)
               for a, w in palabras):
            continue
        if con_texto and not _casilla_con_texto(caja, palabras, alto_linea):
            continue
        salida.append((caja, forma, estado, marca))
    return salida


@dataclass
class _Prep:
    """Medición de una página (cara) que no depende de los tamaños del documento."""

    pagina: object
    tablas: list
    figuras: list
    frags: list
    muestras: list
    casillas: list
    lineas: list                  # reglas sueltas (x0, x1, y0, y1) px
    esc: float
    familia: str = "sans"
    franjas: list = field(default_factory=list)    # (x0, y0, x1, y1, "RRGGBB") px: bandas de sección con relleno
    fuente: object = None         # ``fuentes_id.Fuente`` identificada (None: Arial/Times/Courier de siempre)


_FRANJA_ANCHO_MIN = 0.30        # una franja de sección cubre al menos esta fracción del ancho de la página
_FRANJA_ALTO = (0.5, 3.2)       # su alto, en alturas medianas de renglón
_FRANJA_GRIS = (70, 206)        # gris normalizado del relleno (más claro es papel; más oscuro, tinta)
_FRANJA_DISPERSION = 20.0       # p75 - p25 del gris del relleno: un relleno plano, no una foto


def _franjas(imagen, pagina, cajas_tabla) -> list:
    """Bandas anchas y bajas de relleno gris plano con texto encima («RESUMO DO LABORATORIO»).

    Se detectan en la imagen: el relleno (gris medio) se cierra en horizontal para borrar las letras y
    se conserva la banda cuyo relleno es plano. Devuelve ``(x0, y0, x1, y1, "RRGGBB")`` en px."""
    import cv2
    import numpy as np

    g = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    alto_img, ancho_img = g.shape
    alturas = [ln.caja[3] - ln.caja[1] for ln in renglones_de(pagina.lineas) if ln.texto.strip()]
    if not alturas:
        return []
    ah = median(alturas)
    gris = cv2.medianBlur(((g >= _FRANJA_GRIS[0]) & (g <= _FRANJA_GRIS[1])).astype(np.uint8) * 255, 5)
    k = max(3, int(ah * 0.9)) | 1
    cerrada = cv2.morphologyEx(gris, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k + 1, 1)))
    cerrada = cv2.morphologyEx(cerrada, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)))
    n, _lab, st, _ = cv2.connectedComponentsWithStats(cerrada)
    salida = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if (w < _FRANJA_ANCHO_MIN * ancho_img or h < _FRANJA_ALTO[0] * ah or h > _FRANJA_ALTO[1] * ah
                or area < 0.8 * w * h):
            continue
        caja = (x, y, x + w, y + h)
        if _cubierta(caja, cajas_tabla):
            continue
        reg = g[y:y + h, x:x + w]
        sel = (reg >= _FRANJA_GRIS[0]) & (reg <= _FRANJA_GRIS[1])
        if sel.mean() < 0.6:
            continue
        p25, p50, p75 = np.percentile(reg[sel], [25, 50, 75])
        if p75 - p25 > _FRANJA_DISPERSION:
            continue
        cols = np.nonzero(cerrada[y:y + h, x:x + w].mean(axis=0) > 255 * 0.5)[0]
        if len(cols) == 0:
            continue
        x0, x1 = x + int(cols[0]), x + int(cols[-1]) + 1
        gg = g[y:y + h, x0:x1]
        bgr = np.median(imagen[y:y + h, x0:x1][(gg >= _FRANJA_GRIS[0]) & (gg <= _FRANJA_GRIS[1])], axis=0)
        salida.append((x0, y, x1, y + h, "%02X%02X%02X" % (int(bgr[2]), int(bgr[1]), int(bgr[0]))))
    return salida


def _identificar_fuente(pagina, imagen):
    """Fuente de la página contra el paquete instalado (None sin paquete, con ``LEGERE_FUENTES=0`` o si no ajusta)."""
    if imagen is None:
        return None
    try:
        from legereocr.salidas import fuentes_id
        if not fuentes_id.activo():
            return None
        return fuentes_id.identificar_pagina(pagina, imagen)
    except Exception:  # noqa: BLE001 - un extra: sin paquete o con un fallo, la maqueta de siempre
        return None


def preparar(pagina, tablas, figuras, *, esc: float, imagen=None, casillas=None) -> _Prep:
    """Identifica la fuente de la página (si hay paquete) y mide con sus anchos; ver ``_preparar_con``."""
    fu = _identificar_fuente(pagina, imagen)
    token = _FUENTE_PAGINA.set(fu)
    try:
        prep = _preparar_con(pagina, tablas, figuras, esc=esc, imagen=imagen, casillas=casillas)
    finally:
        _FUENTE_PAGINA.reset(token)
    if fu is not None and _ajuste("clase") and fu.clase != prep.familia:
        fu = None          # H1: la clase (serif/sans/mono) de la tipografia no coincide: se usa lo de siempre
        prep = _preparar_con(pagina, tablas, figuras, esc=esc, imagen=imagen, casillas=casillas)
    prep.fuente = fu
    return prep


_MEMO = threading.local()


def _memo(nombre: str, imagen, pagina, extra, calcular):
    """Decima vuelta: lo que ``_preparar_con`` mide solo de la imagen (franjas, reglas, tinta) no cambia entre las tres
    pasadas de una pagina con figura entera (con ella, sin ella, definitiva). Guarda la ULTIMA pagina (con referencias a la
    imagen y a la pagina, asi que su ``id`` no se reutiliza) y devuelve copias."""
    m = getattr(_MEMO, "v", None)
    if m is None or m["imagen"] is not imagen or m["pagina"] is not pagina:
        m = _MEMO.v = {"imagen": imagen, "pagina": pagina, "vals": {}}
    clave = (nombre, extra)
    if clave not in m["vals"]:
        m["vals"][clave] = calcular()
    return _copia(m["vals"][clave])


def _copia(v):
    if isinstance(v, tuple):
        return tuple(_copia(x) for x in v)
    if isinstance(v, list):
        return list(v)
    if hasattr(v, "copy"):
        return v.copy()
    return v


def _preparar_con(pagina, tablas, figuras, *, esc: float, imagen=None, casillas=None) -> _Prep:
    """Primera mitad de ``maquetar``: mide fragmentos (tinta, negrita, cursiva) y busca reglas,
    recuadros y casillas. Sus ``muestras`` sirven para agrupar tamaños por DOCUMENTO."""
    tablas = list(tablas or [])
    franjas: list = []
    if imagen is not None:
        try:
            cajas_t = tuple(tuple(t.caja) for t in tablas)
            franjas = _memo("franjas", imagen, pagina, cajas_t,
                            lambda: _franjas(imagen, pagina, [t.caja for t in tablas]))
        except Exception:  # noqa: BLE001 - un extra: nunca tumba la página
            franjas = []
    figuras = [f for f in (figuras or [])
               if getattr(f, "en_tabla", -1) >= 0 or not _cubierta(f.caja, [t.caja for t in tablas])]
    if franjas:      # el recorte gris de una franja no es una figura: la franja es relleno del párrafo
        figuras = [f for f in figuras if getattr(f, "entera", False) or not any(
            _inter(f.caja, fr[:4]) > 0.4 * min(_area(f.caja), _area(fr[:4])) for fr in franjas)]
    cas = _normalizar_casillas(casillas, tablas, pagina)
    cubiertas = [t.caja for t in tablas] + [(c[0][0] - 2, c[0][1] - 2, c[0][2] + 2, c[0][3] + 2) for c in cas]
    cubiertas_cajas = {tuple(round(v, 1) for v in p.caja)
                       for f in figuras for p in (getattr(f, "palabras", None) or [])}
    b = _memo("tinta", imagen, pagina, None, lambda: _tinta(imagen)) if imagen is not None else None
    recuadros: list = []
    sueltas: list = []
    if imagen is not None:
        try:
            largas, bin_ = _memo("largas", imagen, pagina, tuple(tuple(t.caja) for t in tablas),
                                 lambda: _lineas_largas(imagen, [t.caja for t in tablas]))
            alturas = [ln.caja[3] - ln.caja[1] for ln in renglones_de(pagina.lineas) if ln.texto.strip()]
            recuadros, sueltas = _recuadros(largas, bin_, median(alturas) if alturas else 20.0)
        except Exception:  # noqa: BLE001 - las reglas son un extra: nunca tumban la página
            recuadros, sueltas = [], []
    frags = _fragmentos(pagina, cubiertas, b, esc, cubiertas_cajas, recuadros, _es_monoespaciada(pagina, imagen))
    if frags:
        em0 = median(f.em for f in frags)
        # manchas leídas como letras sueltas: diminutas frente al cuerpo y casi sin texto
        frags = [f for f in frags
                 if not (f.em < 0.55 * em0 and len(f.texto.replace(" ", "")) <= 8)]
    _rellenar_em(frags)
    frags = _unir_misma_fila(frags)
    _suavizar_em(frags)
    familia = _marcar_estilos(frags, b, imagen, bool(frags) and frags[0].mono)
    from legereocr.salidas import tipografia
    tipografia.aplicar_titulos(frags, pagina, esc)       # el mismo titulo en negrita que el PDF transcrito
    return _Prep(pagina, tablas, figuras, frags, _muestras_tam(frags, esc), cas, sueltas, esc, familia,
                 franjas)


def _regla_en_entera(x0: float, x1: float, y0: float, y1: float, caja, em: float) -> bool:
    """Una regla DENTRO de la caja de una figura entera, o a menos de 1 em de ella, ya sale en la imagen: no se emite otra
    (con la caja de la entera 5-7 px más chica que la de las figuras sueltas, el borde de una foto dejaba de suprimirse)."""
    return (x1 > caja[0] - em and x0 < caja[2] + em and y1 > caja[1] - em and y0 < caja[3] + em)


def _reglas_sueltas(prep: _Prep, elementos: list, ancho_px: float, ext) -> list[Regla]:
    """Separadores: reglas largas que no subrayan ni tachan texto y caen en un hueco del flujo."""
    esc = prep.esc
    salida = []
    enteras = [f for f in prep.figuras if getattr(f, "entera", False)]
    em_px = median(f.em for f in prep.frags) if prep.frags else 20.0
    for (x0, x1, y0, y1) in prep.lineas:
        if x1 - x0 < 0.12 * ancho_px:
            continue
        ym = (y0 + y1) / 2.0
        choca = False
        for f in prep.frags:
            solape = min(x1, f.x1) - max(x0, f.x0)
            if solape > 0 and f.y0 - 0.3 * f.em <= ym <= f.base + 0.7 * f.em:
                choca = True
                break
        if choca:
            continue
        if any(_regla_en_entera(x0, x1, y0, y1, f.caja, em_px) for f in enteras):
            continue                                       # décima vuelta: ya está en la imagen de la figura entera
        if enteras and any(f.caja[0] <= x0 and x1 <= f.caja[2] and f.caja[1] <= y0 and y1 <= f.caja[3]
                           for f in prep.figuras if not getattr(f, "entera", False)):
            continue                                       # vuelta 11: dentro de una figura suelta que ya la lleva (con la entera dejaba de taparla)
        yp = y0 * esc
        if any(getattr(e, "y0", 1e9) - 0.5 <= yp <= getattr(e, "y0", 0) + getattr(e, "alto", 0) + 0.5
               for e in elementos):
            continue
        grosor = round(max(0.5, min(1.25, 0.6 * (y1 - y0) * esc)), 2)
        salida.append(Regla(sangria_izq=max(0.0, (x0 - ext[0]) * esc),
                            sangria_der=max(0.0, (ext[1] - x1) * esc),
                            grosor=grosor, alto=1.0 + grosor, y0=yp - 1.0 - grosor))
    return salida


_HOLGURA_ANCLA_PT = 12.0     # una pagina llena hasta el pie (menos holgura) conserva la figura entera en el flujo: cualquier redondeo la alarga


def _entera_ancla_activa() -> bool:
    """``LEGERE_FIGURA_ENTERA_ANCLA=0`` deja la figura entera en el flujo (decima vuelta: por defecto va anclada a la pagina)."""
    return _entorno.booleano("LEGERE_FIGURA_ENTERA_ANCLA", True)


def _anclar_enteras(elementos: list) -> tuple[list, list]:
    """Las figuras enteras en el flujo pasan a flotantes ancladas a su caja original: los demas elementos conservan su
    posicion absoluta (``_asignar_antes`` usa las ``y0``), asi que una imagen mas alta que lo que reemplaza no corre el texto
    ni alarga la pagina."""
    def es_entera(f) -> bool:
        return isinstance(f, FiguraM) and getattr(f.figura, "entera", False) and not f.flotante

    flotan = [f for f in elementos if es_entera(f)]
    for b in elementos:                                   # tambien la que va en una columna de una banda
        if isinstance(b, Banda):
            for c in b.columnas:
                dentro = [f for f in c.elementos if es_entera(f)]
                if dentro:
                    c.elementos = [e for e in c.elementos if not es_entera(e)]
                    flotan += dentro
    for f in flotan:
        f.flotante = True
    ids = {id(f) for f in flotan}
    salida: list = []
    for e in elementos:
        if id(e) in ids:
            continue
        if isinstance(e, Banda):
            salida += _desplegar_banda(e)
        else:
            salida.append(e)
    return salida, flotan


def _renglones_al_lado(fig, lineas) -> tuple[int, float]:
    """Renglones del OCR que en el ORIGINAL (px) solapan la figura en vertical y NO en horizontal (estan a un lado):
    el rodeo se decide con la pagina real, no con la maqueta (que deriva en vertical y colaba parrafos de DEBAJO)."""
    fx0, fy0, fx1, fy1 = fig.caja
    n, cubierto = 0, 0.0
    for ln in lineas:
        if not ln.texto.strip():
            continue
        x0, y0, x1, y1 = ln.caja
        alto = y1 - y0
        if alto <= 0:
            continue
        v = min(fy1, y1) - max(fy0, y0)
        if v < 0.5 * alto:
            continue
        if min(fx1, x1) - max(fx0, x0) > 0.1 * min(x1 - x0, fx1 - fx0):
            continue                                       # dentro o encima de la figura: no esta a un lado
        n += 1
        cubierto += v
    return n, cubierto


def _crecimiento_rodeo(f: "FiguraM", elementos: list, m_izq: float, ancho_util: float) -> float:
    """Alto (pt) que ganan los parrafos de la maqueta junto a la figura cuando el Word los estrecha para rodearla."""
    extra = 0.0
    for e in elementos:
        if not isinstance(e, Parrafo) or e.alto <= 0:
            continue
        v = min(f.y0 + f.alto, e.y0 + e.alto) - max(f.y0, e.y0)
        if v <= 0:
            continue
        ex0 = m_izq + e.sangria_izq
        ex1 = m_izq + ancho_util - e.sangria_der
        libre = ex1 - ex0
        solape = min(ex1, f.x + f.ancho) - max(ex0, f.x)
        if solape <= 0 or libre <= 0:
            continue
        resto = max(0.2 * libre, libre - solape)
        extra += (v / e.alto) * e.alto * (libre / resto - 1.0)
    return extra


def _bloque_en_maqueta(f: "FiguraM", elementos: list, m_izq: float, ancho_util: float) -> bool:
    """Vuelta 11 (se conserva): parrafos de la maqueta junto a la figura (>= 3 renglones, >= 30 % de su alto, con solape
    horizontal). Sin ellos un ajuste de texto no tiene nada que rodear y solo alarga la pagina (texto en otra columna)."""
    cubierto, renglones = 0.0, 0
    for e in elementos:
        if not isinstance(e, Parrafo) or e.alto <= 0:
            continue
        v = min(f.y0 + f.alto, e.y0 + e.alto) - max(f.y0, e.y0)
        if v < 0.5 * e.alto:
            continue
        ex0 = m_izq + e.sangria_izq
        ex1 = m_izq + ancho_util - e.sangria_der
        if min(ex1, f.x + f.ancho) - max(ex0, f.x) >= 0.5 * min(f.ancho, ex1 - ex0):
            cubierto += v
            renglones += max(1, len(e.renglones))
    return renglones >= 3 and cubierto >= 0.3 * f.alto


_PIE_PAGINA_PT = 14.0        # una entera en el flujo no baja de aqui: el redondeo del Word no abre una pagina nueva
_ESCALA_MIN_ENTERA = 0.85    # y solo se encoge hasta este factor


def _caber_enteras_en_flujo(elementos: list, alto_pt: float, m_inf: float) -> None:
    """Vuelta 12 (red de paginas): una figura entera que se queda EN EL FLUJO (pagina llena) y llega al pie se encoge un poco
    (proporcional) para que el Word no abra una pagina nueva; con =0 la pagina cabia en una."""
    limite = alto_pt - m_inf - _PIE_PAGINA_PT
    for e in elementos:
        if not isinstance(e, FiguraM) or e.flotante or not getattr(e.figura, "entera", False) or e.alto <= 0:
            continue
        if e.y0 + e.alto <= limite:
            continue
        k = (limite - e.y0) / e.alto
        if k >= _ESCALA_MIN_ENTERA:
            e.alto *= k
            e.ancho *= k


def _marcar_rodeo(flotantes: list, elementos: list, m_izq: float, ancho_util: float,
                  lineas=(), esc: float = 1.0, alto_pt: float = 0.0, m_inf: float = 0.0) -> None:
    """Vuelta 12: una figura entera anclada con un bloque de texto A SU LADO en el original (>= 3 renglones del OCR que
    solapan la figura en vertical y no en horizontal) pide que el Word lo rodee. Red de paginas: si el rodeo estrecha los
    parrafos de la maqueta y la pagina ya no cabe, la figura queda sin ajuste (el numero de paginas no puede subir)."""
    fin_flujo = max((e.y0 + e.alto for e in elementos), default=0.0)
    for f in flotantes:
        if not getattr(f.figura, "entera", False):
            f.rodea = False
            continue
        n, cubierto = _renglones_al_lado(f.figura, lineas)
        # un rotulo o un pie suelto no pide rodeo: hace falta un bloque de texto (>= 3 renglones, >= 30 % del alto de la figura)
        f.rodea = n >= 3 and cubierto * esc >= 0.3 * f.alto
        if f.rodea:                                       # ademas la maqueta debe tener parrafos que el Word tenga que rodear
            f.rodea = _bloque_en_maqueta(f, elementos, m_izq, ancho_util)
        if f.rodea and alto_pt > 0:
            cabe = alto_pt - m_inf - fin_flujo
            if _crecimiento_rodeo(f, elementos, m_izq, ancho_util) > max(0.0, cabe):
                f.rodea = False


def _desplegar_banda(b: Banda) -> list:
    """Una banda a la que se le quito la figura entera y que queda con UNA sola columna de parrafos vuelve a ser parrafos
    sueltos (con la sangria izquierda de su columna y, vuelta 13, el tope a la derecha de las columnas que dejo la figura: el texto se parte
    en los mismos renglones que con =0 y no corre POR ENCIMA de la figura anclada; sin tope el parrafo ocupaba todo el ancho): una tabla de maquetacion cuesta mas alto real que los mismos parrafos."""
    llenas = [k for k, c in enumerate(b.columnas) if c.elementos]
    if len(llenas) != 1 or not all(isinstance(x, (Parrafo, Regla)) for x in b.columnas[llenas[0]].elementos):
        return [b]
    k = llenas[0]
    izq = sum(c.ancho for c in b.columnas[:k])
    out = list(b.columnas[k].elementos)
    der = sum(c.ancho for c in b.columnas[k + 1:])
    for x in out:
        x.sangria_izq += izq
        x.sangria_der += der
    return out


def _flotar_figuras_de_fila(elementos: list, en_columnas: bool = False) -> tuple[list, list]:
    """Una figura en línea que comparte renglón con otro elemento (texto, tabla u otra figura, uno al lado del otro)
    se apilaría encima y correría todo lo de abajo: se ancla flotante en su posición, como las que pisan texto.
    ``en_columnas`` (8.a vuelta de figura entera): lo mismo dentro de cada columna de una banda; una figura entera cruza
    varias filas y junta en una columna piezas que van lado a lado, que en línea se apilarían y se correrían hacia abajo."""
    flotan = []
    for f in elementos:
        if not isinstance(f, FiguraM) or f.flotante:
            continue
        for o in elementos:
            if o is f or isinstance(o, (Banda, Regla)) or o.alto <= 0:
                continue
            solape = min(f.y0 + f.alto, o.y0 + o.alto) - max(f.y0, o.y0)
            if solape > 0.3 * min(f.alto, o.alto):
                flotan.append(f)
                break
    if en_columnas:
        for b in elementos:
            if isinstance(b, Banda):
                for c in b.columnas:
                    c.elementos, sueltas = _flotar_figuras_de_fila(c.elementos)
                    flotan += sueltas
    if not flotan:
        return elementos, []
    ids = {id(f) for f in flotan}
    for f in flotan:
        f.flotante = True
    return [e for e in elementos if id(e) not in ids], flotan


def _rellenar_franjas(elementos: list, franjas: list, esc: float, x_izq: float, x_der: float, lineas=()) -> None:
    """Un párrafo suelto cuyo texto cae dentro de una franja de sección sale con el relleno de la franja,
    del ancho de la franja y de su alto (interlineado exacto = alto de la franja), con el texto donde estaba."""
    for fr in franjas:
        fx0, fy0, fx1, fy1 = (v * esc for v in fr[:4])
        dentro = [e for e in elementos if isinstance(e, Parrafo) and not e.fondo
                  and fy0 - 0.15 * (fy1 - fy0) <= e.y0 + e.alto / 2.0 <= fy1 + 0.15 * (fy1 - fy0)
                  and e.y0 >= fy0 - 0.6 * (fy1 - fy0) and e.y0 + e.alto <= fy1 + 0.6 * (fy1 - fy0)
                  and fx0 - 4.0 <= x_izq + e.sangria_izq <= fx1]
        if len(dentro) != 1 or len(dentro[0].renglones) != 1:
            continue
        p = dentro[0]
        propias = [ln.caja for ln in lineas if ln.texto.strip()
                   and fr[1] <= (ln.caja[1] + ln.caja[3]) / 2 <= fr[3] and fr[0] <= (ln.caja[0] + ln.caja[2]) / 2 <= fr[2]]
        izq = max(0.0, fx0 - x_izq)
        der = max(0.0, x_der - fx1)
        if propias:
            tx0, tx1 = min(c[0] for c in propias) * esc, max(c[2] for c in propias) * esc
        else:
            tx0 = tx1 = (fx0 + fx1) / 2.0
        if abs((tx0 + tx1) / 2.0 - (fx0 + fx1) / 2.0) <= 0.06 * (fx1 - fx0):
            p.alineacion, p.sangria_primera = "centro", 0.0
        else:
            p.alineacion = "izq"
            p.sangria_primera = max(0.0, tx0 - max(fx0, x_izq))
        p.sangria_izq, p.sangria_der = izq, der
        p.fondo = fr[4]
        p.interlineado = round(fy1 - fy0, 1)
        p.y0 = fy0
        p.alto = p.interlineado


def maquetar(pagina, tablas, figuras, *, esc: float, imagen=None, tamanos=None, casillas=None,
             preparada: _Prep | None = None) -> Maqueta:
    prep = preparada or preparar(pagina, tablas, figuras, esc=esc, imagen=imagen, casillas=casillas)
    token = _FUENTE_PAGINA.set(prep.fuente)
    try:
        m = _maquetar_con(pagina, tablas, figuras, esc=esc, imagen=imagen, tamanos=tamanos, casillas=casillas,
                          preparada=prep)
    finally:
        _FUENTE_PAGINA.reset(token)
    m.fuente = prep.fuente
    return m


def _maquetar_con(pagina, tablas, figuras, *, esc: float, imagen=None, tamanos=None, casillas=None,
                  preparada: _Prep | None = None) -> Maqueta:
    """Maqueta de ``pagina``: ``tablas`` (objetos con ``caja``), ``figuras`` (``FiguraDoc``).

    ``esc``: px de la imagen corregida → pt. ``imagen``: BGR corregida (opcional; con ella
    el tamaño, la línea base y la negrita salen de la tinta). ``tamanos``: segmentos de tamaño
    del DOCUMENTO (``segmentos_de_tamanos`` sobre las ``muestras`` de todas las páginas); sin
    ellos se agrupa con la propia página. ``casillas``: ``legereocr.casillas.Casilla`` o dicts;
    salen como «☐»/«☒» en su lugar. ``preparada``: resultado de ``preparar`` (evita medir dos veces).
    """
    prep = preparada or preparar(pagina, tablas, figuras, esc=esc, imagen=imagen, casillas=casillas)
    tablas, figuras, frags, muestras = prep.tablas, prep.figuras, prep.frags, prep.muestras
    _agrupar_tamanos(frags, esc, tamanos)
    em = median(f.em for f in frags) if frags else 12.0
    frags = frags + [_frag_casilla(c, esc, em if prep.frags else None) for c in prep.casillas]

    its = [_It("t", f, f.x0, f.y0, f.x1, f.y1) for f in frags]
    its += [_It("b", t, *t.caja) for t in tablas]
    flotantes: list[FiguraM] = []
    for fg in figuras:
        en_celda = getattr(fg, "en_tabla", -1) >= 0
        solapa = en_celda or getattr(fg, "transparente", False) or any(_inter(fg.caja, (f.x0, f.y0, f.x1, f.y1))
                     > 0.3 * (f.x1 - f.x0) * (f.y1 - f.y0) for f in frags)
        if not solapa:                  # figuras que se pisan entre sí: en línea se apilarían y correrían todo lo de abajo
            solapa = any(o is not fg and _inter(fg.caja, o.caja) > 0.3 * min(_area(fg.caja), _area(o.caja))
                         for o in figuras)
        if solapa:
            flotantes.append(FiguraM(figura=fg, ancho=(fg.caja[2] - fg.caja[0]) * esc,
                                     alto=(fg.caja[3] - fg.caja[1]) * esc,
                                     x=fg.caja[0] * esc, y0=fg.caja[1] * esc, flotante=True))
        else:
            its.append(_It("f", fg, *fg.caja))

    ancho_pt = pagina.ancho * esc
    alto_pt = pagina.alto * esc
    todos = its + [_It("f", f.figura, *f.figura.caja) for f in flotantes]
    if todos:
        izqs = sorted(i.x0 for i in todos)
        ders = sorted(i.x1 for i in todos)
        k = max(0, int(0.03 * len(todos)))
        izq_px = izqs[min(k, len(izqs) - 1)]
        der_px = ders[max(0, len(ders) - 1 - k)]
        top_px = min(i.y0 for i in todos)
        bot_px = max(i.y1 for i in todos)
    else:
        izq_px, der_px, top_px, bot_px = 0.0, pagina.ancho, 0.0, 0.0
    m_izq = min(_MARGEN_MAX_PT, max(_MARGEN_MIN_PT, izq_px * esc))
    m_der = min(_MARGEN_MAX_PT, max(_MARGEN_MIN_PT, ancho_pt - der_px * esc))
    if ancho_pt - m_izq - m_der < 0.3 * ancho_pt:
        m_izq = m_der = 56.7
    m_sup = min(_MARGEN_MAX_PT, max(_MARGEN_MIN_PT, top_px * esc))
    # contenido que llega casi al pie: sin margen inferior, para que la deriva de las tablas no
    # empuje el último bloque a otra página; con aire debajo, un margen normal
    m_inf = 0.0 if alto_pt - bot_px * esc < 72.0 else _MARGEN_MIN_PT
    ext = (m_izq / esc, (ancho_pt - m_der) / esc)

    ctx = _Ctx(esc=esc, em=em)
    elementos = _region(its, ext, ctx, 0)
    en_col = any(getattr(fg, "entera", False) for fg in figuras)
    elementos, sueltas = _flotar_figuras_de_fila(elementos, en_col)
    flotantes += sueltas
    fin_flujo = max((e.y0 + e.alto for e in elementos), default=0.0)
    if en_col and _entera_ancla_activa() and alto_pt - fin_flujo >= _HOLGURA_ANCLA_PT:
        elementos, ancladas = _anclar_enteras(elementos)       # decima vuelta: la entera no puede empujar el texto
        flotantes += ancladas
    if elementos:                       # el margen superior es el arriba de la 1.ª caja
        m_sup = min(_MARGEN_MAX_PT, max(_MARGEN_MIN_PT, min(e.y0 for e in elementos)))
    _afinar_interlineados(elementos)
    _rellenar_franjas(elementos, prep.franjas, esc, m_izq, ancho_pt - m_der, pagina.lineas)
    _asignar_antes(elementos, m_sup)
    _marcar_rodeo(flotantes, elementos, m_izq, ancho_pt - m_izq - m_der, pagina.lineas, esc, alto_pt, m_inf)
    _caber_enteras_en_flujo(elementos, alto_pt, m_inf)
    reglas = _reglas_sueltas(prep, elementos, pagina.ancho, ext)
    if reglas:
        for r in reglas:
            k = sum(1 for e in elementos if e.y0 <= r.y0)
            elementos.insert(k, r)
        _asignar_antes(elementos, m_sup)
    fin = max((e.y0 + e.alto for e in elementos), default=0.0)       # lo que de verdad llega más abajo (con reglas)
    if alto_pt - fin < 72.0:
        m_inf = 0.0
    return Maqueta(ancho=ancho_pt, alto=alto_pt, margen_izq=m_izq, margen_der=m_der,
                   margen_sup=m_sup, margen_inf=m_inf, elementos=elementos,
                   flotantes=flotantes, muestras=muestras)
