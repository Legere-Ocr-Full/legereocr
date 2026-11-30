"""Texto de una página PDF NATIVA para el SVG/PDF vectorial ``mixto``, tomado del PROPIO PDF carácter a carácter.

El ``Documento`` de Legere ya trae las líneas nativas, pero una vez des-guionadas (la palabra partida «incre-|mentally»
vuelve entera, con la caja de la cabeza) y sin la fuente. Para dibujar de nuevo la página hace falta lo contrario: lo que
pdfium da por carácter, exacto. Aquí se leen, sin estimar nada:

- el renglón de pdfium (las dos mitades de una palabra partida quedan cada una en su renglón, con su guion);
- la posición de cada palabra (origen de su primer carácter y fin de su avance) y su línea base;
- la fuente de cada carácter (nombre y banderas) -> familia base-14 (Times / Helvetica / Courier), negrita y cursiva;
- el tamaño real (``Tf`` por la matriz del texto) y el color de relleno.

Una palabra se parte en CORRIDAS cuando cambia la fuente, el tamaño o la línea base (superíndices, subíndices, una
cursiva en medio de la palabra). Sin geometría fiable (página girada, error de pdfium) devuelve ``None`` y el mixto
sigue con las líneas del ``Documento``.
"""

from __future__ import annotations

import ctypes
import math
import re
from dataclasses import dataclass

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from legereocr.tipos import Linea, Palabra

__all__ = ["CorridaNativa", "lineas_fieles", "clase_de_fuente"]

_BANDERA_ANCHO_FIJO = 1
_BANDERA_SERIF = 2
_BANDERA_CURSIVA = 64
_BANDERA_NEGRITA_FORZADA = 0x40000

_MONO = re.compile(r"cour|mono|consol|typewriter|lucidacon|cmtt|inconsolata|menlo|fixed|terminal", re.I)
_SANS = re.compile(r"arial|helvet|calibri|verdana|tahoma|segoe|sans|gothic|myriad|frutiger|futura|univers|roboto|"
                   r"open ?sans|lato|cmss|trebuchet", re.I)
_SERIF = re.compile(r"times|roman|georgia|garamond|palatino|minion|cambria|bookman|century|serif|cmr|cmti|cmbx|cmsl|"
                    r"nimbusrom|libertin|charter|baskerville|didot|bodoni|utopia|stix|book antiqua|constantia", re.I)
_NEGRITA = re.compile(r"bold|black|heavy|semibold|demi|-bd\b|,bd\b|cmbx|extrabold", re.I)
_CURSIVA = re.compile(r"italic|oblique|ital\b|-it\b|,it\b|cmti|cmsl|slanted", re.I)
_PREFIJO_SUBCONJUNTO = re.compile(r"^[A-Z]{6}\+")

_TAM_MIN_PT = 1.0
_CORTE_COLUMNA_EM = 2.5          # un hueco mayor entre palabras de un renglón de pdfium lo parte (columnas, tabuladores)
_RASGO_CAMBIO_BASE = 0.12        # cambio de línea base (en tamaños de letra) que abre otra corrida
_SALTOS = frozenset("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
_ESPACIOS = frozenset(" \t\xa0")


@dataclass
class CorridaNativa:
    """Un trozo de palabra con una sola fuente, tamaño y línea base. Coordenadas en px de la imagen de la página."""

    texto: str
    x: float                   # origen del primer carácter
    y_base: float              # línea base
    ancho: float               # del origen al fin del avance del último carácter
    tam_pt: float
    familia: str               # sans | serif | mono
    negrita: bool
    cursiva: bool
    color: tuple               # BGR
    espacio_antes: bool        # abre una palabra que no es la primera del renglón (lleva un espacio delante al extraer)


def clase_de_fuente(nombre: str, banderas: int, peso: int = 0) -> tuple[str, bool, bool]:
    """``(familia, negrita, cursiva)`` base-14 de una fuente del PDF por su nombre y banderas de descriptor."""
    limpio = _PREFIJO_SUBCONJUNTO.sub("", nombre or "")
    if _MONO.search(limpio) or (banderas & _BANDERA_ANCHO_FIJO and not _SERIF.search(limpio) and not _SANS.search(limpio)):
        familia = "mono"
    elif _SANS.search(limpio):
        familia = "sans"
    elif _SERIF.search(limpio) or banderas & _BANDERA_SERIF:
        familia = "serif"
    else:
        familia = "sans"
    negrita = bool(_NEGRITA.search(limpio)) or bool(banderas & _BANDERA_NEGRITA_FORZADA) or peso >= 600
    cursiva = bool(_CURSIVA.search(limpio)) or bool(banderas & _BANDERA_CURSIVA)
    return familia, negrita, cursiva


class _Car:
    __slots__ = ("c", "caja", "ox", "oy", "tam", "fam", "neg", "cur", "color", "ancho_fin")

    def __init__(self, c, caja, ox, oy, tam, fam, neg, cur, color):
        self.c, self.caja, self.ox, self.oy, self.tam = c, caja, ox, oy, tam
        self.fam, self.neg, self.cur, self.color = fam, neg, cur, color
        self.ancho_fin = None


def _marcar_fin(textpage, i: int, salida: list, x, y, ox: float, base_h: float, oy: float) -> None:
    """Si el separador ``i`` sigue a un carácter, su origen es donde acaba el avance de ese carácter."""
    if not salida or not isinstance(salida[-1], _Car) or salida[-1].ancho_fin is not None:
        return
    if pdfium_c.FPDFText_GetCharOrigin(textpage, i, ctypes.byref(x), ctypes.byref(y)):
        previo = salida[-1]
        fin = x.value - ox
        if previo.caja[0] <= fin <= previo.caja[2] + 2.0 * previo.tam:
            previo.ancho_fin = fin


def _leer_caracteres(textpage, n: int, base_w: float, base_h: float, ox: float, oy: float,
                     capas=None) -> list | None:
    """Caracteres visibles de la página como ``_Car`` o separadores (``"\\n"`` / ``" "``); None si algo no cuadra."""
    from legereocr.ingesta.pdf import _RARO_RE, _es_oculto

    memo: dict = {}
    salida: list = []
    objeto_previo, oculto = None, False
    x = ctypes.c_double()
    y = ctypes.c_double()
    mat = pdfium_c.FS_MATRIX()
    buf = ctypes.create_string_buffer(256)
    banderas = ctypes.c_int(0)
    r8, g8, b8, a8 = (ctypes.c_uint() for _ in range(4))
    for i in range(n):
        o = pdfium_c.FPDFText_GetUnicode(textpage, i)
        c = chr(o)
        if c in _SALTOS:
            _marcar_fin(textpage, i, salida, x, y, ox, base_h, oy)
            salida.append("\n")
            continue
        if c in _ESPACIOS:
            _marcar_fin(textpage, i, salida, x, y, ox, base_h, oy)
            salida.append(" ")
            continue
        corte = c in ("\x02", "￾")
        if corte:                               # guion de fin de renglón que pdfium marca: guion visible y salto
            c = "-"
        elif _RARO_RE.search(c):
            continue
        objeto = pdfium_c.FPDFText_GetTextObject(textpage, i)
        direccion = ctypes.cast(objeto, ctypes.c_void_p).value if objeto else None
        if direccion is not None and direccion != objeto_previo:
            objeto_previo = direccion
            # capas apagadas: el mismo filtro de la ingesta (``ingesta.pdf._filtro_capas``)
            oculto = _es_oculto(textpage, i, objeto) or (capas is not None and capas.oculto(objeto, direccion))
        if direccion is not None and oculto:
            continue
        if abs(pdfium_c.FPDFText_GetCharAngle(textpage, i)) > 0.05:
            continue                            # texto girado: no se redibuja (se queda en el calco)
        l, b, r, t = textpage.get_charbox(i)
        if not (ox <= l <= ox + base_w and oy <= b <= oy + base_h):
            continue
        if not pdfium_c.FPDFText_GetCharOrigin(textpage, i, ctypes.byref(x), ctypes.byref(y)):
            return None
        if pdfium_c.FPDFText_GetMatrix(textpage, i, ctypes.byref(mat)):
            escala = math.sqrt(abs(mat.a * mat.d - mat.b * mat.c)) or 1.0
        else:
            escala = 1.0
        tam = pdfium_c.FPDFText_GetFontSize(textpage, i) * escala
        if tam < _TAM_MIN_PT:
            continue
        pdfium_c.FPDFText_GetFontInfo(textpage, i, buf, 256, ctypes.byref(banderas))
        clave = (buf.value, banderas.value, pdfium_c.FPDFText_GetFontWeight(textpage, i))
        if clave not in memo:
            memo[clave] = clase_de_fuente(buf.value.decode("latin-1", "replace"), banderas.value, 0)
        fam, neg, cur = memo[clave]
        if pdfium_c.FPDFText_GetFillColor(textpage, i, r8, g8, b8, a8):
            color = (int(b8.value), int(g8.value), int(r8.value))
        else:
            color = (20, 20, 20)
        caja = (l - ox, base_h - (t - oy), r - ox, base_h - (b - oy))
        salida.append(_Car(c, caja, x.value - ox, base_h - (y.value - oy), tam, fam, neg, cur, color))
        if corte:
            salida.append("\n")
    return salida


def _renglones(items: list) -> list[list]:
    """Parte la lista de caracteres y separadores en renglones de pdfium, y estos en columnas si hay un hueco grande."""
    renglones: list[list] = [[]]
    for it in items:
        if it == "\n":
            if renglones[-1]:
                renglones.append([])
            continue
        renglones[-1].append(it)
    return [r for r in renglones if any(isinstance(i, _Car) for i in r)]


def _palabras(renglon: list) -> list[list]:
    """Palabras del renglón (listas de ``_Car``) con el carácter o separador que las cierra al final de cada una."""
    palabras: list[list] = []
    actual: list = []
    for it in renglon:
        if it == " ":
            if actual:
                palabras.append(actual)
                actual = []
            continue
        actual.append(it)
    if actual:
        palabras.append(actual)
    return palabras


def _fin_de_avance(palabra: list, siguiente) -> float:
    """Dónde acaba el avance de la palabra: el origen del carácter que sigue en la misma línea base, o su borde."""
    ult = palabra[-1]
    if ult.ancho_fin is not None and ult.ancho_fin >= ult.caja[0]:
        return ult.ancho_fin
    if siguiente is not None and abs(siguiente.oy - ult.oy) < 0.5 * ult.tam and siguiente.ox >= ult.ox:
        return min(siguiente.ox, ult.caja[2] + 0.25 * ult.tam)
    return ult.caja[2]


def _corridas_de(palabra: list, fin: float) -> list[tuple[list, float]]:
    """Corridas de una palabra: ``[(caracteres, fin de avance)]``."""
    corridas: list[list] = []
    for car in palabra:
        if corridas:
            p = corridas[-1][-1]
            if ((car.fam, car.neg, car.cur) == (p.fam, p.neg, p.cur) and abs(car.tam - p.tam) <= 0.03 * p.tam
                    and abs(car.oy - p.oy) <= _RASGO_CAMBIO_BASE * p.tam):
                corridas[-1].append(car)
                continue
        corridas.append([car])
    return [(c, corridas[k + 1][0].ox if k + 1 < len(corridas) else fin) for k, c in enumerate(corridas)]


def lineas_fieles(ruta, indice: int, ancho_px: float, alto_px: float) -> list[tuple[Linea, list[CorridaNativa]]] | None:
    """Renglones de la página ``indice`` del PDF ``ruta`` en px de una imagen de ``ancho_px`` x ``alto_px``.

    Devuelve ``[(Linea, corridas)]``; la ``Linea`` trae sus palabras con caja (para la máscara y los filtros del mixto) y
    las corridas traen la fuente, el tamaño y la posición exactos. ``None`` si no se puede (sin ruta, cifrado, página
    girada, error de pdfium): el llamador cae a las líneas del ``Documento``."""
    if not ruta or not isinstance(ruta, (str, bytes)) and not hasattr(ruta, "__fspath__"):
        return None
    from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM, _abrir, _filtro_capas, marco_pagina

    try:
        with _BLOQUEO_PDFIUM:
            doc = _abrir(ruta)
            try:
                pagina_pdf = doc[indice]
                rotacion, base_w, base_h, ox, oy = marco_pagina(pagina_pdf)
                if rotacion or base_w <= 0 or base_h <= 0:
                    return None
                capas = _filtro_capas(ruta, indice, None, pagina_pdf)   # CapaIndeterminada: el camino de siempre
                textpage = pagina_pdf.get_textpage()
                try:
                    items = _leer_caracteres(textpage, textpage.count_chars(), base_w, base_h, ox, oy, capas)
                finally:
                    textpage.close()
            finally:
                doc.close()
    except Exception:  # noqa: BLE001 - un extra: ante cualquier fallo, el camino de siempre
        return None
    if not items:
        return None
    ex, ey = ancho_px / base_w, alto_px / base_h
    salida = []
    for renglon in _renglones(items):
        # columnas: un renglón de pdfium que cruza un hueco grande son dos renglones visuales
        trozos: list[list] = [[]]
        previo = None
        for pal in _palabras(renglon):
            if previo is not None and pal[0].ox - previo[-1].caja[2] > _CORTE_COLUMNA_EM * pal[0].tam:
                trozos.append([])
            trozos[-1].append(pal)
            previo = pal
        for pals in trozos:
            if not pals:
                continue
            linea = _linea(pals, ex, ey)
            if linea is not None:
                salida.append(linea)
    return salida or None


def _linea(pals: list[list], ex: float, ey: float):
    corridas: list[CorridaNativa] = []
    palabras: list[Palabra] = []
    for k, pal in enumerate(pals):
        siguiente = pals[k + 1][0] if k + 1 < len(pals) else None
        fin = _fin_de_avance(pal, siguiente)
        caja = (min(c.caja[0] for c in pal) * ex, min(c.caja[1] for c in pal) * ey,
                max(c.caja[2] for c in pal) * ex, max(c.caja[3] for c in pal) * ey)
        texto = "".join(c.c for c in pal)
        if caja[2] <= caja[0] or caja[3] <= caja[1]:
            continue
        palabras.append(Palabra(texto=texto, caja=caja, confianza=1.0))
        for j, (cars, fin_c) in enumerate(_corridas_de(pal, fin)):
            p0 = cars[0]
            corridas.append(CorridaNativa(
                texto="".join(c.c for c in cars), x=p0.ox * ex, y_base=p0.oy * ey,
                ancho=max((fin_c - p0.ox) * ex, 0.1), tam_pt=p0.tam, familia=p0.fam, negrita=p0.neg,
                cursiva=p0.cur, color=p0.color, espacio_antes=(j == 0 and len(palabras) > 1)))
    if not palabras:
        return None
    caja = (min(p.caja[0] for p in palabras), min(p.caja[1] for p in palabras),
            max(p.caja[2] for p in palabras), max(p.caja[3] for p in palabras))
    return Linea(texto=" ".join(p.texto for p in palabras), caja=caja, confianza=1.0, palabras=palabras), corridas
