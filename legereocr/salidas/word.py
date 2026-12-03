"""Exportación a Word (.docx): render de la ``Maqueta`` de cada página.

La promesa: volver el escaneo a algo como su Word original. La geometría (márgenes,
bandas lado a lado, párrafos con alineación/sangrías/interlineado exacto, tamaño y
negrita por tramo, tabuladores) la decide ``maqueta.maquetar`` sin tocar ``docx``;
este módulo solo la vuelca: una sección por página con su tamaño real, Arial, tablas
nativas, figuras en línea con su tamaño exacto (flotantes solo si se solapan con texto).

Las tablas y figuras vienen de ``tablas_doc`` / ``figuras_doc`` cuando están
implementadas; si no, de ``estructura_tabla`` y del extractor de regiones visuales.

``python-docx`` es dependencia OPCIONAL (extra ``word``): import perezoso con receta si falta.
"""
from __future__ import annotations
from .. import _entorno


import copy
import dataclasses
import io
import logging
import math
import os
import threading
from pathlib import Path

from ._destino import verificar_destino

from legereocr.salidas._origen import comprobar_imagenes_de_anonimizado, comprobar_no_es_origen
from legereocr.salidas._xml import texto_xml
from legereocr.salidas.maqueta import (_FUENTE_PAGINA, Banda, FiguraM, Maqueta, Parrafo, Regla, TablaM, maquetar,
                                       preparar, segmentos_de_tamanos)
from legereocr.salidas.word_tablas import agregar_tabla
from legereocr.tipos import Documento

__all__ = ["documento_a_word"]

_FAMILIA = "Arial"


class _DictPorHilo(threading.local):
    """Diccionario del documento EN CURSO, uno por hilo: dos ``documento_a_word`` a la vez en hilos distintos no se pisan
    los títulos ni las fuentes (D4-8: con un ``dict`` del módulo, el Word de un hilo heredaba los títulos y los nombres de
    fuente del otro). ``documento_a_word`` no cede el hilo a mitad, así que un hilo es un documento."""

    def __init__(self) -> None:
        self.d: dict = {}

    def get(self, clave, defecto=None):
        return self.d.get(clave, defecto)

    def clear(self) -> None:
        self.d.clear()

    def update(self, otro) -> None:
        self.d.update(otro)

    def keys(self):
        return self.d.keys()

    def __getitem__(self, clave):
        return self.d[clave]

    def __setitem__(self, clave, valor) -> None:
        self.d[clave] = valor

    def __contains__(self, clave) -> bool:
        return clave in self.d

    def __len__(self) -> int:
        return len(self.d)

    def __bool__(self) -> bool:
        return bool(self.d)


_FUENTES_CON_ALT = _DictPorHilo()      # fuente no clon usada en el documento en curso -> (alternativa, clase) para w:altName
_FAMILIA_SERIF = "Times New Roman"      # páginas con remates (métrica Times, como Liberation Serif en LibreOffice)
_FAMILIA_MONO = "Courier New"          # métrica 0.6 em (Liberation Mono en LibreOffice)


def _docx():
    try:
        import docx
    except ImportError as exc:                       # dependencia opcional
        raise ImportError(
            "la exportación a Word necesita python-docx (dependencia opcional): "
            "instálalo con  pip install python-docx  (extra word)"
        ) from exc
    return docx


# ----------------------------------------------------------------------------
# Fuentes de datos de la página (tablas y figuras)
# ----------------------------------------------------------------------------

def _tablas_de_pagina(pagina, imagen) -> list:
    """Tablas a dibujar (las dudosas quedan como texto: su contenido no se revuelve en celdas)."""
    from legereocr.salidas.tablas_doc import tablas_de_pagina

    return [t for t in tablas_de_pagina(pagina, imagen) if not t.dudosa]


def _figuras_de_pagina(pagina, imagen, tablas, modelos_dir, perfil, ruta_pdf=None, **extra) -> list:
    """``FiguraDoc`` de la página (logos, sellos, firmas, fotos), fuera de las tablas salvo las
    pequeñas que viven en una celda (``en_tabla``)."""
    from legereocr.salidas.figuras_doc import figuras_de_pagina

    if imagen is None and ruta_pdf is None:
        return []
    fuente = (str(ruta_pdf), pagina.indice) if ruta_pdf else None
    try:
        figs = figuras_de_pagina(pagina, imagen, [t.caja for t in tablas],
                                 modelos_dir=modelos_dir, perfil=perfil, fuente_pdf=fuente, **extra)
        if pagina.diagnostico and pagina.diagnostico.get("sellos"):
            from legereocr.sellos import texto_alternativo
            for fg in figs:
                if fg.clase == "sello":
                    fg.alt = texto_alternativo(pagina.diagnostico["sellos"], fg.caja)
        return figs
    except Exception:                                # opcional: sin figuras
        return []


_HOLGURA_LETRAS_ENTERA = 15   # letras que pueden quedar mas abajo de un tamano con la figura entera que sin ella


def _letras_por_tamano(elementos, salida: list) -> None:
    """``[(tamano pt, letras)]`` de cada tramo de texto de una maqueta (bandas incluidas)."""
    from legereocr.salidas.maqueta import Banda, Parrafo

    for e in elementos:
        if isinstance(e, Parrafo):
            for r in e.renglones:
                for x in r.tramos:
                    n = len(x.texto.strip())
                    if n:
                        salida.append((x.tam, n))
        elif isinstance(e, Banda):
            for c in e.columnas:
                _letras_por_tamano(c.elementos, salida)


def _cubre(f, g, frac: float = 0.5) -> bool:
    """La figura ``f`` cubre al menos ``frac`` del area de la figura ``g``."""
    a, b = f.caja, g.caja
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return w > 0 and h > 0 and w * h >= frac * area


def _entera_aceptable(pagina, imagen, esc, tablas, con, sin, casillas=None, preparadas=None) -> bool:
    """Novena vuelta: la figura entera solo se queda si NO empeora la pagina frente a salir sin ella: ninguna figura (firma,
    sello, logo, foto) de la salida sin ella queda sin cubrir, y no hay mas letras por debajo de cada tamano (4.5 a 9.5 pt) que sin ella, con una holgura de
    ``_HOLGURA_LETRAS_ENTERA`` letras (un parrafo comprimido a letra diminuta junto a la figura).
    ``preparadas`` (dict, decima vuelta): recibe las medidas de la pagina con (``"con"``) y sin (``"sin"``) la figura entera, para que la
    pasada definitiva no las repita."""
    for g in sin:
        if not any(_cubre(f, g) for f in con):
            return False
    try:
        cas = casillas if casillas is not None else _casillas_de_pagina(pagina, imagen)
        p0 = preparar(pagina, tablas, sin, esc=esc, imagen=imagen, casillas=cas)
        p1 = preparar(pagina, tablas, con, esc=esc, imagen=imagen, casillas=cas)
        m0 = maquetar(pagina, tablas, sin, esc=esc, imagen=imagen, casillas=cas, preparada=p0)
        m1 = maquetar(pagina, tablas, con, esc=esc, imagen=imagen, casillas=cas, preparada=p1)
        if preparadas is not None:
            preparadas["sin"], preparadas["con"] = p0, p1
    except Exception:                                  # sin poder medirlo no se arriesga
        return False
    l0, l1 = [], []
    _letras_por_tamano(m0.elementos, l0)
    _letras_por_tamano(m1.elementos, l1)
    # letras que quedan por debajo de cada tamano: con la figura entera no pueden ser mas (con una holgura de renglon)
    for umbral in (4.5, 5.5, 6.5, 7.5, 8.5, 9.5):
        if sum(n for t, n in l1 if t < umbral) > sum(n for t, n in l0 if t < umbral) + _HOLGURA_LETRAS_ENTERA:
            return False
    return True


_PAPELES = ((612.0, 792.0), (595.3, 841.9), (612.0, 1008.0), (612.3, 935.4))   # carta, A4, legal, oficio 216x330 mm
_PAPELES_PIXELES = _PAPELES + ((419.5, 595.3),)                    # + A5: misma proporción que A4
_DPIS_COMUNES = (72, 96, 100, 120, 150, 200, 240, 300, 400, 600)
_LADO_MAX_PT = 1500.0                                               # Word no admite páginas > 22 in


def _casillas_de_pagina(pagina, imagen) -> list:
    """Casillas de la página: las del diagnóstico si el pipeline ya las midió, si no las detecta."""
    previas = pagina.diagnostico.get("casillas") if pagina.diagnostico else None
    if previas is not None:
        return previas
    if imagen is None:
        return []
    try:
        from legereocr.casillas import detectar_casillas

        return detectar_casillas(imagen, lineas=pagina.lineas)
    except Exception:  # noqa: BLE001 - las casillas son un extra: nunca tumban el Word
        return []


def _papel_por_pixeles(tam_px: tuple[int, int] | None) -> tuple[float, float] | None:
    """Papel (corto, largo en pt) cuyo tamaño a una resolución de escáner común (72-600 ppp) coincide con
    el de la imagen ORIGINAL (± 1.5 %). A4 y A5 tienen la misma proporción: solo los píxeles los distinguen."""
    if not tam_px or min(tam_px) <= 0:
        return None
    corto, largo = sorted(tam_px)
    for c, l in _PAPELES_PIXELES:
        for dpi in _DPIS_COMUNES:
            if (abs(corto / (c * dpi / 72.0) - 1.0) <= 0.015
                    and abs(largo / (l * dpi / 72.0) - 1.0) <= 0.015):
                return c, l
    return None


def _factor(pagina, es_pdf: bool = True, tam_original: tuple[int, int] | None = None) -> float:
    """px de la imagen corregida → pt.

    Un PDF trae el tamaño real de la página. Una imagen suelta no: su resolución es una suposición
    (300 ppp) y la página saldría de un tamaño arbitrario (con él, también el tamaño de fuente).
    Si los píxeles de la imagen original son los de un papel normal a una resolución de escáner común
    se toma ese papel (así A5 no sale A4); si no, si la proporción es la de un papel normal se toma ese
    papel; si no, se acota el lado mayor.
    """
    from legereocr.salidas.pdf_transcrito import _factor_pt

    esc = _factor_pt(pagina)
    if pagina.ancho <= 0 or pagina.alto <= 0:
        return esc
    if es_pdf:                                   # Word no admite páginas > 22 in: un PDF enorme se reduce
        return min(esc, _LADO_MAX_PT / max(pagina.ancho, pagina.alto))
    corto, largo = sorted((pagina.ancho, pagina.alto))
    papel = _papel_por_pixeles(tam_original)
    if papel is not None:
        return papel[0] / corto
    prop = largo / corto
    for c, l in _PAPELES:
        if abs(prop / (l / c) - 1.0) <= 0.025:
            return c / corto
    return min(esc, _LADO_MAX_PT / largo)


# ----------------------------------------------------------------------------
# Render docx
# ----------------------------------------------------------------------------

def _qn(nombre):
    from docx.oxml.ns import qn

    return qn(nombre)


def _marca_pequena(parrafo, tam_medio_pt: float = 1.0) -> None:
    """Tamaño de la marca de párrafo (cuenta para la altura de la línea)."""
    from docx.oxml import OxmlElement

    pPr = parrafo._p.get_or_add_pPr()
    for viejo in pPr.findall(_qn("w:rPr")):
        pPr.remove(viejo)
    rPr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz")
    sz.set(_qn("w:val"), str(int(round(tam_medio_pt * 2))))
    rPr.append(sz)
    sect = pPr.find(_qn("w:sectPr"))
    if sect is not None:
        sect.addprevious(rPr)
    else:
        pPr.append(rPr)


def _minimo(parrafo, alto_pt: float = 1.0) -> None:
    """Párrafo vacío de altura EXACTA ``alto_pt`` (espaciador o cierre de celda)."""
    from docx.enum.text import WD_LINE_SPACING
    from docx.shared import Pt

    pf = parrafo.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(0)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(max(0.5, alto_pt))
    _marca_pequena(parrafo)


class _Destino:
    """Cuerpo del documento o celda: párrafos y tablas en orden, sin párrafos huérfanos."""

    def __init__(self, contenedor, es_celda: bool):
        self.cont = contenedor
        self.es_celda = es_celda
        self.libre = contenedor.paragraphs[0] if es_celda else None
        self.ultimo_tabla = False
        self.deuda = 0.0        # pt que lo anterior (una tabla más alta que su caja) ya se comió del espacio siguiente

    def neto(self, antes_pt: float) -> float:
        """``antes_pt`` menos la deuda pendiente (nunca negativo): la y absoluta del siguiente elemento no se corre."""
        quita = min(max(0.0, antes_pt), self.deuda)
        self.deuda -= quita
        return antes_pt - quita

    def parrafo(self):
        self.ultimo_tabla = False
        if self.libre is not None:
            p, self.libre = self.libre, None
            return p
        return self.cont.add_paragraph()

    def espaciador(self, alto_pt: float) -> None:
        if alto_pt > 0.5:
            _minimo(self.parrafo(), alto_pt)

    def antes_de_tabla(self, antes_pt: float) -> None:
        antes_pt = self.neto(antes_pt)
        if self.libre is not None:
            if antes_pt > 0.5:
                _minimo(self.parrafo(), antes_pt)
            else:
                self.libre._p.getparent().remove(self.libre._p)
                self.libre = None
        else:
            self.espaciador(antes_pt)

    def cerrar(self) -> None:
        if self.libre is not None:
            _minimo(self.libre)
            self.libre = None
        elif self.ultimo_tabla:
            _minimo(self.cont.add_paragraph())


def _alineacion(nombre: str):
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    return {"izq": WD_ALIGN_PARAGRAPH.LEFT, "centro": WD_ALIGN_PARAGRAPH.CENTER,
            "der": WD_ALIGN_PARAGRAPH.RIGHT, "just": WD_ALIGN_PARAGRAPH.JUSTIFY}[nombre]


def _escala_caracter(run, escala: float) -> None:
    """Ancho de carácter (``w:w``, porcentaje): comprime Arial hacia la fuente original."""
    from docx.oxml import OxmlElement

    rpr = run._r.get_or_add_rPr()
    w = OxmlElement("w:w")
    w.set(_qn("w:val"), str(int(round(escala * 100))))
    rpr.insert_element_before(w, "w:kern", "w:position", "w:sz", "w:szCs", "w:highlight",
                              "w:u", "w:effect", "w:bdr", "w:shd", "w:fitText", "w:vertAlign",
                              "w:rtl", "w:cs", "w:em", "w:lang", "w:eastAsianLayout",
                              "w:specVanish", "w:oMath")


_HOLGURA_TABS_MAX_PT = 12.0


def _holgura_tabs(p: Parrafo, ancho_pt: float) -> float:
    """Puntos que el último trozo de un renglón con tabuladores se pasa del ancho de la celda (0 si cabe).

    Arial es algo más ancho que la letra original y el renglón de más que Word abre al llegar al borde
    empujaría el resto de la celda (y la página). Con ``ancho_pt`` = 0 (fuera de celda) no se toca nada.
    """
    if ancho_pt <= 0 or not p.tabuladores:
        return 0.0
    from legereocr.salidas.maqueta import _ancho_arial

    mayor = 0.0
    for renglon in p.renglones:
        ancho, hay_tab = 0.0, False
        for t in renglon.tramos:
            texto = t.texto
            if "	" in texto:                      # el tabulador puede ir dentro del texto del tramo
                hay_tab, ancho = True, 0.0
                texto = texto.rsplit("	", 1)[1]
            ancho += _ancho_arial(texto, t.negrita, t.mono, t.serif, t.cursiva) * t.tam * t.escala
        if not hay_tab:
            continue
        exceso = p.tabuladores[-1][0] + ancho - (ancho_pt - p.sangria_der)
        if exceso > -1.0:
            mayor = max(mayor, min(_HOLGURA_TABS_MAX_PT, exceso + 2.0))
    return mayor


_NIVELES_TITULO = _DictPorHilo()     # texto normalizado del título -> nivel 1..6 (del documento en curso, por hilo)


def _niveles_de_titulos(maquetas) -> dict[str, int]:
    """Nivel de título (1..6) por texto con la escala de TODO el documento (``post/titulos``).

    Candidato: párrafo suelto de la página (no de tabla ni banda) de uno o dos renglones, corto, sin punto
    ni dos puntos final, mayor que el cuerpo o todo en negrita. El tamaño relativo es el de sus tramos
    sobre la mediana de los párrafos de cuerpo del documento.
    """
    from statistics import median

    from legereocr.post.titulos import Observacion, construir

    sueltos = [e for m in maquetas for e in m.elementos if isinstance(e, Parrafo)]
    tams = [max(t.tam for r in e.renglones for t in r.tramos if t.texto)
            for e in sueltos if len(e.renglones) >= 3 and any(t.texto for r in e.renglones for t in r.tramos)]
    if not tams:
        tams = [t.tam for e in sueltos for r in e.renglones for t in r.tramos if t.texto]
    if not tams:
        return {}
    cuerpo = median(tams)
    vistos = []
    for e in sueltos:
        if len(e.renglones) > 2:
            continue
        tramos = [t for r in e.renglones for t in r.tramos if t.texto.strip()]
        texto = " ".join(e.texto().split())
        if not tramos or not (2 <= len(texto) <= 90) or texto[-1] in ".:;,":
            continue
        ratio = max(t.tam for t in tramos) / cuerpo
        negrita = all(t.negrita for t in tramos)
        if ratio > 1.12 or (negrita and len(texto.split()) <= 12):
            vistos.append(Observacion(texto, ratio, negrita))
    if not vistos:
        return {}
    escala = construir(vistos)
    return {o.texto: escala.nivel(o.texto, o.ratio, o.negrita) for o in vistos}


def _estilo_de_titulo(documento, nivel: int):
    """``Heading n`` con la apariencia de Normal: el aspecto lo fijan los tramos y el párrafo."""
    from docx.oxml import OxmlElement
    from docx.shared import Pt, RGBColor

    estilo = documento.styles[f"Heading {nivel}"]
    if getattr(estilo, "_legere_listo", False):
        return estilo
    estilo.font.name = _FAMILIA
    estilo.font.bold = False
    estilo.font.italic = False
    estilo.font.color.rgb = RGBColor(0, 0, 0)
    estilo.font.size = Pt(10)
    rf = estilo.element.get_or_add_rPr().find(_qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); estilo.element.get_or_add_rPr().append(rf)
    for a in ("ascii", "hAnsi", "eastAsia", "cs"):
        rf.set(_qn(f"w:{a}"), _FAMILIA)
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rf.attrib.pop(_qn(f"w:{a}"), None)
    pf = estilo.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(0)
    pf.keep_with_next = False; pf.keep_together = False
    estilo._legere_listo = True
    return estilo


def _anotar_alternativas(destino, fuentes: dict) -> None:
    """``w:altName`` de las fuentes que no son clon metrico (Word usa la alternativa si no tiene la fuente)."""
    import tempfile
    import time
    import zipfile
    from xml.sax.saxutils import quoteattr

    familia = {"serif": "roman", "sans": "swiss", "mono": "modern"}
    nuevo = "".join(f'<w:font w:name={quoteattr(n)}><w:altName w:val={quoteattr(alt)}/>'
                    f'<w:family w:val="{familia.get(cl, "auto")}"/></w:font>' for n, (alt, cl) in sorted(fuentes.items()))
    destino = Path(destino)
    # El original se lee entero y se suelta (Windows no reemplaza un archivo abierto) y el temporal es único: con el
    # nombre fijo ``<destino>.tmp`` se pisaba (y se llevaba) un archivo del usuario con ese nombre y dos escrituras
    # del mismo destino escribían el mismo temporal a la vez.
    def reintentar(fn):
        for intento in range(50):
            try:
                return fn()
            except PermissionError:   # Windows: otra escritura del mismo destino lo reemplaza o lo tiene abierto
                if intento == 49:
                    raise
                time.sleep(0.02)

    original = reintentar(destino.read_bytes)
    fd, tmp = tempfile.mkstemp(prefix=f".{destino.name}.", suffix=".tmp", dir=destino.parent)
    try:
        with os.fdopen(fd, "wb") as f, zipfile.ZipFile(io.BytesIO(original)) as zin, \
                zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as zout:
            for it in zin.infolist():
                datos = zin.read(it.filename)
                if it.filename == "word/fontTable.xml":
                    t = datos.decode("utf-8")
                    datos = t.replace("</w:fonts>", nuevo + "</w:fonts>").encode("utf-8")
                zout.writestr(it, datos)
        reintentar(lambda: os.replace(tmp, destino))
    finally:
        Path(tmp).unlink(missing_ok=True)


def _familia_del_run(run, familia: str) -> None:
    """Fuente del run en los cuatro ejes (``w:rFonts``): sin ellos Word conserva la del estilo."""
    run.font.name = familia
    rf = run._r.get_or_add_rPr().find(_qn("w:rFonts"))
    if rf is not None:
        for a in ("ascii", "hAnsi", "cs", "eastAsia"):
            rf.set(_qn(f"w:{a}"), familia)


def _escribir_parrafo(dest: _Destino, p: Parrafo, saltos: bool, ancho_pt: float = 0.0) -> None:
    from docx.enum.text import WD_LINE_SPACING, WD_TAB_ALIGNMENT
    from docx.shared import Pt

    par = dest.parrafo()
    if _NIVELES_TITULO and len(p.renglones) <= 3:
        nivel = _NIVELES_TITULO.get(" ".join(p.texto().split()))
        if nivel:
            par.style = _estilo_de_titulo(par.part.document, nivel)
    pf = par.paragraph_format
    pf.space_before = Pt(dest.neto(p.antes)); pf.space_after = Pt(0)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(p.interlineado)
    pf.left_indent = Pt(p.sangria_izq)
    pf.right_indent = Pt(p.sangria_der - _holgura_tabs(p, ancho_pt))
    if abs(p.sangria_primera) > 0.5:
        pf.first_line_indent = Pt(p.sangria_primera)
    ali = "izq" if (saltos and p.alineacion == "just") else p.alineacion
    par.alignment = _alineacion(ali)
    if p.fondo:
        _relleno_de_parrafo(par, p.fondo)
    for pos, tipo in p.tabuladores:
        pf.tab_stops.add_tab_stop(
            Pt(pos), WD_TAB_ALIGNMENT.RIGHT if tipo == "der" else WD_TAB_ALIGNMENT.LEFT)
    n = len(p.renglones)
    for k, r in enumerate(p.renglones):
        ultimo_run = None
        for t in r.tramos:
            if not t.texto:
                continue
            run = par.add_run(texto_xml(t.texto))
            run.font.size = Pt(t.tam)
            fu = _FUENTE_PAGINA.get()
            if fu is not None and (not t.mono or fu.clase == "mono"):
                if fu.nombre_word != _FAMILIA:
                    _familia_del_run(run, fu.nombre_word)
                if fu.alternativa:
                    _FUENTES_CON_ALT[fu.nombre_word] = (fu.alternativa, fu.clase)
            elif t.mono:
                _familia_del_run(run, _FAMILIA_MONO)
            elif t.serif:
                _familia_del_run(run, _FAMILIA_SERIF)
            if t.negrita:
                run.bold = True
            if t.cursiva:
                run.italic = True
            if t.color:
                _color_del_run(run, t.color)
            if abs(t.escala - 1.0) >= 0.005:
                _escala_caracter(run, t.escala)
            if t.recuadro:
                _borde_de_tramo(run)
            ultimo_run = run
        if k < n - 1 and (saltos or r.salto):
            if ultimo_run is None:
                ultimo_run = par.add_run("")
            ultimo_run.add_break()
    _enlazar_runs(par)


def _estilo_hyperlink(documento) -> None:
    """Estilo de caracter ``Hyperlink`` (azul subrayado) si el documento aun no lo trae."""
    from docx.enum.style import WD_STYLE_TYPE
    from docx.shared import RGBColor

    try:
        documento.styles["Hyperlink"]
    except KeyError:
        est = documento.styles.add_style("Hyperlink", WD_STYLE_TYPE.CHARACTER)
        est.font.color.rgb = RGBColor(0x05, 0x63, 0xC1)
        est.font.underline = True


def _enlazar_runs(par) -> None:
    """Convierte en hipervinculos (``w:hyperlink``) las URL y correos de los runs del parrafo, partiendo el run en
    el borde del enlace y conservando su formato."""
    import copy

    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement

    from legereocr.salidas.tipografia import partir_enlaces

    _estilo_hyperlink(par.part.document)
    for r in list(par._p.findall(_qn("w:r"))):
        ts = r.findall(_qn("w:t"))
        if len(ts) != 1 or (ts[0].text or "").strip() == "" or len(r) != len(ts) + len(r.findall(_qn("w:rPr"))):
            continue                                  # solo runs de texto puro (sin saltos ni tabuladores)
        trozos = partir_enlaces(ts[0].text)
        if all(d is None for _, d in trozos):
            continue
        for trozo, destino in trozos:
            nuevo = copy.deepcopy(r)
            t = nuevo.find(_qn("w:t"))
            t.text = trozo
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            if destino:
                rpr = nuevo.get_or_add_rPr()
                rs = OxmlElement("w:rStyle")
                rs.set(_qn("w:val"), "Hyperlink")
                rpr.insert(0, rs)
                h = OxmlElement("w:hyperlink")
                h.set(_qn("r:id"), par.part.relate_to(destino, RT.HYPERLINK, is_external=True))
                h.append(nuevo)
                r.addprevious(h)
            else:
                r.addprevious(nuevo)
        r.getparent().remove(r)


def _color_del_run(run, rgb) -> None:
    """Color de la tinta del run (``w:color``), solo cuando no es el negro de la pagina."""
    from docx.shared import RGBColor

    run.font.color.rgb = RGBColor(*(max(0, min(255, int(v))) for v in rgb))


def _relleno_de_parrafo(par, color: str) -> None:
    """Franja de sección: relleno del párrafo (``w:shd``), no un recorte de imagen."""
    from docx.oxml import OxmlElement
    shd = OxmlElement("w:shd")
    shd.set(_qn("w:val"), "clear")
    shd.set(_qn("w:color"), "auto")
    shd.set(_qn("w:fill"), color)
    ppr = par._p.get_or_add_pPr()
    sig = [_qn(t) for t in ("w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct",
                            "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd",
                            "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
                            "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
                            "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr",
                            "w:sectPr", "w:pPrChange")]
    destino = next((h for h in ppr if h.tag in sig), None)
    if destino is not None:
        destino.addprevious(shd)
    else:
        ppr.append(shd)


def _borde_de_tramo(run) -> None:
    """Recuadro de entrada de una línea: borde del tramo (``w:bdr``), no una línea dibujada."""
    from docx.oxml import OxmlElement

    bdr = OxmlElement("w:bdr")
    for k, v in (("val", "single"), ("sz", "6"), ("space", "1"), ("color", "auto")):
        bdr.set(_qn("w:" + k), v)
    run._r.get_or_add_rPr().append(bdr)


def _es_regla_de_texto(p: Parrafo) -> bool:
    """Un párrafo de UN renglón hecho solo de signos de separador (``-----``, ``=====``) es una regla del ticket:
    borde inferior en vez de texto (``LEGERE_SEPARADORES=0`` lo apaga)."""
    from legereocr.salidas.separadores import activo, es_separador

    return (activo() and len(p.renglones) == 1 and "	" not in p.texto() and es_separador(p.texto())
            and len(p.texto().strip()) <= 400)


def _escribir_regla(dest: _Destino, r: Regla, despues: float = 0.0) -> None:
    """Separador horizontal: párrafo de alto fijo con borde inferior."""
    from docx.oxml import OxmlElement
    from docx.shared import Pt

    par = dest.parrafo()
    _minimo(par, 1.0)
    pf = par.paragraph_format
    pf.space_before = Pt(dest.neto(r.antes))
    pf.left_indent = Pt(r.sangria_izq)
    pf.right_indent = Pt(r.sangria_der)
    if despues > 0:
        pf.space_after = Pt(despues)
    pPr = par._p.get_or_add_pPr()
    bordes = OxmlElement("w:pBdr")
    ab = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", str(max(2, int(round(r.grosor * 8))))), ("space", "0"),
                 ("color", "auto")):
        ab.set(_qn("w:" + k), v)
    bordes.append(ab)
    # el esquema exige pBdr antes de spacing/ind/jc/rPr
    ancla = next((pPr.find(_qn(n)) for n in ("w:shd", "w:tabs", "w:spacing", "w:ind", "w:jc", "w:rPr")
                  if pPr.find(_qn(n)) is not None), None)
    if ancla is not None:
        ancla.addprevious(bordes)
    else:
        pPr.append(bordes)


def _escribir_figura(dest: _Destino, f: FiguraM) -> None:
    from docx.shared import Pt

    par = dest.parrafo()
    pf = par.paragraph_format
    pf.space_before = Pt(dest.neto(f.antes)); pf.space_after = Pt(0)
    pf.left_indent = Pt(f.sangria_izq)
    par.alignment = _alineacion(f.alineacion)
    _marca_pequena(par)
    run = par.add_run()
    run.font.size = Pt(1)
    run.add_picture(io.BytesIO(f.figura.png), width=Pt(f.ancho), height=Pt(f.alto))
    _sin_distancias(run)
    _texto_alt(run, f)


def _sin_distancias(run) -> None:
    """``distT/B/L/R`` = 0 en la imagen en línea: python-docx los omite y LibreOffice toma 9 pt de
    separación a cada lado, que corre la imagen a la derecha del texto."""
    inline = run._r.find(".//" + _qn("wp:inline"))
    if inline is not None:
        for k in ("distT", "distB", "distL", "distR"):
            inline.set(k, "0")


def _texto_alt(run, f: FiguraM) -> None:
    """Texto alternativo de la figura (``descr`` de ``wp:docPr``) si trae uno."""
    alt = getattr(f.figura, "alt", "")
    if not alt:
        return
    doc_pr = run._r.find(".//" + _qn("wp:docPr"))
    if doc_pr is not None:
        doc_pr.set("descr", texto_xml(alt))      # la lectura de un renglón: sin controles, NUL ni sustitutos sueltos (D4-4)


def _hijos_cuerpo(documento) -> list:
    """Elementos del cuerpo (párrafos y tablas) sin el ``sectPr`` final."""
    return [h for h in documento.element.body.iterchildren() if h.tag != _qn("w:sectPr")]


def _n_hijos_cuerpo(documento) -> int:
    """``len(_hijos_cuerpo(documento))`` sin armar la lista (por página era cuadrático en documentos largos)."""
    cuerpo = documento.element.body
    n = len(cuerpo)
    return n - 1 if n and cuerpo[-1].tag == _qn("w:sectPr") else n


def _ultimo_parrafo(documento):
    """``documento.paragraphs[-1]`` sin construir todos los párrafos del cuerpo."""
    from docx.text.paragraph import Paragraph

    for h in reversed(documento.element.body):
        if h.tag == _qn("w:p"):
            return Paragraph(h, documento._body)
    raise IndexError("el cuerpo no tiene párrafos")


def _primer_parrafo_de_pagina(documento, n_antes: int):
    """Párrafo al que se anclan las flotantes: el PRIMER elemento de la página.

    Si la página empieza con una tabla (o no tiene nada), se crea al principio un
    párrafo mínimo: anclar al último párrafo hace que, si éste se desborda, las
    figuras (con posición relativa a la página) caigan en la página siguiente.
    """
    from docx.text.paragraph import Paragraph

    cuerpo = documento.element.body
    hay = _n_hijos_cuerpo(documento) > n_antes
    if hay and cuerpo[n_antes].tag == _qn("w:p"):
        return Paragraph(cuerpo[n_antes], documento._body)
    nuevo = documento.add_paragraph()
    _minimo(nuevo)
    if hay:
        cuerpo[n_antes].addprevious(nuevo._p)
    return nuevo


def _entera_rodeo_activo() -> bool:
    """``LEGERE_FIGURA_ENTERA_RODEO=0`` devuelve la figura entera a «detras del texto, sin ajuste» (vuelta 11)."""
    return _entorno.booleano("LEGERE_FIGURA_ENTERA_RODEO", True)


def _anclar_flotante(par, f: FiguraM, v_parrafo: float | None = None) -> None:
    """Imagen flotante detrás del texto, anclada a la página en su posición.

    ``v_parrafo``: con un valor, la altura se mide desde ARRIBA DEL PÁRRAFO ``par`` (pt, puede ser negativo) en vez de desde
    la página: la figura sigue al flujo si el texto de arriba ocupa más o menos que en el original."""
    from docx.oxml import OxmlElement
    from docx.shared import Pt

    run = par.add_run()
    run.add_picture(io.BytesIO(f.figura.png), width=Pt(f.ancho), height=Pt(f.alto))
    _texto_alt(run, f)
    inline = run._r.find(".//" + _qn("wp:inline"))
    if inline is None:
        return
    ancla = OxmlElement("wp:anchor")
    for k, v in (("distT", "0"), ("distB", "0"), ("distL", "0"), ("distR", "0"),
                 ("simplePos", "0"), ("relativeHeight", "1"), ("behindDoc", "1"),
                 ("locked", "0"), ("layoutInCell", "1"), ("allowOverlap", "1")):
        ancla.set(k, v)
    sp = OxmlElement("wp:simplePos"); sp.set("x", "0"); sp.set("y", "0")
    ancla.append(sp)
    for eje, valor in (("H", f.x), ("V", f.y0 if v_parrafo is None else v_parrafo)):
        pos = OxmlElement(f"wp:position{eje}")
        pos.set("relativeFrom", "paragraph" if (eje == "V" and v_parrafo is not None) else "page")
        off = OxmlElement("wp:posOffset")
        off.text = str(int(Pt(valor)))
        pos.append(off)
        ancla.append(pos)
    for hijo in list(inline):
        if hijo.tag in (_qn("wp:extent"), _qn("wp:effectExtent")):
            ancla.append(hijo)
    ee = ancla.find(_qn("wp:effectExtent"))
    if ee is None:
        ee = OxmlElement("wp:effectExtent")
        for k in ("l", "t", "r", "b"):
            ee.set(k, "0")
        ancla.append(ee)
    if getattr(f.figura, "entera", False) and getattr(f, "rodea", False) and _entera_rodeo_activo():
        ajuste = OxmlElement("wp:wrapSquare")          # vuelta 11: el texto de al lado rodea la figura entera, no se le monta
        ajuste.set("wrapText", "bothSides")
        ancla.append(ajuste)
    else:
        ancla.append(OxmlElement("wp:wrapNone"))
    for hijo in list(inline):
        if hijo.tag in (_qn("wp:docPr"), _qn("wp:cNvGraphicFramePr"), _qn("a:graphic")):
            ancla.append(hijo)
    inline.getparent().replace(inline, ancla)


def _escribir_banda(dest: _Destino, b: Banda, saltos: bool, esc: float) -> None:
    """Tabla de maquetación sin bordes, márgenes de celda a cero, anchos exactos."""
    from docx.oxml import OxmlElement
    from docx.shared import Pt

    dest.antes_de_tabla(b.antes)
    n = len(b.columnas)
    tabla = dest.cont.add_table(rows=1, cols=n)
    tabla.autofit = False
    tbl = tabla._tbl
    pr = tbl.tblPr
    for viejo in pr.findall(_qn("w:tblCellMar")) + pr.findall(_qn("w:tblInd")) + \
            pr.findall(_qn("w:tblLayout")):
        pr.remove(viejo)
    ind = OxmlElement("w:tblInd"); ind.set(_qn("w:w"), "0"); ind.set(_qn("w:type"), "dxa")
    pr.append(ind)
    lay = OxmlElement("w:tblLayout"); lay.set(_qn("w:type"), "fixed")
    pr.append(lay)
    mar = OxmlElement("w:tblCellMar")
    for lado in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{lado}"); e.set(_qn("w:w"), "0"); e.set(_qn("w:type"), "dxa")
        mar.append(e)
    pr.append(mar)
    for j, col in enumerate(b.columnas):
        ancho_col = max(0.0, col.ancho)           # defensivo: nunca un ancho negativo (ValueError de python-docx)
        tabla.columns[j].width = Pt(ancho_col)
        celda = tabla.cell(0, j)
        celda.width = Pt(ancho_col)
        hijo = _Destino(celda, True)
        _escribir_elementos(hijo, col.elementos, saltos, esc, col.ancho)
        hijo.cerrar()
    dest.ultimo_tabla = True


def _fijar_alto_filas(tabla) -> None:
    """Filas de alto EXACTO: la tabla ocupa lo mismo que en el original (no empuja el resto a otra página)."""
    from docx.enum.table import WD_ROW_HEIGHT_RULE

    for fila in tabla.rows:
        if fila.height is not None:
            fila.height_rule = WD_ROW_HEIGHT_RULE.EXACTLY


_HOLGURA_FLUJO_PT = 60.0   # pt libres bajo la figura para colgarla del flujo (medido: 45 se va a la hoja siguiente, 78 no)


def _entera_flujo_activo() -> bool:
    """``LEGERE_FIGURA_ENTERA_FLUJO=0`` devuelve la figura entera a la posición absoluta en la página (vueltas 4-13)."""
    return _entorno.booleano("LEGERE_FIGURA_ENTERA_FLUJO", True)


def _anclas_de_flujo(maqueta: Maqueta):
    """``(anclas, resto)``: las figuras enteras flotantes se cuelgan del flujo (el primer elemento que empieza a su altura
    o debajo) y el resto sigue anclado a la página. ``anclas``: ``{id(elemento): [figuras]}``.

    Vuelta 14: Word reparte los renglones a su manera (un párrafo de tres renglones sale de dos) y el texto sube o baja
    unos pt mientras la figura, absoluta, no: el pie quedaba montado sobre el marco y la gráfica sobre la tabla."""
    if not _entera_flujo_activo():
        return {}, list(maqueta.flotantes)
    anclas: dict = {}
    resto = []
    for f in maqueta.flotantes:
        if not getattr(f.figura, "entera", False):
            resto.append(f)
            continue
        destino = next((e for e in maqueta.elementos if getattr(e, "y0", None) is not None
                        and e.y0 >= f.y0 - 6.0 and hasattr(e, "antes")), None)
        # pegada al pie la pagina no tiene holgura: si el flujo crece, el ancla pasaria a la hoja siguiente y se llevaria la figura
        if destino is None or maqueta.alto - (f.y0 + f.alto) < _HOLGURA_FLUJO_PT:
            resto.append(f)
        else:
            anclas.setdefault(id(destino), []).append(f)
    return anclas, resto


def _escribir_elementos(dest: _Destino, elementos, saltos: bool, esc: float,
                        ancho_pt: float, anclas: dict | None = None) -> None:
    for e in elementos:
        if anclas and id(e) in anclas:
            arriba = e.y0 - e.antes                      # donde acaba lo anterior en el original
            par = dest.parrafo()
            _minimo(par, max(0.5, dest.neto(e.antes)))   # el espacio de antes del elemento pasa al párrafo ancla
            for f in anclas[id(e)]:
                _anclar_flotante(par, f, v_parrafo=f.y0 - arriba)
            e = dataclasses.replace(e, antes=0.0)
        if isinstance(e, Parrafo) and _es_regla_de_texto(e):
            _escribir_regla(dest, Regla(sangria_izq=e.sangria_izq, sangria_der=e.sangria_der,
                                        antes=e.antes + max(0.0, (e.alto - 1.0) / 2)),
                            despues=max(0.0, (e.alto - 1.0) / 2))
        elif isinstance(e, Parrafo):
            _escribir_parrafo(dest, e, saltos, ancho_pt)
        elif isinstance(e, FiguraM):
            _escribir_figura(dest, e)
        elif isinstance(e, Regla):
            _escribir_regla(dest, e)
        elif isinstance(e, TablaM):
            dest.antes_de_tabla(e.antes)
            t = agregar_tabla(dest.cont, e.tabla, esc=esc, ancho_max_pt=max(20.0, ancho_pt),
                              sangria_pt=e.sangria_izq)
            if t is None:                            # tabla imposible de armar: su texto ya salió como párrafos
                continue
            _fijar_alto_filas(t)
            dest.ultimo_tabla = True
            real = sum(fila.height.pt for fila in t.rows if fila.height is not None)
            if e.alto - real > 0.5:                  # la tabla real mide menos que su caja: el resto va de espacio
                dest.espaciador(e.alto - real)
            elif real - e.alto > 0.5:                # mide más: lo que sigue sube lo mismo
                dest.deuda += real - e.alto
        elif isinstance(e, Banda):
            _escribir_banda(dest, e, saltos, esc)


def _configurar_normal(documento) -> None:
    from docx.oxml import OxmlElement
    from docx.shared import Pt

    normal = documento.styles["Normal"]
    normal.font.name = _FAMILIA
    normal.font.size = Pt(10)
    rpr = normal.element.get_or_add_rPr()
    rf = rpr.find(_qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for atributo in ("ascii", "hAnsi", "eastAsia", "cs"):
        rf.set(_qn(f"w:{atributo}"), _FAMILIA)
    for atributo in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rf.attrib.pop(_qn(f"w:{atributo}"), None)
    # los temas del docDefaults ganarían sobre ascii: se retiran
    for rf2 in documento.element.xpath(".//w:docDefaults//w:rFonts"):
        for atributo in list(rf2.attrib):
            rf2.attrib.pop(atributo)
        for atributo in ("ascii", "hAnsi", "eastAsia", "cs"):
            rf2.set(_qn(f"w:{atributo}"), _FAMILIA)
    pf = normal.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(0); pf.line_spacing = 1.0


def _configurar_seccion(sec, m: Maqueta) -> None:
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt

    sec.orientation = WD_ORIENT.LANDSCAPE if m.horizontal else WD_ORIENT.PORTRAIT
    sec.page_width = Pt(m.ancho)
    sec.page_height = Pt(m.alto)
    sec.left_margin = Pt(m.margen_izq)
    sec.right_margin = Pt(m.margen_der)
    sec.top_margin = Pt(m.margen_sup)
    sec.bottom_margin = Pt(m.margen_inf)
    sec.header_distance = Pt(0)
    sec.footer_distance = Pt(0)
    sec.gutter = Pt(0)


_log = logging.getLogger("legereocr.salidas.word")


def _finita(caja) -> bool:
    try:
        return len(caja) == 4 and all(math.isfinite(float(v)) for v in caja)
    except (TypeError, ValueError):
        return False


def _union(cajas):
    return (min(c[0] for c in cajas), min(c[1] for c in cajas), max(c[2] for c in cajas), max(c[3] for c in cajas))


def _con_caja(objeto, caja):
    r = copy.copy(objeto)
    r.caja = caja
    return r


def _cajas_finitas(doc: Documento) -> Documento:
    """El documento sin cajas NaN/infinitas (D-3: el armado del Word hacía ``int(nan)``). Si todas son finitas devuelve
    el MISMO objeto; si no, una copia (el del llamador no se toca) donde el renglón no finito toma la unión de sus
    palabras finitas (sin ninguna, se descarta), la palabra no finita se sujeta a la caja de su renglón (su texto no se
    pierde), y el bloque no finito se rehace con sus renglones; campo o fórmula no finitos se descartan."""
    def sana(pg) -> bool:
        return (all(_finita(ln.caja) and all(_finita(p.caja) for p in ln.palabras) for ln in pg.lineas)
                and all(_finita(b.caja) and all(_finita(ln.caja) and all(_finita(p.caja) for p in ln.palabras)
                                                for ln in b.lineas) for b in pg.bloques)
                and all(_finita(c.caja_etiqueta) and _finita(c.caja_valor) for c in pg.campos)
                and all(_finita(f.caja) for f in pg.formulas))

    if all(sana(pg) for pg in doc.paginas):
        return doc
    descartes = 0
    paginas = []
    for pg in doc.paginas:
        if sana(pg):
            paginas.append(pg)
            continue
        nuevas: dict[int, object] = {}

        def linea(ln):
            nonlocal descartes
            if id(ln) in nuevas:
                return nuevas[id(ln)]
            finitas = [p.caja for p in ln.palabras if _finita(p.caja)]
            caja = ln.caja if _finita(ln.caja) else (_union(finitas) if finitas else None)
            if caja is None:
                descartes += 1
                r = None
            elif caja is ln.caja and len(finitas) == len(ln.palabras):
                r = ln
            else:
                r = copy.copy(ln)
                r.caja = caja
                r.palabras = [p if _finita(p.caja) else _con_caja(p, caja) for p in ln.palabras]
            nuevas[id(ln)] = r
            return r

        q = copy.copy(pg)
        q.lineas = [r for r in map(linea, pg.lineas) if r is not None]
        bloques = []
        for b in pg.bloques:
            lineas = [r for r in map(linea, b.lineas) if r is not None]
            caja = b.caja if _finita(b.caja) else (_union([ln.caja for ln in lineas]) if lineas else None)
            if caja is None:
                descartes += 1
                continue
            if caja is not b.caja or len(lineas) != len(b.lineas) or any(x is not y for x, y in zip(lineas, b.lineas)):
                b = copy.copy(b)
                b.caja, b.lineas = caja, lineas
            bloques.append(b)
        q.bloques = bloques
        q.campos = [c for c in pg.campos if _finita(c.caja_etiqueta) and _finita(c.caja_valor)]
        q.formulas = [f for f in pg.formulas if _finita(f.caja)]
        descartes += len(pg.campos) - len(q.campos) + len(pg.formulas) - len(q.formulas)
        paginas.append(q)
    _log.warning("Word: cajas no finitas en la entrada; %d elementos sin caja recuperable descartados", descartes)
    d = copy.copy(doc)
    d.paginas = paginas
    return d


def _tamano_original(doc: Documento) -> tuple[int, int] | None:
    """Píxeles de la imagen de origen (solo imágenes sueltas de un cuadro), sin decodificarla."""
    ruta = str(doc.ruta)
    if ruta.lower().endswith(".pdf") or not Path(ruta).is_file():
        return None
    try:
        from PIL import Image

        with Image.open(ruta) as im:
            if getattr(im, "n_frames", 1) > 1:
                return None
            return im.size
    except Exception:  # noqa: BLE001 - es una pista: sin ella se usa la proporción
        return None


def _recorte_de_linea(ln, imagen, *, opaco_si_oscuro=False):
    """Recorte de la imagen bajo una línea (solo su tinta, papel transparente) con la lectura de texto alternativo; ``None`` si la caja es vacía."""
    import cv2
    import numpy as np

    from legereocr.salidas.figuras_doc import FiguraDoc

    alto_img, ancho_img = imagen.shape[:2]
    x0, y0, x1, y1 = ln.caja
    m = max(2, int(0.15 * (y1 - y0)))
    cx0, cy0, cx1, cy1 = max(0, int(x0) - m), max(0, int(y0) - m), min(ancho_img, int(x1) + m), min(alto_img, int(y1) + m)
    if cx1 - cx0 < 2 or cy1 - cy0 < 2:
        return None
    rec = imagen[cy0:cy1, cx0:cx1].astype(np.float32)
    gris = rec.min(axis=2)
    if opaco_si_oscuro and float(np.median(gris)) < 110:             # fondo oscuro (letra clara): la tinta transparente saldría como caja gris
        ok, buf = cv2.imencode(".png", imagen[cy0:cy1, cx0:cx1])
        if not ok:
            return None
        return FiguraDoc(caja=(float(cx0), float(cy0), float(cx1), float(cy1)), png=buf.tobytes(),
                         clase="foto", alt=ln.texto.strip())
    papel = max(float(np.percentile(gris, 90)), 1.0)
    tinta = float(np.percentile(gris, 3))
    alfa = np.clip((papel - gris) / max(papel - tinta, 20.0), 0.0, 1.0)
    a3 = np.maximum(alfa, 1e-3)[:, :, None]
    color = np.clip((rec * (255.0 / papel) - 255.0 * (1.0 - a3)) / a3, 0, 255)      # tinta sobre papel blanco -> tinta pura
    ok, buf = cv2.imencode(".png", np.dstack([color, alfa * 255.0]).astype(np.uint8))
    if not ok:
        return None
    return FiguraDoc(caja=(float(cx0), float(cy0), float(cx1), float(cy1)), png=buf.tobytes(),
                     clase="foto", transparente=True, alt=ln.texto.strip())


def _recortes_de_basura_en_figura(pagina, imagen, cache, cajas_tabla=(), figuras_previas=()):
    """Texto leído sobre un dibujo (rayados, sombreados, manchas): sale como RECORTE de la imagen con la lectura como texto
    alternativo, no como texto inventado (``salidas.basura_figuras``). ``cache``: el dict del layout de ``figuras_de_pagina``.
    Devuelve ``(pagina_sin_esas_lineas, figuras)``."""
    from copy import copy

    from legereocr.salidas.basura_figuras import basura_figura_activa, lineas_de_basura
    from legereocr.salidas.figuras_doc import _CLASES_FIGURA

    if imagen is None or not basura_figura_activa():
        return pagina, []
    regiones = [tuple(r.caja) for r in (cache or {}).get("todas", []) if r.clase in _CLASES_FIGURA]
    malas = lineas_de_basura(pagina, imagen, regiones, cajas_tabla, figuras_previas)
    figuras, apartadas = [], set()
    for ln in malas:
        fig = _recorte_de_linea(ln, imagen, opaco_si_oscuro=True)
        if fig is not None:
            figuras.append(fig)
            apartadas.add(id(ln))
    if not figuras:
        return pagina, []
    nueva = copy(pagina)
    nueva.lineas = [ln for ln in pagina.lineas if id(ln) not in apartadas]
    return nueva, figuras


def _recortes_de_lineas_dudosas(pagina, imagen, cajas_tabla=()):
    """Página que el OCR lee mal (manuscrito: mediana de confianza baja): sus líneas dudosas no se escriben como
    texto —saldría basura encima de la carta— sino como RECORTE de la imagen, con la lectura como texto alternativo.
    Mismo criterio y umbrales que el PDF transcrito. Las líneas DENTRO de una tabla se teclean siempre (la celda
    de una tabla impresa no es manuscrito). Devuelve ``(pagina_sin_dudosas, figuras)``."""
    from copy import copy
    from statistics import median

    from legereocr.salidas.pdf_transcrito import _CONF_LINEA_DUDOSA, _CONF_PAGINA_MANUSCRITA

    lineas = [ln for ln in pagina.lineas if ln.texto.strip()]
    if imagen is None or not lineas or median(ln.confianza for ln in lineas) >= _CONF_PAGINA_MANUSCRITA:
        return pagina, []
    figuras, quedan = [], []
    for ln in pagina.lineas:
        if ln.confianza >= _CONF_LINEA_DUDOSA or not ln.texto.strip() or any(
                t[0] <= (ln.caja[0] + ln.caja[2]) / 2 <= t[2] and t[1] <= (ln.caja[1] + ln.caja[3]) / 2 <= t[3]
                for t in cajas_tabla):
            quedan.append(ln)
            continue
        fig = _recorte_de_linea(ln, imagen)
        if fig is None:
            quedan.append(ln)
            continue
        figuras.append(fig)
    if not figuras:
        return pagina, []
    nueva = copy(pagina)
    nueva.lineas = quedan
    return nueva, figuras


def documento_a_word(doc: Documento, salida: str | Path, imagenes=None, *,
                     modelos_dir: str | Path = "modelos", perfil=None,
                     saltos_originales: bool = False) -> None:
    """Escribe el ``.docx`` reconstruido (párrafos + tablas nativas + imágenes).

    ``imagenes``: ``{indice_de_pagina: ndarray BGR corregido}`` (necesario para medir
    tinta y reconstruir tablas y figuras; sin él se maqueta con las cajas OCR).
    ``saltos_originales``: con ``True`` cada renglón original termina en salto de línea
    (copia exacta, menos editable); por omisión el texto corrido fluye como párrafo.
    """
    try:
        _documento_a_word(doc, salida, imagenes, modelos_dir=modelos_dir, perfil=perfil,
                          saltos_originales=saltos_originales)
    finally:
        # la memoria de la maqueta (por hilo) guarda la última página con su imagen: sin esto quedaba viva tras el Word,
        # una por hilo del llamador (D4-7)
        from legereocr.salidas import maqueta as _maqueta
        _maqueta._MEMO.v = None


def _documento_a_word(doc: Documento, salida: str | Path, imagenes=None, *,
                      modelos_dir: str | Path = "modelos", perfil=None,
                      saltos_originales: bool = False) -> None:
    """Cuerpo de ``documento_a_word``."""
    comprobar_no_es_origen(getattr(doc, "ruta", None), [salida])
    comprobar_imagenes_de_anonimizado(doc, imagenes)
    _docx()
    doc = _cajas_finitas(doc)
    from docx import Document as _Documento
    from docx.enum.section import WD_SECTION

    por_indice = imagenes or {}
    tam_original = _tamano_original(doc)
    ruta_pdf = doc.ruta if str(doc.ruta).lower().endswith(".pdf") and Path(doc.ruta).is_file() else None
    documento = _Documento()
    _configurar_normal(documento)
    datos = []
    casillas_de = {}                                   # casillas ya medidas por la guarda de la figura entera
    preparada_de = {}                                  # medidas de la pagina que la guarda ya hizo (la definitiva no las repite)
    for pagina in doc.paginas:
        imagen = por_indice.get(pagina.indice)
        esc = _factor(pagina, ruta_pdf is not None, tam_original)
        tablas = _tablas_de_pagina(pagina, imagen)
        cache = {}
        figuras = _figuras_de_pagina(pagina, imagen, tablas, modelos_dir, perfil, ruta_pdf, cache_layout=cache)
        pagina, basura = _recortes_de_basura_en_figura(pagina, imagen, cache, [t.caja for t in tablas], figuras)
        pagina, recortes = _recortes_de_lineas_dudosas(pagina, imagen, [t.caja for t in tablas])
        recortes = basura + recortes
        if any(getattr(f, "entera", False) for f in figuras):
            sin = _figuras_de_pagina(pagina, imagen, tablas, modelos_dir, perfil, ruta_pdf,
                                     entera=False, cache_layout=cache)
            casillas_de[pagina.indice] = _casillas_de_pagina(pagina, imagen)
            medidas: dict = {}
            if _entera_aceptable(pagina, imagen, esc, tablas, figuras + recortes, sin + recortes,
                                 casillas_de[pagina.indice], medidas):
                preparada_de[pagina.indice] = medidas.get("con")
            else:
                figuras = sin                              # la figura entera empeora la pagina: sale como sin ella
                preparada_de[pagina.indice] = medidas.get("sin")
        datos.append((pagina, imagen, esc, tablas, figuras + recortes))
    tamanos = None
    previas = []
    for pagina, imagen, esc, tablas, figuras in datos:
        previas.append(preparada_de.get(pagina.indice) or preparar(
            pagina, tablas, figuras, esc=esc, imagen=imagen,
            casillas=casillas_de[pagina.indice] if pagina.indice in casillas_de
            else _casillas_de_pagina(pagina, imagen)))
    if previas:
        tamanos = segmentos_de_tamanos([m for pr in previas for m in pr.muestras])
    maquetas = [maquetar(pagina, tablas, figuras, esc=esc, imagen=imagen, tamanos=tamanos, preparada=prep)
                for (pagina, imagen, esc, tablas, figuras), prep in zip(datos, previas)]
    _NIVELES_TITULO.clear()
    _NIVELES_TITULO.update(_niveles_de_titulos(maquetas))
    _FUENTES_CON_ALT.clear()
    _ficha_fuente = _FUENTE_PAGINA.set(None)
    for n, ((pagina, imagen, esc, tablas, figuras), maqueta) in enumerate(zip(datos, maquetas)):
        if n == 0:
            seccion = documento.sections[0]
        else:
            seccion = documento.add_section(WD_SECTION.NEW_PAGE)
            _minimo(_ultimo_parrafo(documento))           # el portador de la sección previa
        _configurar_seccion(seccion, maqueta)
        _FUENTE_PAGINA.set(maqueta.fuente)
        dest = _Destino(documento, False)
        n_antes = _n_hijos_cuerpo(documento)
        anclas, flotantes = _anclas_de_flujo(maqueta)
        _escribir_elementos(dest, maqueta.elementos, saltos_originales, esc,
                            maqueta.ancho - maqueta.margen_izq - maqueta.margen_der, anclas)
        if flotantes:
            primero = _primer_parrafo_de_pagina(documento, n_antes)
            for f in flotantes:
                _anclar_flotante(primero, f)
    _minimo(documento.add_paragraph())               # el cuerpo debe acabar en un párrafo
    destino = Path(salida)
    verificar_destino(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    _FUENTE_PAGINA.reset(_ficha_fuente)
    documento.save(str(destino))
    if _FUENTES_CON_ALT:
        _anotar_alternativas(destino, dict(_FUENTES_CON_ALT))
