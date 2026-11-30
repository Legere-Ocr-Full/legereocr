"""Tabla nativa de Word desde una ``TablaDoc``: fiel a la geometría y al aspecto del original.

Lo que hace (y la versión anterior de ``word.py`` no): anchos reales de columna que nunca pasan del
ancho disponible, alto de fila mínimo real, bordes SOLO en las aristas con regla verdadera (una
arista compartida se dibuja si cualquiera de sus dos celdas la tiene), celdas combinadas, texto en
párrafos con el tamaño medido de la tinta, alineación horizontal y vertical según dónde está el
texto dentro de la celda, texto girado con su dirección y márgenes de celda chicos.

``contenedor`` es un ``Document`` o una celda: cualquier objeto con ``add_table(rows, cols)``.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
from statistics import median

import numpy as np

from legereocr.salidas._xml import texto_xml
from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc

__all__ = ["agregar_tabla"]

_FUENTE = "Arial"
_TAM_MIN_PT, _TAM_MAX_PT, _TAM_DEFECTO_PT = 5.0, 28.0, 9.0
_ANCHO_COL_MIN_PT = 6.0
_ALTO_FILA_MIN_PT = 4.0
_MARGEN_CELDA_DXA = 40                    # 2 pt a izquierda y derecha; 0 arriba y abajo
_BORDE_OCTAVOS_PT = 6                     # 0.75 pt
# Una línea sigue en el mismo párrafo si la anterior llega casi al borde derecho del texto.
_FRAC_LINEA_LLENA = 0.10
# Alineación: tolerancia (fracción del ancho/alto de la celda) para llamar centrado a un texto.
_TOL_CENTRO = 0.12
_TOL_BORDE = 0.5
# Fusiones que pisan otra (tabla incoherente): cada una copia las filas que toca y rehace la rejilla entera (unos 10 us
# por celda). Presupuesto de celdas recorridas por tabla, unos 2 s; agotado, las que faltan se omiten (una tabla de
# hasta ~1000 celdas nunca lo agota: sale igual que antes; una hostil no vuelve a lo cuadrático).
_PRESUPUESTO_REJILLA = 200_000

# Tope de posiciones (filas x columnas) de una tabla nativa de Word (D-7): ~0.7 ms y 12 KB por posición, así que una
# rejilla de 512 x 200 costaba 70 s y 1.3 GB. Por encima sale como párrafos con su texto. Es del Word: no es
# ``estructura_tabla._MAX_POSICIONES_GRID`` (200), que descarta rejillas sobre-segmentadas al RECONSTRUIR.
_MAX_POSICIONES_WORD = 20_000
_MAX_LOGICAS_POR_CELDA = 256      # celdas lógicas escritas una a una en la misma celda de Word; el resto, en un párrafo

_log = logging.getLogger("legereocr.salidas.word_tablas")


def _docx():
    try:
        import docx
    except ImportError as exc:
        raise ImportError(
            "la exportación a Word necesita python-docx (dependencia opcional): "
            "instálalo con  pip install python-docx  (extra word)") from exc
    return docx


# ------------------------------- geometría de la malla -------------------------------

def _borde_mediano(valores: list[float]) -> float | None:
    return median(valores) if valores else None


def _malla(tabla: TablaDoc, eje: int) -> list[float]:
    """Fronteras (px) de columnas (``eje=0``) o filas (``eje=1``); n+1 valores crecientes.

    Usa ``fronteras_*`` si están completas; si no las deduce de las cajas de las celdas y rellena
    los huecos repartiendo; sin ninguna caja reparte la caja de la tabla a partes iguales.
    """
    n = tabla.n_columnas if eje == 0 else tabla.n_filas
    dadas = tabla.fronteras_x if eje == 0 else tabla.fronteras_y
    if len(dadas) == n + 1 and all(b > a for a, b in zip(dadas, dadas[1:])):
        return list(dadas)
    ini: list[list[float]] = [[] for _ in range(n + 1)]
    for c in tabla.celdas:
        a, span = (c.columna, c.colspan) if eje == 0 else (c.fila, c.rowspan)
        if 0 <= a < n and a + span <= n:
            ini[a].append(c.caja[eje])
            ini[a + span].append(c.caja[eje + 2])
    valores: list[float | None] = [_borde_mediano(v) for v in ini]
    lo, hi = tabla.caja[eje], tabla.caja[eje + 2]
    if valores[0] is None:
        valores[0] = lo
    if valores[n] is None:
        valores[n] = hi
    for k in range(1, n):                 # huecos: interpolar entre los vecinos conocidos
        if valores[k] is None:
            a = next(j for j in range(k - 1, -1, -1) if valores[j] is not None)
            b = next(j for j in range(k + 1, n + 1) if valores[j] is not None)
            valores[k] = valores[a] + (valores[b] - valores[a]) * (k - a) / (b - a)
    res = [float(v) for v in valores]
    if not all(b > a for a, b in zip(res, res[1:])):
        paso = (hi - lo) / n if hi > lo else 1.0
        res = [lo + paso * k for k in range(n + 1)]
    return res


def _anchos_pt(tabla: TablaDoc, esc: float, tope_pt: float) -> list[float]:
    fx = _malla(tabla, 0)
    anchos = [max(_ANCHO_COL_MIN_PT, (b - a) * esc) for a, b in zip(fx, fx[1:])]
    total = sum(anchos)
    if total > tope_pt > 0:               # nunca pasar del ancho disponible
        anchos = [a * tope_pt / total for a in anchos]
    return anchos


def _altos_pt(tabla: TablaDoc, esc: float) -> list[float]:
    fy = _malla(tabla, 1)
    return [max(_ALTO_FILA_MIN_PT, (b - a) * esc) for a, b in zip(fy, fy[1:])]


# ------------------------------------ bordes ------------------------------------

def _bordes_efectivos(tabla: TablaDoc) -> dict[int, dict[str, bool]]:
    """Bordes por celda con las aristas compartidas unificadas (si una celda la tiene, ambas)."""
    ocupa: dict[tuple[int, int], CeldaDoc] = {}
    for c in tabla.celdas:
        for f in range(c.fila, c.fila + c.rowspan):
            for k in range(c.columna, c.columna + c.colspan):
                ocupa.setdefault((f, k), c)
    ef = {id(c): dict(c.bordes) for c in tabla.celdas}
    for c in tabla.celdas:
        mia = ef[id(c)]
        for f in range(c.fila, c.fila + c.rowspan):
            v = ocupa.get((f, c.columna + c.colspan))
            if v is not None and v is not c:
                if c.bordes.get("der") or v.bordes.get("izq"):
                    mia["der"] = True
                    ef[id(v)]["izq"] = True
        for k in range(c.columna, c.columna + c.colspan):
            v = ocupa.get((c.fila + c.rowspan, k))
            if v is not None and v is not c:
                if c.bordes.get("abajo") or v.bordes.get("arriba"):
                    mia["abajo"] = True
                    ef[id(v)]["arriba"] = True
    return ef


def _poner_bordes(celda_docx, bordes: dict[str, bool]) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = celda_docx._tc.get_or_add_tcPr()
    previo = tc_pr.find(qn("w:tcBorders"))
    if previo is not None:
        tc_pr.remove(previo)
    if not any(bordes.values()):
        return
    caja = OxmlElement("w:tcBorders")
    for lado, clave in (("top", "arriba"), ("left", "izq"), ("bottom", "abajo"), ("right", "der")):
        if bordes.get(clave):
            el = OxmlElement(f"w:{lado}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(_BORDE_OCTAVOS_PT))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
            caja.append(el)
    # el esquema exige tcBorders antes de shd/noWrap/tcMar/textDirection/vAlign
    posterior = [qn(n) for n in ("w:shd", "w:noWrap", "w:tcMar", "w:textDirection",
                                 "w:tcFitText", "w:vAlign", "w:hideMark")]
    for hijo in tc_pr:
        if hijo.tag in posterior:
            hijo.addprevious(caja)
            return
    tc_pr.append(caja)


def _poner_fondo(celda_docx, fondo: str) -> None:
    """Relleno de la celda (``w:shd``), tras ``tcBorders`` como exige el esquema."""
    if not fondo:
        return
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = celda_docx._tc.get_or_add_tcPr()
    previo = tc_pr.find(qn("w:shd"))
    if previo is not None:
        tc_pr.remove(previo)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fondo)
    posterior = [qn(n) for n in ("w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark")]
    for hijo in tc_pr:
        if hijo.tag in posterior:
            hijo.addprevious(shd)
            return
    tc_pr.append(shd)


# ------------------------------------- texto -------------------------------------

def _tam_pt(celda: CeldaDoc, esc: float) -> float:
    if celda.tam_px > 0:
        tam = celda.tam_px * esc
    elif celda.lineas and celda.vertical:       # texto girado: el grosor de la caja es el alto de la letra, su alto es el largo
        tam = median(ln.caja[2] - ln.caja[0] for ln in celda.lineas) * esc * 0.62
    elif celda.lineas:
        tam = median(ln.caja[3] - ln.caja[1] for ln in celda.lineas) * esc * 0.62
    else:
        tam = _TAM_DEFECTO_PT
    return round(min(_TAM_MAX_PT, max(_TAM_MIN_PT, tam)) * 2) / 2


def _filas_visuales(lineas) -> list[list]:
    """Agrupa las líneas OCR de la celda en renglones visuales (misma altura, de izq. a der.).

    El OCR parte un renglón con huecos grandes («SEXO   NACIONALIDAD   PAÍS») en varias líneas.
    """
    ordenadas = sorted(lineas, key=lambda ln: (ln.caja[1] + ln.caja[3]) / 2)
    alto = median(ln.caja[3] - ln.caja[1] for ln in ordenadas)
    filas: list[list] = []
    for ln in ordenadas:
        cy = (ln.caja[1] + ln.caja[3]) / 2
        if filas and abs(cy - median((x.caja[1] + x.caja[3]) / 2 for x in filas[-1])) <= 0.6 * alto:
            filas[-1].append(ln)
        else:
            filas.append([ln])
    return [sorted(f, key=lambda ln: ln.caja[0]) for f in filas]


def _paragrafos(celda: CeldaDoc) -> list[list[list]]:
    """Párrafos de la celda: cada uno es una lista de renglones visuales (cada renglón, sus líneas).

    Los renglones de un solo trozo que llegan al borde derecho del bloque de texto son un mismo
    párrafo ajustado por Word; un renglón corto, o con varios trozos, cierra el párrafo.
    """
    lineas = [ln for ln in celda.lineas if ln.texto.strip()]
    if not lineas:
        return []
    filas = _filas_visuales(lineas)
    derecha = max(ln.caja[2] for ln in lineas)
    ancho = max(1.0, derecha - min(ln.caja[0] for ln in lineas))
    parrafos: list[list[list]] = []
    actual: list[list] = []
    for fila in filas:
        if len(fila) > 1:
            if actual:
                parrafos.append(actual)
                actual = []
            parrafos.append([fila])
            continue
        actual.append(fila)
        if fila[0].caja[2] < derecha - _FRAC_LINEA_LLENA * ancho:
            parrafos.append(actual)
            actual = []
    if actual:
        parrafos.append(actual)
    return parrafos


def _alineacion_h(celda: CeldaDoc) -> str:
    """``left`` | ``center`` | ``right`` según la posición del texto dentro de la caja de la celda."""
    lineas = [ln for ln in celda.lineas if ln.texto.strip()]
    ancho = celda.caja[2] - celda.caja[0]
    if not lineas or ancho <= 0:
        return "left"
    izq = median(max(0.0, ln.caja[0] - celda.caja[0]) for ln in lineas) / ancho
    der = median(max(0.0, celda.caja[2] - ln.caja[2]) for ln in lineas) / ancho
    if abs(izq - der) <= _TOL_CENTRO * 0.5 and izq > 0.04:
        return "center"
    if izq > 0.15 and der < _TOL_BORDE * izq:
        return "right"
    return "left"


def _alineacion_v(celda: CeldaDoc) -> str:
    lineas = [ln for ln in celda.lineas if ln.texto.strip()]
    alto = celda.caja[3] - celda.caja[1]
    if not lineas or alto <= 0:
        return "top"
    arriba = max(0.0, min(ln.caja[1] for ln in lineas) - celda.caja[1]) / alto
    abajo = max(0.0, celda.caja[3] - max(ln.caja[3] for ln in lineas)) / alto
    if abs(arriba - abajo) <= _TOL_CENTRO * 0.5 and arriba > 0.05:
        return "center"
    if arriba > 0.15 and abajo < _TOL_BORDE * arriba:
        return "bottom"
    return "top"


def _interlineado_pt(celda: CeldaDoc, esc: float, tam: float) -> float:
    """Paso real entre renglones (pt); no menor que el tamaño de letra."""
    cs = [(ln.caja[1] + ln.caja[3]) / 2 for ln in celda.lineas if ln.texto.strip()]
    if len(cs) >= 2:
        paso = median(b - a for a, b in zip(cs, cs[1:])) * esc
        if paso > 0:
            return min(max(paso, tam * 1.0), tam * 2.2)
    return tam * 1.17


def _escribir_celda(celda_docx, celda: CeldaDoc, esc: float, alin_h: str, alin_v: str,
                    primera: bool = True) -> None:
    from docx.enum.table import WD_ALIGN_VERTICAL
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    tam = _tam_pt(celda, esc)
    parrafos = _paragrafos(celda)
    celda_docx.vertical_alignment = {
        "top": WD_ALIGN_VERTICAL.TOP, "center": WD_ALIGN_VERTICAL.CENTER,
        "bottom": WD_ALIGN_VERTICAL.BOTTOM}[alin_v]
    if celda.vertical:
        tc_pr = celda_docx._tc.get_or_add_tcPr()
        td = OxmlElement("w:textDirection")
        td.set(qn("w:val"), "btLr")
        v_align = tc_pr.find(qn("w:vAlign"))
        if v_align is not None:
            v_align.addprevious(td)       # el esquema pide textDirection antes de vAlign
        else:
            tc_pr.append(td)
    h = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
         "right": WD_ALIGN_PARAGRAPH.RIGHT}[alin_h]
    paso = _interlineado_pt(celda, esc, tam)
    if not parrafos and not celda.texto.strip():
        if not primera:
            return
        # celda vacía: la marca de párrafo no debe inflar la fila
        p = celda_docx.paragraphs[0]
        if p.text or len(celda_docx.paragraphs) > 1 or p._p.get_or_add_pPr().find(qn("w:rPr")) is not None:
            return                         # la celda de Word ya tiene contenido (varias celdas lógicas fundidas en ella)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r_pr = OxmlElement("w:rPr")
        p._p.get_or_add_pPr().append(r_pr)
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), "2")
        r_pr.append(sz)
        return
    margen_pt = _MARGEN_CELDA_DXA / 20.0
    textos: list[tuple[list[list[tuple[str, str]]], list[float] | None]] = []
    if parrafos:
        for par in parrafos:
            fila0 = par[0]
            if len(par) == 1 and len(fila0) > 1:        # renglón con huecos: tabuladores
                tabs = [max(0.0, (ln.caja[0] - celda.caja[0]) * esc - margen_pt) for ln in fila0]
                textos.append(([_segmentos_de_linea(celda, ln) for ln in fila0], tabs))
            else:
                segs: list[tuple[str, str]] = []
                for ln in (ln for fila in par for ln in fila):
                    if segs:
                        segs.append((" ", "n"))
                    segs += _segmentos_de_linea(celda, ln)
                textos.append(([segs], None))
    else:
        textos.append(([[(celda.texto.strip(), "n")]], None))
    for k, (trozos, tabs) in enumerate(textos):
        p = celda_docx.paragraphs[0] if (k == 0 and primera) else celda_docx.add_paragraph()
        fmt = p.paragraph_format
        fmt.space_before = Pt(0)
        fmt.space_after = Pt(0)
        fmt.line_spacing = Pt(paso)
        fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if tabs else h
        if tabs:
            for x in tabs:
                fmt.tab_stops.add_tab_stop(Pt(x))
        for n, segs in enumerate(trozos):
            if tabs and (n > 0 or tabs[n] > 1.5 * tam):
                segs = [("	", "n")] + segs
            for texto, tipo in segs:
                run = p.add_run(texto_xml(texto))
                run.font.name = _FUENTE
                run.font.size = Pt(tam)
                if tipo == "sub":
                    run.font.subscript = True        # Word lo baja y lo achica solo: el tamaño del run es el del renglón
                elif tipo == "sup":
                    run.font.superscript = True
                if celda.negrita:
                    run.bold = True
                if getattr(celda, "color_texto", ""):
                    from docx.shared import RGBColor
                    run.font.color.rgb = RGBColor.from_string(celda.color_texto)


def _segmentos_de_linea(celda: CeldaDoc, ln) -> list[tuple[str, str]]:
    """Texto (sin espacios de los bordes) de una línea de la celda en trozos ``(texto, "n" | "sub" | "sup")``."""
    texto = ln.texto
    ini = len(texto) - len(texto.lstrip())
    fin = len(texto.rstrip())
    marcas = getattr(celda, "indices", {}).get(id(ln)) or []
    segs: list[tuple[str, str]] = []
    pos = ini
    for a, b, tipo in sorted(marcas):
        a, b = max(a, pos), min(b, fin)
        if b <= a:
            continue
        if a > pos:
            segs.append((texto[pos:a], "n"))
        segs.append((texto[a:b], tipo))
        pos = b
    if pos < fin:
        segs.append((texto[pos:fin], "n"))
    return segs or [("", "n")]


def _consenso(valores: list[str], defecto: str) -> str:
    if not valores:
        return defecto
    return max(set(valores), key=lambda v: (valores.count(v), v == defecto))


# Una columna numérica va a la derecha si el borde derecho de sus cifras varía menos que el izquierdo.
_RAZON_BORDE_DERECHO = 0.6


def _numero(texto: str) -> bool:
    from legereocr.tablas.aritmetica import numero_de
    return numero_de(texto) is not None


def _columna_numerica_a_la_derecha(tabla: TablaDoc, col: int) -> bool | None:
    """``True``/``False`` si la geometría de una columna NUMÉRICA dice derecha/izquierda; ``None`` si no es concluyente.

    La caja de celda del nivel 3 es aproximada (aquí sobraba un 30 % a la derecha de «Cant.»): el voto por celda daba
    izquierda aunque las cifras estuvieran alineadas por su borde derecho. Se mide en el texto mismo: cifras de ancho
    distinto cuyos bordes derechos coinciden (y los izquierdos no) están alineadas a la derecha; al revés, a la izquierda.
    """
    cuerpo = [ln for c in tabla.celdas if c.columna == col and c.colspan == 1 and c.lineas
              for ln in c.lineas if ln.texto.strip() and _numero(ln.texto)]
    textos = [c for c in tabla.celdas if c.columna == col and c.lineas and c.texto.strip()]
    if len(cuerpo) < 3 or len(cuerpo) < 0.6 * (len(textos) - 1):
        return None
    izq = [ln.caja[0] for ln in cuerpo]
    der = [ln.caja[2] for ln in cuerpo]
    s_izq, s_der = max(izq) - min(izq), max(der) - min(der)
    ancho = max(1.0, max(der) - min(izq))
    alto = median(ln.caja[3] - ln.caja[1] for ln in cuerpo)
    if max(s_izq, s_der) < max(0.02 * ancho, 0.25 * alto):
        return None
    if s_der <= _RAZON_BORDE_DERECHO * s_izq:
        return True
    if s_izq <= _RAZON_BORDE_DERECHO * s_der:
        return False
    return None


def _alineaciones(tabla: TablaDoc) -> dict[int, tuple[str, str]]:
    """``{id(celda): (horizontal, vertical)}``.

    Con reglas la caja de la celda es exacta y cada celda decide por sí misma. Sin reglas (nivel 3)
    la caja es aproximada: la horizontal se decide por columna y la vertical por fila (consenso).
    """
    propias = {id(c): (_alineacion_h(c), _alineacion_v(c)) for c in tabla.celdas}
    if tabla.origen == "reglas":
        return propias
    por_col: dict[int, list[str]] = {}
    por_fila: dict[int, list[str]] = {}
    for c in tabla.celdas:
        if c.lineas:
            por_col.setdefault(c.columna, []).append(propias[id(c)][0])
            por_fila.setdefault(c.fila, []).append(propias[id(c)][1])
    por_col_h = {}
    for col in {c.columna for c in tabla.celdas}:
        derecha = _columna_numerica_a_la_derecha(tabla, col)
        por_col_h[col] = ("right" if derecha else "left") if derecha is not None             else _consenso(por_col.get(col, []), "left")
    return {id(c): (por_col_h[c.columna], _consenso(por_fila.get(c.fila, []), "top")) for c in tabla.celdas}


# ------------------------------------- tabla -------------------------------------

def _config_tabla(tabla_docx, anchos_pt: list[float], sangria_pt: float) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tbl_pr = tabla_docx._tbl.tblPr
    for tag in ("w:tblW", "w:tblInd", "w:tblLayout", "w:tblCellMar", "w:jc"):
        previo = tbl_pr.find(qn(tag))
        if previo is not None:
            tbl_pr.remove(previo)
    ancho = OxmlElement("w:tblW")
    ancho.set(qn("w:w"), str(int(round(sum(anchos_pt) * 20))))
    ancho.set(qn("w:type"), "dxa")
    ind = OxmlElement("w:tblInd")
    ind.set(qn("w:w"), str(int(round(sangria_pt * 20))))
    ind.set(qn("w:type"), "dxa")
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    mar = OxmlElement("w:tblCellMar")
    for lado, v in (("top", 0), ("left", _MARGEN_CELDA_DXA), ("bottom", 0),
                    ("right", _MARGEN_CELDA_DXA)):
        el = OxmlElement(f"w:{lado}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    # orden del esquema: tblStyle, ..., tblW, jc, ..., tblInd, tblBorders, shd, tblLayout, tblCellMar
    for el in (ancho, ind, lay, mar):
        tbl_pr.append(el)
    # tblStyle (si lo hay) debe ir primero y el resto conservar el orden: se reordena
    orden = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
             "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd",
             "tblLayout", "tblCellMar", "tblLook"]
    hijos = sorted(list(tbl_pr), key=lambda e: orden.index(e.tag.split("}")[1])
                   if e.tag.split("}")[1] in orden else len(orden))
    for h in list(tbl_pr):
        tbl_pr.remove(h)
    for h in hijos:
        tbl_pr.append(h)
    grid = tabla_docx._tbl.tblGrid
    for col, w in zip(grid.findall(qn("w:gridCol")), anchos_pt):
        col.set(qn("w:w"), str(int(round(w * 20))))


def agregar_tabla(contenedor, tabla: TablaDoc, *, esc: float, ancho_max_pt: float,
                  sangria_pt: float = 0.0):
    """Añade ``tabla`` a ``contenedor`` (Document o celda) como tabla nativa de Word.

    ``esc``: px de la imagen corregida → pt. ``ancho_max_pt``: ancho disponible (la tabla,
    sangría incluida, nunca lo pasa). Devuelve la tabla de python-docx, o ``None`` si la tabla no se pudo armar
    y su texto salió como párrafos. Una fusión de celdas imposible (spans que se pisan) se omite y se registra.
    """
    _docx()
    filas, cols = max(1, tabla.n_filas), max(1, tabla.n_columnas)
    if filas * cols > _MAX_POSICIONES_WORD:
        _log.warning("Word: tabla de %d x %d por encima del tope de %d posiciones; sale como párrafos", filas, cols,
                     _MAX_POSICIONES_WORD)
        _tabla_como_parrafos(contenedor, tabla)
        return None
    tabla = _sujetar_a_rejilla(tabla, filas, cols)
    t = None
    try:
        disponible = max(_ANCHO_COL_MIN_PT * cols, ancho_max_pt - max(0.0, sangria_pt))
        anchos = _anchos_pt(tabla, esc, disponible)
        altos = _altos_pt(tabla, esc)
        t = contenedor.add_table(rows=filas, cols=cols)
        _armar(t, tabla, filas, cols, esc, anchos, altos, sangria_pt)
    except Exception as exc:  # noqa: BLE001 - una tabla que no se puede armar no tumba el Word de la página
        # tabla incoherente que python-docx no puede representar: fuera la tabla a medio hacer y su texto como párrafos
        if t is not None:
            t._tbl.getparent().remove(t._tbl)
        _log.warning("Word: tabla de %d x %d imposible de armar (%s); sale como párrafos", filas, cols,
                     type(exc).__name__)
        _tabla_como_parrafos(contenedor, tabla)
        return None
    return t


def _sujetar_a_rejilla(tabla: TablaDoc, filas: int, cols: int) -> TablaDoc:
    """D-8: una celda con posición o span fuera de la rejilla se descartaba ENTERA con su texto. Se sujeta a la rejilla
    (posición dentro, span mínimo 1 y sin pasar del borde). Una tabla coherente devuelve el MISMO objeto."""
    def fuera(c) -> bool:
        return not (0 <= c.fila < filas and 0 <= c.columna < cols and c.rowspan >= 1 and c.colspan >= 1
                    and c.fila + c.rowspan <= filas and c.columna + c.colspan <= cols)

    if not any(fuera(c) for c in tabla.celdas):
        return tabla
    nuevas = []
    for c in tabla.celdas:
        if fuera(c):
            f, k = min(max(c.fila, 0), filas - 1), min(max(c.columna, 0), cols - 1)
            c = dataclasses.replace(c, fila=f, columna=k, rowspan=min(max(c.rowspan, 1), filas - f),
                                    colspan=min(max(c.colspan, 1), cols - k))
        nuevas.append(c)
    return dataclasses.replace(tabla, celdas=nuevas)


def _tabla_como_parrafos(contenedor, tabla: TablaDoc) -> None:
    """Una fila por párrafo, celdas separadas por tabulador, en orden de fila y columna."""
    filas: dict[int, list[CeldaDoc]] = {}
    for c in tabla.celdas:
        filas.setdefault(c.fila, []).append(c)
    for f in sorted(filas):
        texto = "	".join(texto_xml(c.texto) for c in sorted(filas[f], key=lambda c: c.columna) if c.texto)
        if texto:
            contenedor.add_paragraph(texto)


def _fusion_rectangulo(t, rejilla, cols: int, f1: int, c1: int, f2: int, c2: int):
    """Lo mismo que ``Table.cell(f1, c1).merge(Table.cell(f2, c2))`` cuando el rectángulo son celdas sueltas: los mismos
    ``_span_to_width`` de ``CT_Tc._grow_to``, fila por fila y en el mismo orden (XML idéntico), pero tomando cada celda de
    la rejilla en vez de ``_tc_below``, que recorre la tabla entera por fila (una vertical de 512 filas, ~1 s)."""
    from docx.oxml.simpletypes import ST_Merge
    from docx.table import _Cell

    ancho, alto = c2 - c1 + 1, f2 - f1 + 1
    arriba = rejilla[f1 * cols + c1]._tc
    for k in range(alto):
        tc = rejilla[(f1 + k) * cols + c1]._tc
        tc._span_to_width(ancho, arriba, (None if alto == 1 else ST_Merge.RESTART) if k == 0 else ST_Merge.CONTINUE)
    return _Cell(arriba, t)


def _fusion_transaccional(t, a, b):
    """``(a.merge(b), filas copiadas)``, o ``(None, filas)`` sin dejar rastro si python-docx no puede (span no rectangular, columna sin celda):
    su ``merge`` puede fallar a MEDIO hacer (``_swallow_next_tc``, ``_tc_below``), así que las filas que toca se copian
    antes y se reponen si falla."""
    ta, tb = a._tc, b._tc
    try:
        # las ocho propiedades que ``_span_dimensions`` lee ANTES de tocar nada: si una falla, merge fallaría igual
        arriba = min(ta.top, tb.top)
        abajo = max(ta.bottom, tb.bottom)
        _ = (ta.left, ta.right, tb.left, tb.right)
    except Exception:  # noqa: BLE001
        return None, 0
    trs = t._tbl.tr_lst[arriba:abajo]
    copias = [copy.deepcopy(tr) for tr in trs]
    try:
        return a.merge(b), len(trs)
    except Exception:  # noqa: BLE001
        for tr, cp in zip(trs, copias):
            tr.getparent().replace(tr, cp)
        return None, len(trs)


def _armar(t, tabla: TablaDoc, filas: int, cols: int, esc: float, anchos, altos, sangria_pt: float) -> None:
    from docx.enum.table import WD_ROW_HEIGHT_RULE
    from docx.shared import Pt

    t.autofit = False
    _config_tabla(t, anchos, sangria_pt)
    # ``Table.cell`` de python-docx recorre la tabla ENTERA en cada llamada: con una llamada por celda el costo era
    # cuadrático (900 celdas 37 s; una rejilla hostil de 200 x 200, horas). La rejilla se arma UNA vez y se mantiene
    # a mano tras cada fusión, con las mismas celdas que devolvería ``t.cell``.
    rejilla = list(t._cells)
    for i, fila_docx in enumerate(t.rows):
        fila_docx.height = Pt(altos[i] if i < len(altos) else _ALTO_FILA_MIN_PT)
        fila_docx.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
        for j in range(cols):
            rejilla[i * cols + j].width = Pt(anchos[j])
    efectivos = _bordes_efectivos(tabla)
    alin = _alineaciones(tabla)
    validas = []
    for c in tabla.celdas:
        f2, c2 = c.fila + c.rowspan - 1, c.columna + c.colspan - 1
        if 0 <= c.fila <= f2 < filas and 0 <= c.columna <= c2 < cols:
            validas.append((c, f2, c2))
    fundidas = np.zeros((filas, cols), bool)       # posiciones dentro de una fusión (de más nunca de menos)
    trabajo, omitidas = 0, 0
    for c, f2, c2 in validas:
        if (f2, c2) == (c.fila, c.columna):
            continue
        if not fundidas[c.fila:f2 + 1, c.columna:c2 + 1].any():
            # todo el rectángulo son celdas sueltas: la fusión no puede fallar y ocupa exactamente el rectángulo
            fundida = _fusion_rectangulo(t, rejilla, cols, c.fila, c.columna, f2, c2)
            fundidas[c.fila:f2 + 1, c.columna:c2 + 1] = True
            for i in range(c.fila, f2 + 1):
                for j in range(c.columna, c2 + 1):
                    rejilla[i * cols + j] = fundida
            continue
        # pisa una fusión previa (tabla incoherente): python-docx la hace crecer o la rechaza; la rejilla se rehace
        # entera para dar las mismas celdas que ``t.cell``, dentro del presupuesto
        if trabajo + filas * cols > _PRESUPUESTO_REJILLA:
            omitidas += 1
            continue
        trabajo += filas * cols
        fundida, copiadas = _fusion_transaccional(t, rejilla[c.fila * cols + c.columna], rejilla[f2 * cols + c2])
        trabajo += copiadas * cols
        rejilla = list(t._cells)
        if fundida is None:
            omitidas += 1
            continue
        tc = fundida._tc
        for k, celda_docx in enumerate(rejilla):
            if celda_docx._tc is tc:
                fundidas[k // cols, k % cols] = True
    if omitidas:
        _log.warning("Word: %d fusiones de celdas omitidas en una tabla incoherente de %d x %d", omitidas, filas, cols)
    # Dos celdas lógicas en la MISMA posición (etiqueta chica y valor, p. ej.) comparten la celda de
    # Word: cada una entra como sus propios párrafos, con su tamaño y alineación, de arriba abajo.
    # Una celda de Word que recibe más de ``_MAX_LOGICAS_POR_CELDA`` celdas lógicas (tabla incoherente: un span de toda la
    # tabla con todas sus celdas debajo) escribía cada una recorriendo los párrafos ya puestos: cuadrático (512 x 60, más
    # de 5 min). Las que sobran van juntas en un párrafo al final: su texto no se pierde.
    vistas: set[tuple[int, int]] = set()
    por_celda: dict[int, int] = {}
    sobrantes: dict[int, tuple[object, list[str]]] = {}
    for c, _f2, _c2 in sorted(validas, key=lambda v: (v[0].caja[1], v[0].caja[0])):
        destino = rejilla[c.fila * cols + c.columna]
        n = por_celda.get(id(destino._tc), 0)
        por_celda[id(destino._tc)] = n + 1
        if n >= _MAX_LOGICAS_POR_CELDA:
            if c.texto:
                sobrantes.setdefault(id(destino._tc), (destino, []))[1].append(texto_xml(c.texto))
            continue
        clave = (c.fila, c.columna)
        primera = clave not in vistas
        if primera:
            _poner_bordes(destino, efectivos[id(c)])
            _poner_fondo(destino, getattr(c, "fondo", ""))
        vistas.add(clave)
        _escribir_celda(destino, c, esc, *alin[id(c)], primera=primera)
    for destino, textos in sobrantes.values():
        destino.add_paragraph(" ".join(textos))
    if sobrantes:
        _log.warning("Word: %d celdas de Word con más de %d celdas lógicas; el resto va en un párrafo", len(sobrantes),
                     _MAX_LOGICAS_POR_CELDA)
