"""SVG vectorial de una foto o escaneo: letras calcadas (Bezier subpixel), texto OCR opcional.

Un archivo por página (``salida`` si el documento tiene una; ``<salida>_p001.svg``... si tiene varias). El SVG que sale
es SOLO geometría y texto: sin scripts, sin hojas de estilo, sin referencias externas (``href``, ``url()``, ``<image>``,
``<foreignObject>``, ``<use>``) y con todo el texto escapado con ``salidas._xml``. Ver ``salidas._vectorial`` (modos y
relleno) y ``salidas._calco`` (el trazador y sus topes).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from legereocr import limites
from legereocr.salidas._origen import comprobar_imagenes_de_anonimizado
from legereocr.salidas._vectorial import (MAX_BYTES_PAGINA_DEFECTO, PaginaVectorial, PresupuestoBytes,
                                          comprobar_no_es_origen, disponer_palabras, paginas_vectoriales)
from legereocr.salidas._xml import escapar_xml

__all__ = ["svg", "pagina_a_svg"]

MAX_BYTES_DEFECTO = MAX_BYTES_PAGINA_DEFECTO
_ENCABEZADO = '<?xml version="1.0" encoding="UTF-8"?>\n'
_FUENTE = "Helvetica, Arial, sans-serif"


def _cent(v: int) -> str:
    """Entero en centésimas -> texto decimal mínimo (sin ceros finales)."""
    if v == 0:
        return "0"
    s = "-" if v < 0 else ""
    e, d = divmod(abs(v), 100)
    if d == 0:
        return f"{s}{e}"
    return f"{s}{e}.{d // 10}" if d % 10 == 0 else f"{s}{e}.{d:02d}"


def _num(v: float) -> str:
    if not np.isfinite(v):
        raise ValueError("coordenada no finita en el SVG")
    return _cent(int(round(float(v) * 100)))


_LIM_TABLA = 6000        # |valor| en unidades de la tabla de textos (60 px relativos con 2 decimales)
_TABLAS: dict[int, list] = {}


def _tabla_numeros(decimales: int) -> list:
    """Texto de cada entero en [-_LIM_TABLA, _LIM_TABLA] (unidad 10**-decimales): un índice en vez de una llamada."""
    t = _TABLAS.get(decimales)
    if t is None:
        f = _cent if decimales == 2 else _dec
        t = _TABLAS[decimales] = [f(v) for v in range(-_LIM_TABLA, _LIM_TABLA + 1)]
    return t


def _dec(v: int) -> str:
    """Entero en décimas -> texto decimal mínimo."""
    if v == 0:
        return "0"
    s = "-" if v < 0 else ""
    e, d = divmod(abs(v), 10)
    return f"{s}{e}" if d == 0 else f"{s}{e}.{d}"


def _d_contorno(c: np.ndarray, decimales: int = 2) -> str:
    """Un contorno (k,4,2) en px (centro de pixel = entero) -> subruta ``M..c..z`` con coordenadas relativas.

    Se redondea primero la posición ABSOLUTA a la unidad (centésimas o, con ``decimales=1``, décimas) y luego se resta:
    el error no se acumula.
    """
    u = 10 ** decimales
    f = _cent if decimales == 2 else _dec
    q = np.rint((c.astype(np.float64) + 0.5) * u).astype(np.int64)
    rel = (q[:, 1:, :] - q[:, 0:1, :]).reshape(-1)
    tabla = _tabla_numeros(decimales)
    if len(rel) and (int(rel.max()) > _LIM_TABLA or int(rel.min()) < -_LIM_TABLA):
        cuerpo = " ".join(f(int(v)) for v in rel.tolist())
    else:
        cuerpo = " ".join([tabla[v] for v in (rel + _LIM_TABLA).tolist()])
    return "M%s %s" % (f(int(q[0, 0, 0])), f(int(q[0, 0, 1]))) + "c" + cuerpo + "z"


def _hex(bgr) -> str:
    return "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0])


def _atributos_estilo(negrita: bool, cursiva: bool, familia: str = "sans") -> str:
    attr = ""
    if familia in _FAMILIAS_SVG:
        attr += ' font-family="%s"' % _FAMILIAS_SVG[familia]
    if negrita:
        attr += ' font-weight="bold"'
    if cursiva:
        attr += ' font-style="italic"'
    return attr


def _texto_linea(tv, pv: PaginaVectorial) -> str:
    ln = tv.linea
    x0, y0, x1, y1 = ln.caja
    alto_linea = y1 - y0
    tam_px = tv.tam_pt / pv.esc
    attr = 'font-size="%s"' % _num(tam_px)
    if tv.familia in _FAMILIAS_SVG:
        attr += ' font-family="%s"' % _FAMILIAS_SVG[tv.familia]
    if tv.negrita:
        attr += ' font-weight="bold"'
    attr += ' fill="%s"' % _hex(tv.color)
    if not tv.visible:
        attr += ' fill-opacity="0"'
    y_base = y1 - 0.18 * alto_linea
    trozos = ['<tspan x="%s" textLength="%s" lengthAdjust="spacingAndGlyphs"%s>%s</tspan>'
              % (_num(bx), _num(ancho), _atributos_estilo(neg and not tv.negrita, cur) if (neg or cur) else "",
                 escapar_xml(texto.strip()))
              for texto, bx, ancho, (neg, cur) in disponer_palabras(ln, tv.tam_pt, pv.esc, tv.negrita, tv.familia,
                                                                    tv.estilos, con_estilo=True)]
    return '<text y="%s" %s>%s</text>' % (_num(y_base), attr, " ".join(trozos))


_FAMILIAS_SVG = {"serif": "'Times New Roman', Times, 'Liberation Serif', serif",
                 "mono": "'Courier New', Courier, 'Liberation Mono', monospace"}


def _clave_corrida(c) -> tuple:
    return (c.familia, c.negrita, c.cursiva, round(c.tam_pt, 2), round(c.y_base, 2), c.color)


def _texto_nativo(tv, pv: PaginaVectorial) -> str:
    """Texto de una página NATIVA: una ``<text>`` por tramo seguido de la misma fuente, tamaño y línea base; cada corrida
    en su sitio exacto (``x``) y con su ancho (``textLength``)."""
    salida = []
    cs = tv.corridas
    k = 0
    while k < len(cs):
        c = cs[k]
        grupo = [c]
        k += 1
        while k < len(cs) and _clave_corrida(cs[k]) == _clave_corrida(c):
            grupo.append(cs[k])
            k += 1
        attr = 'font-size="%s"' % _num(c.tam_pt / pv.esc) + _atributos_estilo(c.negrita, c.cursiva, c.familia)
        attr += ' fill="%s"' % _hex(c.color)
        trozos = []
        for j, g in enumerate(grupo):
            if j and g.espacio_antes:
                trozos.append(" ")
            trozos.append('<tspan x="%s" textLength="%s" lengthAdjust="spacingAndGlyphs">%s</tspan>'
                          % (_num(g.x), _num(g.ancho), escapar_xml(g.texto)))
        salida.append('<text y="%s" %s>%s</text>' % (_num(c.y_base), attr, "".join(trozos)))
    return "\n".join(salida)


def pagina_a_svg(pv: PaginaVectorial, max_bytes: int | None = None) -> str:
    """``PaginaVectorial`` -> documento SVG (str). Si pasa de ``max_bytes`` se detiene y lo anota en ``pv.avisos``."""
    max_bytes = limites._entero_no_negativo("LEGERE_SVG_MAX_BYTES", MAX_BYTES_DEFECTO) if max_bytes is None else max_bytes
    w_pt, h_pt = pv.ancho * pv.esc, pv.alto * pv.esc
    out = [_ENCABEZADO,
           '<svg xmlns="http://www.w3.org/2000/svg" width="%spt" height="%spt" viewBox="0 0 %d %d">\n'
           % (_num(w_pt), _num(h_pt), pv.ancho, pv.alto),
           '<rect width="%d" height="%d" fill="%s"/>\n' % (pv.ancho, pv.alto, _hex(pv.papel))]
    total = sum(len(x) for x in out)
    cortado = False
    for color, ids in pv.grupos:
        sub = []
        for i in ids:
            d = _d_contorno(pv.calco.contornos[i], getattr(pv, "precision", 2))
            sub.append(d)
            total += len(d)
            if max_bytes and total > max_bytes:
                cortado = True
                break
        out.append('<path fill="%s" fill-rule="evenodd" d="%s"/>\n' % (_hex(color), "".join(sub)))
        if cortado:
            pv.avisos.append(f"el SVG pasó de {max_bytes} bytes (LEGERE_SVG_MAX_BYTES): se cortó el dibujo")
            break
    if pv.textos and not cortado:
        out.append('<g font-family="%s">\n' % _FUENTE)
        for tv in pv.textos:
            out.append((_texto_nativo(tv, pv) if tv.corridas else _texto_linea(tv, pv)) + "\n")
        out.append("</g>\n")
    out.append("</svg>\n")
    return "".join(out)


def _rutas_salida(salida: str | Path, n: int) -> list[Path]:
    base = Path(salida)
    if n <= 1:
        return [base]
    return [base.with_name(f"{base.stem}_p{i + 1:03d}{base.suffix or '.svg'}") for i in range(n)]


def svg(doc, salida: str | Path, imagenes: dict | None = None, **opciones) -> list[Path]:
    """Escribe el SVG de cada página de ``doc`` (un archivo por página). Devuelve las rutas.

    ``imagenes``: ``{indice_de_pagina: ndarray BGR corregido}`` (obligatorio: el calco sale de los píxeles).
    ``opciones``: ``modo``, ``tol``, ``ibp``, ``niveles``, ``relleno``, ``pre``, ``calibrar_nivel``, ``tope`` (ver
    ``salidas._vectorial.construir``). Los avisos de cada página (topes, tiempo) quedan en
    ``pagina.diagnostico['vectorial']['avisos']``.
    """
    if not imagenes:
        raise ValueError("svg() necesita las imágenes corregidas de las páginas (imagenes=)")
    rutas = _rutas_salida(salida, len(doc.paginas))
    comprobar_no_es_origen(getattr(doc, "ruta", None), rutas)
    comprobar_imagenes_de_anonimizado(doc, imagenes)
    from legereocr.salidas.word import _cajas_finitas      # D-9: caja NaN/inf no aborta la salida
    doc = _cajas_finitas(doc)
    presupuesto = PresupuestoBytes()
    for (pagina, pv), ruta in zip(paginas_vectoriales(doc, imagenes, bytes_doc=presupuesto, **opciones), rutas):
        if pv is None:
            texto = (_ENCABEZADO + '<svg xmlns="http://www.w3.org/2000/svg" width="612pt" height="792pt" '
                     'viewBox="0 0 612 792"><rect width="612" height="792" fill="#ffffff"/></svg>\n')
        else:
            texto = pagina_a_svg(pv, presupuesto.tope_pagina())
            n_bytes = len(texto.encode("utf-8"))
            presupuesto.usados += n_bytes
            pagina.diagnostico["vectorial"] = _resumen(pv, n_bytes)
        Path(ruta).write_text(texto, encoding="utf-8", newline="\n")
    return rutas


def _resumen(pv: PaginaVectorial, n_bytes: int) -> dict:
    return {"modo": pv.modo, "contornos": len(pv.calco.contornos), "curvas": pv.calco.n_curvas,
            "bytes": n_bytes, "ms_trazo": round(pv.calco.ms_trazo), "avisos": list(pv.avisos)}
