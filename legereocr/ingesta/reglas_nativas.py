"""Reglas (líneas) vectoriales de una página PDF nativa, en el marco visual de la página.

Una tabla con bordes dibujados lleva sus líneas EXACTAS en el content stream: leerlas
es más fiable que buscarlas en el render (una línea gris de 0.5 pt a 300 DPI queda
bajo el umbral de Otsu y la tabla entera desaparece). El resultado alimenta el
motor de líneas (``salidas.estructura_tabla``) en lugar de la morfología sobre píxeles.

Se recogen, de los objetos ruta de pdfium:

* segmentos horizontales/verticales de rutas con trazo (líneas sueltas, rejillas
  dibujadas de un solo trazo, bordes de rectángulos), con la matriz del objeto;
* rellenos finos (rectángulos de <= ``GROSOR_MAX_PT`` usados como línea).

Cada regla sale como caja ``(x0, y0, x1, y1)`` en puntos VISUALES (origen
arriba-izquierda, ``/Rotate`` aplicado). Fondos de color y rectángulos grandes
rellenos NO son reglas. Acotado: ``TOPE_OBJETOS`` rutas por página (entrada hostil).
"""

from __future__ import annotations

import ctypes

import pypdfium2.raw as pdfium_c

GROSOR_MAX_PT = 3.0          # un relleno más fino que esto es una línea, no un fondo
LARGO_MIN_PT = 4.0           # reglas más cortas son marcas, no bordes de celda
TOLERANCIA_EJE_PT = 0.6      # un segmento es H/V si se desvía menos que esto
TOPE_OBJETOS = 30000

_SEG_MOVETO = getattr(pdfium_c, "FPDF_SEGMENT_MOVETO", 2)
_SEG_LINETO = getattr(pdfium_c, "FPDF_SEGMENT_LINETO", 1)


def _punto(segmento) -> tuple[float, float]:
    x, y = ctypes.c_float(), ctypes.c_float()
    pdfium_c.FPDFPathSegment_GetPoint(segmento, ctypes.byref(x), ctypes.byref(y))
    return x.value, y.value


def _segmentos_de_ruta(obj) -> list[tuple[float, float, float, float]]:
    """Segmentos rectos (x0, y0, x1, y1) de la ruta, ya en espacio de página."""
    n = pdfium_c.FPDFPath_CountSegments(obj.raw)
    if n <= 0 or n > 4000:
        return []
    m = pdfium_c.FS_MATRIX()
    pdfium_c.FPDFPageObj_GetMatrix(obj.raw, ctypes.byref(m))
    segs: list[tuple[float, float, float, float]] = []
    inicio = actual = None
    for i in range(n):
        s = pdfium_c.FPDFPath_GetPathSegment(obj.raw, i)
        tipo = pdfium_c.FPDFPathSegment_GetType(s)
        if tipo not in (_SEG_MOVETO, _SEG_LINETO):
            actual = None                           # curva: no es regla
            continue
        px, py = _punto(s)
        p = (m.a * px + m.c * py + m.e, m.b * px + m.d * py + m.f)
        if tipo == _SEG_MOVETO:
            inicio = actual = p
        elif actual is not None:
            segs.append((actual[0], actual[1], p[0], p[1]))
            actual = p
        if pdfium_c.FPDFPathSegment_GetClose(s) and inicio is not None and actual is not None:
            segs.append((actual[0], actual[1], inicio[0], inicio[1]))
            actual = inicio
    return segs


def extraer_reglas(pagina_pdf, ancho_pt: float, alto_pt: float) -> list[tuple[float, float, float, float]]:
    """Reglas de la página en pt visuales; ``[]`` si no hay o algo falla (nunca lanza)."""
    from .pdf import _caja_visual, marco_pagina   # ciclo: pdf.py importa este módulo
    try:
        rotacion, base_w, base_h, ox, oy = marco_pagina(pagina_pdf)
        reglas: list[tuple[float, float, float, float]] = []
        for n, obj in enumerate(pagina_pdf.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_PATH,))):
            if n >= TOPE_OBJETOS:
                break
            try:
                crudas = _reglas_de_objeto(obj)
            except Exception:
                continue
            for l, b, r, t in crudas:
                reglas.append(_caja_visual(l, b, r, t, rotacion, base_w, base_h, ox, oy))
        return reglas
    except Exception:
        return []


def _reglas_de_objeto(obj) -> list[tuple[float, float, float, float]]:
    """Cajas (l, b, r, t) en espacio de página de las reglas de UNA ruta."""
    relleno, trazo = ctypes.c_int(), ctypes.c_int()
    pdfium_c.FPDFPath_GetDrawMode(obj.raw, ctypes.byref(relleno), ctypes.byref(trazo))
    out: list[tuple[float, float, float, float]] = []
    l, b, r, t = obj.get_bounds()
    if trazo.value:
        for x0, y0, x1, y1 in _segmentos_de_ruta(obj):
            dx, dy = abs(x1 - x0), abs(y1 - y0)
            if dy <= TOLERANCIA_EJE_PT and dx >= LARGO_MIN_PT:
                out.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
            elif dx <= TOLERANCIA_EJE_PT and dy >= LARGO_MIN_PT:
                out.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        if out:
            return out
    if relleno.value and not trazo.value:
        ancho, alto = r - l, t - b
        if min(ancho, alto) <= GROSOR_MAX_PT and max(ancho, alto) >= LARGO_MIN_PT:
            out.append((l, b, r, t))
    return out
