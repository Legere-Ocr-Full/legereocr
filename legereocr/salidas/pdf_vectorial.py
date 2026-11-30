"""PDF vectorial de una foto o escaneo: las mismas rutas Bezier que ``svg`` en operadores PDF, sin imágenes.

Una ruta par-impar por color (``f*``), fondo de papel, y el texto OCR con Helvetica base-14 (el de ``pdf_transcrito``):
visible en ``mixto``, invisible (``3 Tr``, seleccionable) en ``calco_buscable``. Sin dependencias nuevas (``pikepdf``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pikepdf

from legereocr import limites
from legereocr.salidas._comun import pagina_en_blanco
from legereocr.salidas._origen import comprobar_imagenes_de_anonimizado
from legereocr.salidas._vectorial import (MAX_BYTES_PAGINA_DEFECTO, PaginaVectorial, PresupuestoBytes,
                                          comprobar_no_es_origen, paginas_vectoriales)
from legereocr.salidas.pdf_transcrito import (CARTA_PT, _BASE14_RECURSO, _FUENTES_ESTILO, _ancho_corridas, _corridas,
                                              _fuente_base14, _ops_texto, _tj_corridas)

__all__ = ["pdf_vectorial", "ops_pagina"]

MAX_BYTES_DEFECTO = MAX_BYTES_PAGINA_DEFECTO


def _rg(bgr) -> bytes:
    return b"%.3f %.3f %.3f rg\n" % (bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0)


_FMT_CURVA = "%.2f %.2f %.2f %.2f %.2f %.2f c"


def _ops_contorno(c, esc: float, alto_pt: float) -> str:
    x = (c[..., 0] + 0.5) * esc
    y = alto_pt - (c[..., 1] + 0.5) * esc
    filas = np.stack([x[:, 1], y[:, 1], x[:, 2], y[:, 2], x[:, 3], y[:, 3]], axis=1).tolist()
    return "\n".join(["%.2f %.2f m" % (x[0, 0], y[0, 0]), *[_FMT_CURVA % tuple(f) for f in filas], "h"])


_TZ_CORRIDA = (60.0, 150.0)


def _ops_corridas(tv, esc: float, alto_pt: float) -> bytes:
    """Texto de una página NATIVA: cada corrida en su sitio exacto (origen del primer carácter y línea base del PDF),
    con su fuente base-14, su tamaño y un Tz que le da el ancho que tenía. Sin estimar la posición de nada."""
    partes = []
    cs = tv.corridas
    color = None
    for k, c in enumerate(cs):
        if c.color != color:
            color = c.color
            partes.append(_rg(color))
        solo = _corridas(c.texto, True)
        est = _ancho_corridas(solo, c.negrita, c.familia, c.cursiva) / 1000.0 * c.tam_pt
        tz = 100.0
        if est > 0:
            tz = max(_TZ_CORRIDA[0], min(_TZ_CORRIDA[1], 100.0 * c.ancho * esc / est))
        sigue_palabra = k + 1 < len(cs) and cs[k + 1].espacio_antes
        corr = _corridas(c.texto + (" " if sigue_palabra else ""), True)
        partes.append(b"BT 0 Tr %.1f Tz %.2f %.2f Td %sET\n" % (
            tz, c.x * esc, alto_pt - c.y_base * esc, _tj_corridas(corr, _FUENTES_ESTILO[(c.familia, c.negrita, c.cursiva)],
                                                                 c.tam_pt)))
    return b"".join(partes)


def ops_pagina(pv: PaginaVectorial, max_bytes: int | None = None) -> bytes:
    """Contenido de la página: papel, rutas por color y texto."""
    max_bytes = limites._entero_no_negativo("LEGERE_SVG_MAX_BYTES", MAX_BYTES_DEFECTO) if max_bytes is None else max_bytes
    w_pt, h_pt = pv.ancho * pv.esc, pv.alto * pv.esc
    out = [_rg(pv.papel), b"0 0 %.2f %.2f re f\n" % (w_pt, h_pt)]
    total = 0
    cortado = False
    for color, ids in pv.grupos:
        out.append(_rg(color))
        trozo = []
        for i in ids:
            s = _ops_contorno(pv.calco.contornos[i], pv.esc, h_pt)
            trozo.append(s)
            total += len(s)
            if max_bytes and total > max_bytes:
                cortado = True
                break
        out.append(("\n".join(trozo) + "\nf*\n").encode("latin-1"))
        if cortado:
            pv.avisos.append(f"el PDF pasó de {max_bytes} bytes (LEGERE_SVG_MAX_BYTES): se cortó el dibujo")
            break
    if not cortado:
        for tv in pv.textos:
            if tv.corridas:
                out.append(_ops_corridas(tv, pv.esc, h_pt))
                continue
            out.append(_rg(tv.color))
            out.append(_ops_texto(tv.linea, pv.pagina, pv.esc, h_pt, tam_base=tv.tam_pt, invisible=not tv.visible,
                                   negrita=tv.negrita, estilos=tv.estilos, familia=tv.familia))
    return b"".join(out)


def pdf_vectorial(doc, salida: str | Path, imagenes: dict | None = None, **opciones) -> None:
    """Escribe el PDF vectorial de ``doc`` en ``salida`` (una hoja por página)."""
    if not imagenes:
        raise ValueError("pdf_vectorial() necesita las imágenes corregidas de las páginas (imagenes=)")
    comprobar_no_es_origen(getattr(doc, "ruta", None), [salida])
    comprobar_imagenes_de_anonimizado(doc, imagenes)
    from legereocr.salidas.word import _cajas_finitas      # D-9: caja NaN/inf no aborta la salida
    doc = _cajas_finitas(doc)
    pdf = pikepdf.Pdf.new()
    fuente_glyphless = None
    presupuesto = PresupuestoBytes()            # los flujos de contenido viven en RAM hasta pdf.save
    for pagina, pv in paginas_vectoriales(doc, imagenes, bytes_doc=presupuesto, **opciones):
        if pv is None:
            pdf.add_blank_page(page_size=CARTA_PT)
            continue
        hoja = pagina_en_blanco(pdf, pv.ancho * pv.esc, pv.alto * pv.esc)
        ops = ops_pagina(pv, presupuesto.tope_pagina())
        presupuesto.usados += len(ops)
        hoja.Contents = pdf.make_stream(ops)
        fuentes = pikepdf.Dictionary(F1=_fuente_base14("Helvetica"), F2=_fuente_base14("Helvetica-Bold"))
        for nombre, base in _BASE14_RECURSO.items():          # Oblique, Times, Courier: solo los que la página usa
            if nombre not in (b"/F1", b"/F2") and nombre + b" " in ops:
                fuentes[nombre.decode()] = _fuente_base14(base)
        if b"/F3 " in ops:                                    # griego/matemáticas: Symbol base-14
            fuentes.F3 = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                            BaseFont=pikepdf.Name("/Symbol"))
        if b"/F4 " in ops:                                    # sin glifo en ninguna: texto invisible copiable
            if fuente_glyphless is None:
                from legereocr.salidas.pdf_buscable import _crear_fuente
                fuente_glyphless = _crear_fuente(pdf)
            fuentes.F4 = fuente_glyphless
        hoja.Resources = pikepdf.Dictionary(Font=fuentes)
        pagina.diagnostico["vectorial"] = {
            "modo": pv.modo, "contornos": len(pv.calco.contornos), "curvas": pv.calco.n_curvas,
            "ms_trazo": round(pv.calco.ms_trazo), "avisos": list(pv.avisos)}
    pdf.save(str(salida), compress_streams=True)
