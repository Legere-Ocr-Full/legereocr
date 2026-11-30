"""Vista hOCR 1.2 del JSON canónico: XHTML con las clases y propiedades de la spec.

hOCR (https://kba.github.io/hocr-spec/1.2/) es el formato de interoperabilidad
clásico del OCR: visores, correctores humanos y herramientas tipo hocr-tools
lo consumen. Esta vista deriva del ``Documento`` canónico sin tocar inferencia
. Estructura emitida:

- ``ocr_page`` (div) con ``image "ruta"``, ``bbox 0 0 ancho alto`` y
  ``ppageno`` (0-based, el ``Pagina.indice``);
- ``ocr_carea`` (div) + ``ocr_par`` (p): uno por bloque de la capa relacional
  si la página trae ``bloques``; si no, un único carea/par por
  página (``_comun.bloques_de``);
- ``ocr_line`` (span) con ``bbox`` y ``baseline`` ESTIMADA desde la caja:
  pendiente 0 (el deskew ya corrió aguas arriba) y constante
  ``-round(0.2 * alto_de_caja)`` — la baseline tipográfica suele quedar ~20 %
  del alto por encima del borde inferior (hueco de descendentes). Es una
  estimación geométrica, no una medición del modelo;
- ``ocrx_word`` (span) con ``bbox`` y ``x_wconf`` entero 0-100 desde la
  confianza. Si las palabras CTC de la línea no reconstruyen exactamente su
  texto (o no traen cajas reales) la línea entera va como UNA palabra con la
  caja y la confianza de la línea: la concatenación de las ``ocrx_word`` de
  una línea (separadas por un espacio) SIEMPRE es el texto de la línea.

Espacio de coordenadas: por DEFECTO los ``bbox`` van en píxeles ENTEROS del
ARCHIVO ORIGINAL, recortados a su lienzo: se deshacen el giro de 90/180/270, el
enderezado y la escala del preprocesado con la ``Pagina.transformacion`` (la misma
inversión del PDF buscable). El ``bbox`` de ``ocr_page`` es ese lienzo (en una
imagen, sus píxeles; en un PDF, la página rasterizada al DPI de ingesta, el mismo
espacio en que se midió) y ``scan_res`` lleva su DPI cuando se conoce.
``LEGERE_ESPACIO_SALIDAS=corregida`` (o ``espacio="corregida"``) conserva el
contrato histórico: ``bbox`` en la imagen CORREGIDA de ``tipos.py``, byte a byte.
Las FOTOS aplanadas (``Transformacion.invertible`` falso) no admiten el mapeo
inverso: en cualquier modo su ``ocr_page`` lleva ``x_aplanada 1`` y los ``bbox``
quedan en la imagen corregida, no sobre ``image``.

Páginas nativas (capa de texto del PDF) o sin ninguna caja real: la spec no
contempla ``ocr_line`` sin ``bbox`` válido y aquí NO se fabrica geometría — el
texto va plano dentro del ``ocr_par`` (un salto de línea por línea original),
sin ``ocr_line``/``ocrx_word`` y sin propiedades ``bbox`` en carea/par.

A diferencia de ``texto()``/``layout_texto()``, esta vista emite TODAS las
líneas, dudosas incluidas: lleva la confianza explícita por palabra y filtrar
es decisión del consumidor (misma política que el PDF buscable).
"""

from __future__ import annotations

from pathlib import Path

from legereocr.salidas._origen import comprobar_imagenes_de_anonimizado
from legereocr.salidas._comun import (bloques_de, confianza_pct,
                                      pagina_con_geometria)
from legereocr.salidas.geometria_palabras import (ImagenesDePagina, dpi_de_salida, espacio_de_salida, mapa_a_original,
                                                  renglones_de_bloque)
from legereocr.salidas._xml import escapar_xml as escape
from legereocr.tipos import Documento, Linea, Pagina

__all__ = ["hocr"]

# Lo que esta implementación emite, declarado en la meta ocr-capabilities.
CAPACIDADES = "ocr_page ocr_carea ocr_par ocr_line ocrx_word"
# La baseline se estima a esta fracción del alto de la caja por encima del
# borde inferior (hueco típico de descendentes en tipografías latinas).
FRACCION_DESCENDENTES = 0.2


def hocr(doc: Documento, imagenes=None, espacio: str | None = None) -> str:
    """Documento completo como hOCR 1.2 (string XHTML, bien formado, UTF-8).

    ``imagenes`` (opcional): ``{indice: ndarray}`` con la imagen corregida de cada página; si falta, la imagen se toma del
    archivo de origen. Con imagen, las cajas se ajustan a la tinta (``salidas.geometria_palabras``).
    ``espacio``: ``"original"`` (por defecto: ``bbox`` en píxeles del archivo original, deshaciendo giro, enderezado y escala)
    o ``"corregida"`` (la imagen corregida, contrato histórico); ver ``LEGERE_ESPACIO_SALIDAS``.
    """
    comprobar_imagenes_de_anonimizado(doc, imagenes)
    fuente = ImagenesDePagina(doc, imagenes)
    original = espacio_de_salida(espacio) == "original"
    paginas = [_pagina_html(pagina, doc.ruta, fuente, original) for pagina in doc.paginas]
    cuerpo = ("\n".join(paginas) + "\n") if paginas else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"\n'
        ' "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        ' <head>\n'
        f'  <title>{escape(Path(doc.ruta).name)}</title>\n'
        '  <meta http-equiv="Content-Type" content="text/html;charset=utf-8"/>\n'
        f'  <meta name="ocr-system" content="{_attr("LegereOCR " + doc.version_pipeline)}"/>\n'
        f'  <meta name="ocr-capabilities" content="{CAPACIDADES}"/>\n'
        f'  <meta name="ocr-number-of-pages" content="{len(doc.paginas)}"/>\n'
        ' </head>\n'
        ' <body>\n'
        f'{cuerpo}'
        ' </body>\n'
        '</html>\n'
    )


# ------------------------------- internos -------------------------------


def _attr(valor: str) -> str:
    """Escape para VALORES de atributo (las comillas dobles delimitan)."""
    return escape(valor, {'"': "&quot;"})


def _pagina_html(pagina: Pagina, ruta: str, fuente: ImagenesDePagina, original: bool = False) -> str:
    n = pagina.indice + 1
    mapa = mapa_a_original(pagina, ruta) if original and pagina_con_geometria(pagina) else None
    ancho, alto = (mapa.ancho, mapa.alto) if mapa else (pagina.ancho, pagina.alto)
    # La gramática de propiedades usa comillas dobles para ``image``: una
    # comilla embebida en la ruta rompería el parseo del título — se retira.
    imagen = str(ruta).replace('"', "")
    titulo = (f'image "{imagen}"; bbox 0 0 {ancho} {alto}; '
              f'ppageno {pagina.indice}')
    dpi = dpi_de_salida(pagina, ruta) if original and pagina.transformacion.invertible else 0
    if dpi:
        titulo += f"; scan_res {dpi} {dpi}"
    if not pagina.transformacion.invertible:
        titulo += "; x_aplanada 1"
    abre = f'  <div class="ocr_page" id="page_{n}" title="{_attr(titulo)}">'
    bloques = bloques_de(pagina)
    if not bloques:
        return f"{abre}</div>"
    if not pagina_con_geometria(pagina):
        cuerpo = _bloques_solo_texto(bloques, n)
    else:
        cuerpo = _bloques_con_cajas(bloques, pagina, n, fuente.gris(pagina), mapa)
    return f"{abre}\n{cuerpo}\n  </div>"


def _bloques_solo_texto(bloques: list[list[Linea]], n: int) -> str:
    """Rama sin geometría: el texto plano dentro del par, sin propiedades."""
    partes = []
    for b, lineas in enumerate(bloques, 1):
        texto = escape("\n".join(linea.texto for linea in lineas))
        partes.append(
            f'   <div class="ocr_carea" id="carea_{n}_{b}">\n'
            f'    <p class="ocr_par" id="par_{n}_{b}">{texto}</p>\n'
            '   </div>')
    return "\n".join(partes)


def _bloques_con_cajas(bloques: list[list[Linea]], pagina: Pagina, n: int, gris, mapa=None) -> str:
    partes = []
    contadores = {"linea": 0, "palabra": 0}
    for b, lineas in enumerate(bloques, 1):
        renglones = renglones_de_bloque(lineas, pagina, gris, mapa)
        spans = [_renglon_html(r, n, contadores) for r in renglones]
        union = _union([r.caja for r in renglones])
        bbox = f"bbox {union[0]} {union[1]} {union[2]} {union[3]}"
        cuerpo = "\n".join(spans)
        partes.append(
            f'   <div class="ocr_carea" id="carea_{n}_{b}" title="{bbox}">\n'
            f'    <p class="ocr_par" id="par_{n}_{b}" title="{bbox}">\n'
            f'{cuerpo}\n'
            '    </p>\n'
            '   </div>')
    return "\n".join(partes)


def _renglon_html(renglon, n: int, contadores: dict) -> str:
    contadores["linea"] += 1
    x0, y0, x1, y1 = renglon.caja
    constante = -round(FRACCION_DESCENDENTES * (y1 - y0))
    titulo = f"bbox {x0} {y0} {x1} {y1}; baseline 0 {constante}"
    palabras = []
    for palabra, (wx0, wy0, wx1, wy1) in zip(renglon.palabras, renglon.cajas):
        contadores["palabra"] += 1
        palabras.append(
            f'<span class="ocrx_word" id="word_{n}_{contadores["palabra"]}" '
            f'title="bbox {wx0} {wy0} {wx1} {wy1}; '
            f'x_wconf {confianza_pct(palabra.confianza)}">'
            f'{escape(palabra.texto)}</span>')
    # Un espacio entre palabras: la extracción ingenua de texto del span de línea reproduce el texto del renglón.
    cuerpo = " ".join(palabras)
    return (f'     <span class="ocr_line" id="line_{n}_{contadores["linea"]}" '
            f'title="{titulo}">{cuerpo}</span>')


def _union(cajas: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    return (min(c[0] for c in cajas), min(c[1] for c in cajas),
            max(c[2] for c in cajas), max(c[3] for c in cajas))
