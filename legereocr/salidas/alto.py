"""Vista ALTO v4 del JSON canónico: XML estándar archivístico (Library of Congress).

ALTO (https://www.loc.gov/standards/alto/) es el formato de los sistemas
documentales y bibliotecas digitales. Esta vista deriva del ``Documento``
canónico sin tocar inferencia. Estructura emitida:

- ``Description`` con ``MeasurementUnit`` = ``pixel`` (TODAS las medidas van
  en píxeles ENTEROS del ARCHIVO ORIGINAL por defecto: se deshacen
  giro, enderezado y escala del preprocesado con ``Pagina.transformacion`` y
  ``Page WIDTH/HEIGHT`` es ese lienzo (imagen: sus píxeles; PDF: la página
  rasterizada al DPI de ingesta). ``LEGERE_ESPACIO_SALIDAS=corregida`` da el
  contrato histórico, píxeles de la imagen CORREGIDA de ``tipos.py``, byte a
  byte. Las FOTOS aplanadas, ``Transformacion.invertible`` falso, no admiten el
  mapeo: quedan en la imagen corregida en ambos modos y la ``Page`` lleva un
  comentario que lo declara), ``fileName`` de origen y el software de OCR;
- ``Layout/Page`` (``WIDTH``/``HEIGHT`` de la página, ``PHYSICAL_IMG_NR``
  1-based) → ``PrintSpace`` a página completa → ``TextBlock``: uno por bloque
  de la capa relacional si la página trae ``bloques``; si no, uno
  único por página (``_comun.bloques_de``);
- ``TextLine`` → ``String`` con ``CONTENT``, ``HPOS``/``VPOS``/``WIDTH``/
  ``HEIGHT`` y ``WC`` (confianza 0-1 con dos decimales). El corte en palabras
  es el mismo de la vista hOCR: las palabras CTC solo se emiten una a una si
  reconstruyen exactamente el texto de su línea; si no, la línea entera viaja
  como un único ``String`` — unir los ``CONTENT`` de una línea con un espacio
  SIEMPRE devuelve su texto.

Páginas nativas (capa de texto del PDF) o sin ninguna caja real: el esquema
ALTO declara opcionales los atributos de posición, así que la estructura
``TextBlock/TextLine/String`` se conserva línea a línea SIN atributos
``HPOS``/``VPOS``/``WIDTH``/``HEIGHT`` — no se fabrica geometría que el
pipeline no midió (la rama gemela de la decisión documentada en ``hocr.py``).

Esta vista emite TODAS las líneas, dudosas incluidas, con su confianza
explícita (``WC``): filtrar es decisión del consumidor.
"""

from __future__ import annotations

from legereocr.salidas._origen import comprobar_imagenes_de_anonimizado
from legereocr.salidas._comun import (bloques_de, caja_entera, confianza_unidad,
                                      pagina_con_geometria, palabras_emitibles)
from legereocr.salidas.geometria_palabras import (ImagenesDePagina, espacio_de_salida, mapa_a_original,
                                                  renglones_de_bloque)
from legereocr.salidas._xml import escapar_xml as escape
from legereocr.tipos import Documento, Linea, Pagina

__all__ = ["alto"]

NS = "http://www.loc.gov/standards/alto/ns-v4#"
_XSI = "http://www.w3.org/2001/XMLSchema-instance"
_XSD = "http://www.loc.gov/standards/alto/v4/alto-4-4.xsd"


def alto(doc: Documento, imagenes=None, espacio: str | None = None) -> str:
    """Documento completo como ALTO v4 (string XML, bien formado, UTF-8).

    ``imagenes`` (opcional): ``{indice: ndarray}`` con la imagen corregida de cada página; si falta, la imagen se toma del
    archivo de origen. Con imagen, las cajas se ajustan a la tinta (``salidas.geometria_palabras``).
    ``espacio``: ``"original"`` (por defecto: píxeles del archivo original, deshaciendo giro, enderezado y
    escala) o ``"corregida"`` (la imagen corregida, contrato histórico); ver ``LEGERE_ESPACIO_SALIDAS``.
    """
    comprobar_imagenes_de_anonimizado(doc, imagenes)
    fuente = ImagenesDePagina(doc, imagenes)
    original = espacio_de_salida(espacio) == "original"
    paginas = [_pagina_xml(pagina, fuente, original, doc.ruta) for pagina in doc.paginas]
    cuerpo = ("\n".join(paginas) + "\n") if paginas else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<alto xmlns="{NS}" xmlns:xsi="{_XSI}" '
        f'xsi:schemaLocation="{NS} {_XSD}">\n'
        ' <Description>\n'
        '  <MeasurementUnit>pixel</MeasurementUnit>\n'
        '  <sourceImageInformation>\n'
        f'   <fileName>{escape(str(doc.ruta))}</fileName>\n'
        '  </sourceImageInformation>\n'
        '  <OCRProcessing ID="OCR_1">\n'
        '   <ocrProcessingStep>\n'
        '    <processingSoftware>\n'
        '     <softwareName>LegereOCR</softwareName>\n'
        f'     <softwareVersion>{_attr(doc.version_pipeline)}</softwareVersion>\n'
        '    </processingSoftware>\n'
        '   </ocrProcessingStep>\n'
        '  </OCRProcessing>\n'
        ' </Description>\n'
        ' <Layout>\n'
        f'{cuerpo}'
        ' </Layout>\n'
        '</alto>\n'
    )


# ------------------------------- internos -------------------------------


def _attr(valor: str) -> str:
    """Escape para valores de atributo y texto (las comillas dobles delimitan)."""
    return escape(str(valor), {'"': "&quot;"})


def _pagina_xml(pagina: Pagina, fuente: ImagenesDePagina, original: bool = False, ruta: str | None = None) -> str:
    n = pagina.indice + 1
    mapa = mapa_a_original(pagina, ruta) if original and pagina_con_geometria(pagina) else None
    ancho, alto = (mapa.ancho, mapa.alto) if mapa else (pagina.ancho, pagina.alto)
    abre = (f'  <Page ID="page_{n}" PHYSICAL_IMG_NR="{n}" '
            f'WIDTH="{ancho}" HEIGHT="{alto}">')
    if not pagina.transformacion.invertible:
        abre += ("\n   <!-- LegereOCR: foto aplanada; las coordenadas valen solo sobre "
                 "la imagen corregida, sin mapeo al original -->")
    bloques = bloques_de(pagina)
    if not bloques:
        return f"{abre}\n   <PrintSpace/>\n  </Page>"
    con_geometria = pagina_con_geometria(pagina)
    contadores = {"linea": 0, "string": 0}
    gris = fuente.gris(pagina) if con_geometria else None
    partes = [_bloque_xml(lineas, pagina, n, b, con_geometria, contadores, gris, mapa)
              for b, lineas in enumerate(bloques, 1)]
    espacio = (f'   <PrintSpace HPOS="0" VPOS="0" '
               f'WIDTH="{ancho}" HEIGHT="{alto}">')
    cuerpo = "\n".join(partes)
    return f"{abre}\n{espacio}\n{cuerpo}\n   </PrintSpace>\n  </Page>"


def _bloque_xml(lineas: list[Linea], pagina: Pagina, n: int, b: int,
                con_geometria: bool, contadores: dict, gris=None, mapa=None) -> str:
    if con_geometria:
        renglones = renglones_de_bloque(lineas, pagina, gris, mapa)
        filas = [_renglon_xml(r, n, contadores) for r in renglones]
        x0 = min(r.caja[0] for r in renglones)
        y0 = min(r.caja[1] for r in renglones)
        posicion = (f' HPOS="{x0}" VPOS="{y0}"'
                    f' WIDTH="{max(r.caja[2] for r in renglones) - x0}"'
                    f' HEIGHT="{max(r.caja[3] for r in renglones) - y0}"')
    else:
        filas = [_linea_xml(linea, pagina, n, contadores) for linea in lineas]
        posicion = ""
    cuerpo = "\n".join(filas)
    return (f'    <TextBlock ID="block_{n}_{b}"{posicion}>\n'
            f'{cuerpo}\n'
            '    </TextBlock>')


def _renglon_xml(renglon, n: int, contadores: dict) -> str:
    """TextLine con geometría: String por palabra, SP con su ancho real y HYP en el guion de fin de renglón."""
    contadores["linea"] += 1
    x0, y0, x1, y1 = renglon.caja
    elementos = []
    anterior = None
    ultimo = len(renglon.palabras) - 1
    for i, (palabra, caja) in enumerate(zip(renglon.palabras, renglon.cajas)):
        contadores["string"] += 1
        if anterior is not None and caja[0] > anterior[2]:
            elementos.append(f'      <SP HPOS="{anterior[2]}" VPOS="{y0}" WIDTH="{caja[0] - anterior[2]}"/>')
        contenido = palabra.texto
        subs = ""
        hyp = None
        if renglon.guion_final and i == ultimo:
            contenido = contenido[:-1]
            subs = f' SUBS_TYPE="HypPart1" SUBS_CONTENT="{_attr(renglon.entera)}"'
            hyp = renglon.caja_guion
        elif renglon.segunda_mitad and i == 0:
            subs = f' SUBS_TYPE="HypPart2" SUBS_CONTENT="{_attr(renglon.entera)}"'
        elementos.append(
            f'      <String ID="string_{n}_{contadores["string"]}"'
            f' CONTENT="{_attr(contenido)}" HPOS="{caja[0]}" VPOS="{caja[1]}"'
            f' WIDTH="{caja[2] - caja[0]}" HEIGHT="{caja[3] - caja[1]}"'
            f' WC="{confianza_unidad(palabra.confianza):.2f}"{subs}/>')
        if hyp is not None:
            elementos.append(f'      <HYP CONTENT="-" HPOS="{hyp[0]}" VPOS="{hyp[1]}"'
                             f' WIDTH="{hyp[2] - hyp[0]}" HEIGHT="{hyp[3] - hyp[1]}"/>')
        anterior = hyp if hyp is not None else caja
    cuerpo = "\n".join(elementos)
    return (f'     <TextLine ID="line_{n}_{contadores["linea"]}" HPOS="{x0}" VPOS="{y0}"'
            f' WIDTH="{x1 - x0}" HEIGHT="{y1 - y0}">\n'
            f'{cuerpo}\n'
            '     </TextLine>')


def _linea_xml(linea: Linea, pagina: Pagina, n: int, contadores: dict) -> str:
    """TextLine sin geometría (página nativa sin cajas): solo texto, sin atributos de posición."""
    contadores["linea"] += 1
    strings = []
    for palabra in palabras_emitibles(linea):
        contadores["string"] += 1
        strings.append(
            f'      <String ID="string_{n}_{contadores["string"]}"'
            f' CONTENT="{_attr(palabra.texto)}"'
            f' WC="{confianza_unidad(palabra.confianza):.2f}"/>')
    cuerpo = "\n".join(strings)
    return (f'     <TextLine ID="line_{n}_{contadores["linea"]}">\n'
            f'{cuerpo}\n'
            '     </TextLine>')
