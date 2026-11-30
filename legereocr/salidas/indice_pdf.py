"""Índice del PDF (marcadores jerárquicos) y metadatos básicos para el PDF buscable y el transcrito.

Los títulos salen de la capa relacional (bloques tipados ``titulo``) y su nivel 1-6 de
``legereocr.post.titulos`` (tamaño de tinta relativo a TODO el documento + numeración), la misma escala
que usa el Markdown. Se escribe ``/Outlines`` con pikepdf y, si faltan, ``Title``, ``Producer`` y ``Lang``
(Info y XMP). NO toca contenido de página: ni la capa de texto ni las imágenes.

Reglas:

- Entrada hostil: el texto del título viene del OCR de un documento ajeno. Se le quitan los controles y los
  separadores Unicode de línea, se normaliza el espacio y se corta a ``MAX_LARGO_TITULO``; pikepdf codifica
  la cadena como texto PDF (paréntesis y barras no pueden romper el literal) y escapa el XMP. El número de
  marcadores tiene tope (``MAX_MARCADORES``).
- Un PDF de origen con firma digital no recibe índice ni metadatos (``diagnostico["firmas"]``): la salida ya
  lo reescribe y avisa; no se le añade nada más.
- Lo que el PDF de origen ya traía (título, productor, idioma, marcadores propios) se respeta: solo se
  rellena lo que falta.
- Se apaga con ``LEGERE_PDF_INDICE=0`` o ``indice=False`` en la fachada.
"""
from __future__ import annotations
from .. import _entorno

import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from statistics import median

import pikepdf

from legereocr import relaciones
from legereocr.post.parrafos import es_margen
from legereocr.post.titulos import RATIO_CUERPO, SALTO_CLASE_ANCHO, Observacion, construir, ratio_medido
from legereocr.tipos import Pagina

__all__ = ["TituloIndice", "titulos_del_documento", "aplicar_indice", "indice_activo",
           "limpiar_titulo", "layout_indice_activo", "MAX_MARCADORES", "MAX_LARGO_TITULO"]

_log = logging.getLogger("legereocr.salidas.indice_pdf")

MAX_MARCADORES = 500
MAX_LARGO_TITULO = 160
_RE_IDIOMA = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8}){0,3}$")


@dataclass(frozen=True)
class TituloIndice:
    """Un marcador: ``pagina`` es la POSICIÓN (0-based) dentro de la lista de páginas entregada."""

    pagina: int
    nivel: int
    texto: str


def indice_activo(parametro: bool | None = None) -> bool:
    """Activo por defecto; ``LEGERE_PDF_INDICE=0`` (o ``indice=False``) lo apaga."""
    if parametro is not None:
        return bool(parametro)
    return _entorno.booleano("LEGERE_PDF_INDICE", True)


def layout_indice_activo(parametro: bool | None = None) -> bool:
    """Apagado por defecto (cuesta una pasada de la red de layout por página); ``LEGERE_PDF_INDICE_LAYOUT=1`` o
    ``indice_layout=True`` lo enciende."""
    if parametro is not None:
        return bool(parametro)
    return _entorno.booleano("LEGERE_PDF_INDICE_LAYOUT", False)


def limpiar_titulo(texto: str) -> str:
    """Texto seguro para un marcador o un campo de metadatos: sin controles, espacio normalizado, con tope."""
    sin_controles = "".join(
        " " if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") or c == "￾" or c == "￿" else c
        for c in str(texto))
    plano = " ".join(sin_controles.split())
    # los sustitutos sueltos no se pueden codificar a UTF-16 del texto PDF
    plano = plano.encode("utf-8", "ignore").decode("utf-8", "ignore")
    if len(plano) > MAX_LARGO_TITULO:
        plano = plano[:MAX_LARGO_TITULO - 1].rstrip() + "…"
    return plano


def _con_layout(paginas: list[Pagina]) -> bool:
    """¿Alguna página trae regiones de la red de layout (``Pagina.regiones``)? Entonces el índice usa los mismos
    bloques y la misma escala de títulos que el Markdown."""
    return any(getattr(p, "regiones", None) for p in paginas)


def _bloques_de(pagina: Pagina, layout: bool):
    if layout:
        from legereocr.salidas.markdown import OpcionesMd, _bloques_y_campos   # perezoso: solo con layout
        return _bloques_y_campos(pagina, OpcionesMd())[0]
    return relaciones.de_pagina(pagina)[0]


def _cuerpo_y_titulos(pagina: Pagina, layout: bool = False):
    """``(altura mediana del cuerpo, [(texto, altura, tamaño)])`` de los bloques título de la página (sin márgenes).

    ``tamaño`` es el relativo al cuerpo por ANCHO de letra (el del Markdown) cuando hay layout y el bloque es un título
    de la red; ``None`` si no (entonces manda la altura).
    """
    if not pagina.lineas:
        return 0.0, []
    bloques = _bloques_de(pagina, layout)
    bloques = [b for b in bloques if b.lineas]
    if not bloques:
        return 0.0, []
    cuerpo = median(ln.caja[3] - ln.caja[1] for b in bloques for ln in b.lineas)
    cuerpo_ancho = None
    if layout:
        from legereocr.salidas.markdown import _cuerpo_de, _ratio_titulo
        cuerpo_ancho = _cuerpo_de(bloques)
    titulos = []
    for b in bloques:
        candidato = _titulo_de_bloque(b, cuerpo)
        if candidato is None or all(es_margen(ln, pagina.alto) for ln in candidato[0]):
            continue                                     # cabecera o pie repetido, no un capítulo
        texto = limpiar_titulo(" ".join(ln.texto for ln in candidato[0]))
        if texto:
            tamano = _ratio_titulo(b, cuerpo_ancho) if cuerpo_ancho is not None and b.tipo == "titulo" else None
            titulos.append((texto, candidato[1], tamano))
    return cuerpo, titulos


# Un título apenas mayor que el cuerpo (estilos por defecto de un procesador de texto) queda pegado al párrafo
# siguiente y la capa relacional no lo separa: se recupera la PRIMERA línea del bloque si es corta, no cierra
# como una frase y es claramente más alta que el resto del bloque.
_RATIO_PRIMERA_LINEA = 1.15
_MAX_CHARS_PRIMERA_LINEA = 80


def _titulo_de_bloque(bloque, cuerpo: float):
    """``(líneas del título, altura)`` si el bloque es un título o arranca con uno; si no, ``None``."""
    if bloque.tipo == "titulo":
        return bloque.lineas, median(ln.caja[3] - ln.caja[1] for ln in bloque.lineas)
    if bloque.tipo != "parrafo" or len(bloque.lineas) < 2:
        return None
    primera, resto = bloque.lineas[0], bloque.lineas[1:]
    texto = primera.texto.strip()
    if not texto or len(texto) > _MAX_CHARS_PRIMERA_LINEA or texto[-1] in ".,;:":
        return None
    alto = primera.caja[3] - primera.caja[1]
    alto_resto = median(ln.caja[3] - ln.caja[1] for ln in resto)
    if alto_resto <= 0 or alto / alto_resto < _RATIO_PRIMERA_LINEA:
        return None
    return [primera], alto


def titulos_del_documento(paginas: list[Pagina], dominio: str | None = None) -> list[TituloIndice]:
    """Marcadores del documento en orden de lectura, con su nivel (1-6) y la posición de su página."""
    por_pagina = []
    layout = _con_layout(paginas)
    for posicion, pagina in enumerate(paginas):
        try:
            cuerpo, titulos = _cuerpo_y_titulos(pagina, layout)
        except Exception as exc:                           # noqa: BLE001  una página rara no tumba el índice
            _log.debug("página %s: sin títulos para el índice: %s", getattr(pagina, "indice", "?"), exc)
            continue
        if cuerpo <= 0:
            continue
        for texto, alto, tamano in titulos:
            ratio = tamano if tamano is not None else (ratio_medido(alto, cuerpo) if layout else alto / cuerpo)
            por_pagina.append((posicion, texto, ratio))
    if not por_pagina:
        return []
    if not layout:
        por_pagina = _alisar_alturas(por_pagina)
    observaciones = [Observacion(texto, ratio) for _, texto, ratio in por_pagina]
    profundidad = None
    if dominio:
        from legereocr import dominios                      # perezoso: sin dominio el núcleo no lo carga
        profundidad = getattr(dominios.obtener(dominio), "profundidad_titulo", None)
    escala = construir(observaciones, profundidad, SALTO_CLASE_ANCHO) if layout else construir(observaciones, profundidad)
    return [TituloIndice(pos, escala.nivel(texto, ratio), texto) for pos, texto, ratio in por_pagina]


# La caja del OCR depende de las letras (ascendentes y descendentes): dos títulos del mismo cuerpo de letra
# miden hasta ~20 % distinto. Se fusionan las alturas encadenadas más cerca que este salto en una sola clase
# (``post.titulos`` usa 1.10, pensado para cajas sin ese ruido).
_SALTO_ALISADO = 1.22


def _alisar_alturas(por_pagina: list[tuple[int, str, float]]) -> list[tuple[int, str, float]]:
    """Sustituye cada altura relativa por la media de su grupo (alturas encadenadas con salto < 1.22)."""
    orden = sorted(range(len(por_pagina)), key=lambda i: -por_pagina[i][2])
    grupos: list[list[int]] = []
    for i in orden:
        if grupos and por_pagina[grupos[-1][-1]][2] / max(por_pagina[i][2], 1e-6) < _SALTO_ALISADO:
            grupos[-1].append(i)
        else:
            grupos.append([i])
    salida = list(por_pagina)
    for g in grupos:
        media = sum(por_pagina[i][2] for i in g) / len(g)
        for i in g:
            salida[i] = (por_pagina[i][0], por_pagina[i][1], media)
    return salida


def _firmado(diagnostico: dict | None) -> bool:
    return bool(((diagnostico or {}).get("firmas") or {}).get("firmado"))


def _marcadores(pdf: pikepdf.Pdf, titulos: list[TituloIndice]) -> int:
    """Escribe ``/Outlines``; los saltos de nivel se aplanan (un hijo nunca cuelga 2 niveles bajo su padre)."""
    n_paginas = len(pdf.pages)
    validos = [t for t in titulos if 0 <= t.pagina < n_paginas][:MAX_MARCADORES]
    if not validos:
        return 0
    with pdf.open_outline() as esquema:
        esquema.root.clear()
        pila: list[tuple[int, list]] = [(0, esquema.root)]   # (nivel efectivo, lista de hijos)
        for t in validos:
            nivel = max(1, t.nivel)
            while len(pila) > 1 and pila[-1][0] >= nivel:
                pila.pop()
            efectivo = pila[-1][0] + 1                        # sin saltos de nivel
            item = pikepdf.OutlineItem(t.texto, t.pagina, "Fit")
            pila[-1][1].append(item)
            pila.append((efectivo, item.children))
    return len(validos)


def _tiene_marcadores(pdf: pikepdf.Pdf) -> bool:
    try:
        return "/Outlines" in pdf.Root and "/First" in pdf.Root.Outlines
    except Exception:                                          # noqa: BLE001
        return False


def _metadatos(pdf: pikepdf.Pdf, titulo: str | None, idioma: str | None, productor: str | None) -> dict:
    """Rellena SOLO lo que falta (Info y XMP). Devuelve qué escribió."""
    hecho: dict = {}
    info = pdf.docinfo
    poner_titulo = bool(titulo) and "/Title" not in info
    poner_prod = bool(productor) and "/Producer" not in info
    poner_lang = bool(idioma) and _RE_IDIOMA.match(idioma or "") and "/Lang" not in pdf.Root
    if poner_lang:
        pdf.Root.Lang = pikepdf.String(idioma)
        hecho["idioma"] = idioma
    if not (poner_titulo or poner_prod):
        return hecho
    try:
        with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
            if poner_titulo and "dc:title" not in meta:
                meta["dc:title"] = titulo
                hecho["titulo"] = titulo
            if poner_prod and "pdf:Producer" not in meta:
                meta["pdf:Producer"] = productor
                hecho["productor"] = productor
            if poner_lang and "dc:language" not in meta:
                meta["dc:language"] = [idioma]
    except Exception as exc:                                   # noqa: BLE001  XMP ajeno roto: solo Info
        _log.debug("XMP no escribible (%s): solo Info", type(exc).__name__)
        if poner_titulo:
            info.Title = pikepdf.String(titulo)
            hecho["titulo"] = titulo
        if poner_prod:
            info.Producer = pikepdf.String(productor)
            hecho["productor"] = productor
    return hecho


def aplicar_indice(pdf: pikepdf.Pdf, paginas: list[Pagina], posiciones: list[int] | None = None, *,
                   dominio: str | None = None, idioma: str | None = None, productor: str | None = None,
                   diagnostico: dict | None = None) -> dict:
    """Añade marcadores y metadatos al ``pdf`` abierto (en sitio). Nunca lanza; devuelve un resumen.

    ``paginas``: las páginas analizadas. ``posiciones``: posición de cada una en el PDF de salida (por omisión,
    su orden). ``diagnostico``: el del documento; con firma digital de origen no se toca nada.
    """
    resumen = {"marcadores": 0, "titulo": None, "omitido": None}
    if _firmado(diagnostico):
        resumen["omitido"] = "pdf_firmado"
        return resumen
    try:
        if idioma is None and dominio:
            from legereocr import dominios
            idioma = getattr(dominios.obtener(dominio), "IDIOMA", None)
        titulos = titulos_del_documento(paginas, dominio)
        if posiciones is not None:
            titulos = [TituloIndice(posiciones[t.pagina], t.nivel, t.texto)
                       for t in titulos if t.pagina < len(posiciones)]
        if titulos and not _tiene_marcadores(pdf):
            resumen["marcadores"] = _marcadores(pdf, titulos)
        principal = next((t.texto for t in titulos if t.nivel == 1), None)
        hecho = _metadatos(pdf, principal, idioma, productor)
        resumen["titulo"] = hecho.get("titulo")
    except Exception as exc:                                   # noqa: BLE001  el índice es accesorio
        _log.warning("índice del PDF omitido (%s: %s)", type(exc).__name__, str(exc)[:100])
        resumen["omitido"] = "error"
    return resumen
