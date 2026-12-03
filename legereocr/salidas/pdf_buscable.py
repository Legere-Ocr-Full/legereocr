"""PDF buscable: capa de texto invisible con pikepdf — modos «fiel» y «presentable».

Modos:

- ``modo="fiel"`` (default): los píxeles originales NO se tocan; solo se añade
  la capa de texto invisible. Obligatorio con valor probatorio.
- ``modo="presentable"``: cada página OCR se RECONSTRUYE desde la imagen
  CORREGIDA del pipeline (orientada, enderezada, limpia) — JPEG calidad 85
  (gris si la imagen no tiene color) — y el texto invisible se emite en el
  espacio corregido (sin mapeo inverso: la página ES la imagen corregida).
  La página conserva el tamaño físico original en pt (px·72/dpi_de_trabajo;
  el ``dpi_efectivo`` ya incorpora ``escala_carga``); el lienzo expandido del
  deskew añade el margen propio de enderezar. Las páginas sin imagen corregida
  (nativas, con error) se COPIAN tal cual del origen.
- ``mrc_lite=True`` (solo presentable): MRC de dos capas — máscara de tinta
  por umbral adaptativo como ImageMask 1-bit CCITT G4 NEGRA encima, y debajo
  el fondo con la tinta rellenada (mediana local) submuestreado 2x a JPEG
  calidad 50. El texto queda nítido (bordes 1-bit) y el peso cae (medido en
  tests con escaneos sintéticos b/n-ish: ~25-35 % del presentable normal).
- ``pdfa=True``: marca PDF/A-2B — OutputIntent ``GTS_PDFA1`` con el perfil
  sRGB redistribuible de ``legereocr/recursos/sRGB.icc`` (sRGB2014 de
  color.org, clase mntr — ver ``LEEME-sRGB.txt``) + XMP ``pdfaid:part=2`` /
  ``conformance=B``. Es un marcado ESTRUCTURAL verificado por la suite
  (OutputIntent, XMP, fuentes embebidas); la conformidad PLENA se midió con
  veraPDF 1.30.3 (98/98, ``benchmark/banco_salidas/RESULTADOS-estandares-oct26.md``). Sobre un PDF ajeno
  en modo fiel la conformidad depende del original (fuentes sin embeber,
  transparencias...): el marcado no la garantiza.

Plano del modo fiel (ley):

- Fuente «glyphless» ``pdf.ttf`` de Tesseract (Apache-2.0, empaquetada en
  ``legereocr/recursos/``): Type0 + CIDFontType2 con ``/Encoding /Identity-H``,
  ``CIDToGIDMap`` embebido que manda todos los CID al glifo 1 (vacío),
  ``ToUnicode`` identidad (CID de 2 bytes = unidad de código UTF-16BE) y
  ``DW 500`` (aspecto 2:1: el ancho natural de un carácter es tamaño/2).
  Codepoints fuera del BMP necesitarían pares sustitutos que el ToUnicode
  identidad no representa: la palabra se omite con warning.
- Por página OCR se AÑADE un content stream al array ``/Contents`` de la
  página original (``page.contents_add``), envuelto en ``q .. Q``; además se
  antepone un stream ``q`` y el añadido abre con tantos ``Q`` como niveles de
  ``q`` dejara sin cerrar el contenido original (más el antepuesto), para
  dibujar siempre desde el estado gráfico base de la página aunque el
  original venga con ``q``/``Q`` desbalanceados.
- Texto con ``3 Tr`` (render invisible), UNA sección ``BT..ET`` por línea
  (regla anti-poppler: Evince/pdftotext no conservan ``Tz`` entre
  bloques) y por palabra: ``Tz = 100·ancho_caja_pt/(n·tamaño/2)`` para que la
  palabra mida exactamente su caja, ``Td`` relativo al arranque de la palabra
  anterior y la palabra como hex string UTF-16BE. Tras cada palabra no final
  se emite un espacio explícito con su propio ``Tz`` que cubre el hueco hasta
  la siguiente (selección continua).
- Páginas ``origen_texto == "nativo"`` (ya tienen texto) y páginas con
  ``error`` en su diagnóstico quedan tal cual. Si el origen es una imagen
  (JPG/PNG/TIF/BMP) se construye primero el PDF base (una página por frame)
  y se superpone igual: un JPEG sin rotación EXIF se embebe byte a byte con
  pikepdf (passthrough real, sin recomprimir); el resto de frames pasa por
  el escritor PDF de Pillow (re-encode JPEG con las qtables originales
  cuando se puede, o calidad 95).

El mapeo de coordenadas (px de la imagen corregida → pt de la página) vive en
``mapear_caja``: función pura que deshace, en orden inverso al pipeline, el
deskew fino, la rotación 0/90/180/270, la escala px→pt y el volteo del eje Y.
Si la página del PDF original trae ``/Rotate`` o una caja con origen distinto
de (0,0), el content stream antepone una matriz ``cm`` que pasa de ese espacio
visual al espacio de usuario real de la página.

Imagen reducida al cargar (tope de MPx de la ingesta, ``escala_carga`` < 1 en
el diagnóstico): las cajas viven en los px REDUCIDOS pero el ``dpi_efectivo``
del diagnóstico ya incorpora esa escala (DPI de trabajo = DPI original ·
escala_carga), así que el factor px→pt de ``mapear_caja`` la deshace junto con
el DPI. Lo que sí debe deshacerla explícitamente es el tamaño de página del
PDF base construido desde la imagen ORIGINAL (``_dpi_pagina_original``): la
página mantiene el tamaño físico original, jamás el de la imagen de trabajo.

A diferencia de las salidas de texto plano (``Legere.texto`` y
``layout_texto``, que excluyen las líneas dudosas), aquí se superponen TODAS
las líneas con caja real: es el modo «fiel» — cada texto invisible queda
exactamente sobre los píxeles que lo produjeron, y omitirlo solo haría
in-seleccionable esa zona del escaneo.
"""

from __future__ import annotations

import contextlib
import functools
import io
import logging
import math
import os
import secrets
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ._destino import verificar_destino

import numpy as np
import pikepdf
from legereocr._bidi import quitar_bidi
from legereocr.ingesta.estructura import verificar as verificar_estructura
from legereocr.ingesta.pdf import abrir_pikepdf
from pikepdf import Dictionary, Name, Pdf, Stream

from legereocr.ingesta import DPI_IMAGEN_DEFECTO, EXTENSIONES_IMAGEN
from legereocr.salidas._comun import pagina_en_blanco
from legereocr.salidas.capa_vieja import capa_vieja_conservada, quitar_capa_vieja
from legereocr.salidas.indice_pdf import aplicar_indice, indice_activo
from legereocr.salidas.pdfa_fuentes import preparar_pdfa
from legereocr.tipos import Documento, Linea, Pagina, Palabra

__all__ = ["pdf_buscable", "pdf_buscable_presentable", "mapear_caja", "MODOS_PDF",
           "cifrado_del_origen"]

_log = logging.getLogger("legereocr.salidas.pdf_buscable")

# Modos de fidelidad del PDF buscable.
MODOS_PDF = ("fiel", "presentable")
# Calidad JPEG de la página reconstruida en modo presentable (color o gris).
_JPEG_CALIDAD_PRESENTABLE = 85
# MRC-lite: el fondo (tinta rellenada) va submuestreado y a calidad agresiva —
# debajo de la máscara 1-bit casi todo es papel, el detalle fino no se ve.
_MRC_JPEG_CALIDAD_FONDO = 50
_MRC_SUBMUESTREO = 2
# Umbral adaptativo de la máscara de tinta (ventana impar en px de trabajo y
# resta C): ventana ~31 px cubre el cuerpo de texto de 150-300 dpi sin que el
# fondo desigual (sombra de escáner) contamine; C alta = solo trazos claros.
_MRC_UMBRAL_VENTANA = 31
_MRC_UMBRAL_C = 15
# Mediana local del relleno de tinta del fondo (en px YA submuestreados: la
# ventana efectiva es el doble en px de trabajo, los trazos son minoría en ella).
_MRC_MEDIANA = 11
_MRC_CROMA = 50              # max-min de canales BGR desde el que la tinta es de color
_MRC_COLOR_MIN_PX = 12       # píxeles mínimos para dedicar una máscara a un tono
_MRC_COLOR_TONOS = 6         # cubos de tono (rojo, amarillo, verde, cian, azul, magenta)
_MRC_GRANO_MIN = 0.8           # grano (desviación, niveles) bajo el cual el fondo no se toca
_MRC_ALISADO_COLOR_K = 8.0     # umbral de color del bilateral = K · grano
_MRC_ALISADO_COLOR_MIN = 12.0
_MRC_ALISADO_D = 7
_MRC_ALISADO_ESPACIO = 3.0
_MRC_ALISADO_PASADAS = 3
# Limpieza de motas de la máscara (grano del papel binarizado). Todo relativo a
# la altura de letra ``h`` medida en la propia máscara: por debajo de
# (_MOTA_MIN·h)² px un componente es grano (un punto de «i» o un punto final
# mide ~(0.17h)²); entre ese mínimo y (_MOTA_AISLADA·h)² solo sobrevive junto a
# un trazo de tamaño de letra (radio _MOTA_RADIO·h) o dentro de una caja de
# texto del OCR.
_MOTA_MIN = 0.11
_MOTA_AISLADA = 0.25
_MOTA_RADIO = 1.5
# Página ruidosa: si el umbral deja más de _RUIDO_DENSIDAD componentes de ≤ 3 px
# por megapíxel, se suaviza el gris (mediana 3x3) ANTES de umbralizar para que el
# grano no forme manchas de tamaño de signo de puntuación.
_RUIDO_DENSIDAD = 400
_ICC_SRGB = "sRGB.icc"

# Ancho por defecto de cada CID en milésimas de em (aspecto 2:1 de pdf.ttf):
# un carácter a tamaño t mide t/2 de ancho con Tz = 100.
_DW = 500
# Tz mínimo emitido: cajas degeneradas (ancho <= 0) colapsan a casi-cero en vez
# de invertir o anular el escalado horizontal.
_TZ_MINIMO = 0.01
# Tz mínimo del ESPACIO explícito entre palabras: con palabras contiguas o solapadas
# (hueco <= 0) un Tz casi nulo hace que pdfium descarte el espacio al extraer y
# «No. 2026» se copie «No.2026». El espacio es invisible, así que ensancharlo no se ve.
_TZ_ESPACIO_MIN = 25.0
_NOMBRE_FUENTE = "GlyphLessFont"

# CMap identidad: cada CID de 2 bytes ES su codepoint UTF-16BE (solo BMP).
_TO_UNICODE = b"""/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo <</Registry (Adobe) /Ordering (UCS) /Supplement 0>> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<0000> <ffff>
endcodespacerange
1 beginbfrange
<0000> <ffff> <0000>
endbfrange
endcmap
CMapName currentdict /CMap defineresource pop
end
end
"""


# ------------------------------- API pública --------------------------------


def pdf_buscable(doc: Documento, pdf_origen: str | Path, salida: str | Path,
                 modo: str = "fiel", imagenes: dict[int, np.ndarray] | None = None,
                 mrc_lite: bool = False, pdfa: bool = False, *,
                 indice: bool | None = None, idioma: str | None = None,
                 dominio: str | None = None, password: str | None = None,
                 conservar_cifrado: bool = True) -> None:
    """Escribe en ``salida`` el PDF buscable del documento.

    ``password`` abre un origen cifrado. Con ``conservar_cifrado`` (por defecto) la salida de un origen
    cifrado sale cifrada: en fiel, con el mismo cifrado, contraseñas y permisos del origen; en
    presentable, con AES-256 y los permisos del origen (``cifrado_del_origen``). Pedir PDF/A de un
    origen cifrado sin ``conservar_cifrado=False`` es un ``ValueError`` (PDF/A no admite cifrado).

    ``indice`` (activo por defecto; ``LEGERE_PDF_INDICE=0`` lo apaga): marcadores jerárquicos con los títulos
    y metadatos básicos que falten (título, productor, idioma); ver ``salidas.indice_pdf``. Un origen con
    firma digital no recibe nada.

    ``modo="fiel"`` (default): el PDF original con la capa de texto OCR
    invisible superpuesta, píxeles intactos. ``pdf_origen`` puede ser el PDF
    del que salió ``doc`` o, si la entrada era una imagen (JPG/PNG/TIF/BMP),
    esa imagen: en tal caso el PDF base se construye desde sus frames. Las
    páginas nativas o con error no se tocan; una página del ``doc`` sin
    correspondencia en el PDF se omite con warning. ``salida`` puede coincidir
    con ``pdf_origen`` SOLO si este es un .pdf (pikepdf reescribe sobre sí
    mismo); con un origen imagen esa llamada destruiría la imagen fuente y se
    rechaza con ``ValueError``.

    ``modo="presentable"``: cada página OCR se reconstruye desde su imagen
    CORREGIDA. En modo fiel, las páginas de FOTO aplanada (``Transformacion.invertible``
    falso) se sustituyen por su imagen aplanada si ``imagenes`` la trae (el texto no
    puede mapearse al original); sin ella no reciben capa de texto. ``imagenes`` es ``{indice_de_pagina: array BGR o gris}``, la
    imagen exacta sobre la que viven las cajas (la que devuelve
    ``Legere._procesar_pagina(devolver_imagen=True)``; la orquestación de un
    solo pase vive en ``Legere.pdf_buscable``). Ver el docstring del módulo
    para ``mrc_lite`` (solo presentable) y ``pdfa``.
    """
    _comprobar_opciones(modo, mrc_lite)
    if modo == "presentable":
        por_indice = imagenes or {}
        pares = ((pagina, por_indice.get(pagina.indice)) for pagina in doc.paginas)
        pdf_buscable_presentable(pares, pdf_origen, salida,
                                 mrc_lite=mrc_lite, pdfa=pdfa, indice=indice,
                                 idioma=idioma, dominio=dominio,
                                 diagnostico=doc.diagnostico, password=password,
                                 conservar_cifrado=conservar_cifrado)
        return
    origen, destino = Path(pdf_origen), Path(salida)
    extension = origen.suffix.lower()
    with contextlib.ExitStack() as pila:
        if extension == ".pdf":
            misma = _es_misma_ruta(origen, destino)
            verificar_estructura(origen)
            pdf = pila.enter_context(abrir_pikepdf(origen, password,
                                                  allow_overwriting_input=misma))
            _rechazar_pdfa_cifrado(pdfa and conservar_cifrado and pdf.is_encrypted)
        elif extension in EXTENSIONES_IMAGEN:
            if _es_misma_ruta(origen, destino):
                raise ValueError(
                    f"la salida '{destino}' es la imagen de origen y jamás se "
                    "sobrescribe (salida == origen solo se admite con un .pdf)")
            diags = {p.indice: p.diagnostico or {} for p in doc.paginas}
            pdf = _pdf_desde_imagen(origen, diags, pila)
        else:
            soportadas = ", ".join(sorted(EXTENSIONES_IMAGEN))
            raise ValueError(f"origen no soportado: '{origen}' "
                             f"(se aceptan .pdf, {soportadas})")
        aplanadas = _reemplazar_no_invertibles(pdf, doc, imagenes or {})
        _superponer_texto(pdf, doc, aplanadas)
        if pdfa:
            _aplicar_pdfa(pdf)
        if indice_activo(indice):
            # fiel: la página i del documento es la página ``indice`` del PDF de origen
            posiciones = [p.indice for p in doc.paginas]
            aplicar_indice(pdf, doc.paginas, posiciones, dominio=dominio, idioma=idioma,
                           productor=_productor(), diagnostico=doc.diagnostico)
        verificar_destino(destino)
        destino.parent.mkdir(parents=True, exist_ok=True)
        # pikepdf quita el cifrado al guardar salvo que se pida: True copia el del origen
        pdf.save(destino, encryption=bool(conservar_cifrado and pdf.is_encrypted))


def _rechazar_pdfa_cifrado(conflicto: bool) -> None:
    if conflicto:
        raise ValueError("el origen está cifrado y PDF/A no admite cifrado: quite pdfa o pida la salida "
                         "sin cifrar de forma explícita (conservar_cifrado=False, CLI --descifrar)")


def cifrado_del_origen(origen: str | Path, password: str | None) -> "pikepdf.Encryption | None":
    """Cifrado para una salida NUEVA equivalente al del PDF de origen; None si no está cifrado.

    Lo que sale de un PDF protegido no se escribe en claro sin que se pida. AES-256 con los permisos
    del origen; contraseña de usuario: la que abrió el origen, o la vacía si el origen abría sin ella;
    de propietario: la dada si era la del propietario o, si no, una aleatoria que nadie conoce (los
    permisos del origen no se pueden levantar en la salida).
    """
    if Path(origen).suffix.lower() != ".pdf":
        return None
    clave = password or ""
    verificar_estructura(origen)
    with abrir_pikepdf(origen, clave) as pdf:
        if not pdf.is_encrypted:
            return None
        permisos = pdf.allow
        usuario_ok, dueno_ok = pdf.user_password_matched, pdf.owner_password_matched
    if usuario_ok or not _abre_sin_clave(origen):
        usuario = clave
    else:
        usuario = ""
    dueno = clave if (dueno_ok and clave) else secrets.token_urlsafe(32)
    return pikepdf.Encryption(owner=dueno, user=usuario, R=6, allow=permisos)


def _abre_sin_clave(origen: str | Path) -> bool:
    try:
        with pikepdf.open(origen):
            return True
    except pikepdf.PasswordError:
        return False


def _productor() -> str:
    from legereocr import __version__
    return f"LegereOCR {__version__}"


def pdf_buscable_presentable(pares, pdf_origen: str | Path, salida: str | Path,
                             mrc_lite: bool = False, pdfa: bool = False, *,
                             indice: bool | None = None, idioma: str | None = None,
                             dominio: str | None = None,
                             diagnostico: dict | None = None, password: str | None = None,
                             conservar_cifrado: bool = True) -> None:
    """PDF presentable en streaming: consume ``(Pagina, imagen | None)`` en orden.

    Cada página OCR con imagen corregida se reconstruye (JPEG q85 o capas
    MRC-lite) con su capa de texto invisible en el espacio corregido; las
    páginas sin imagen (nativas, con error, o un ``None`` explícito) se copian
    tal cual del origen — si el origen es una imagen, de su PDF base (construido
    perezosamente solo si hace falta). Las imágenes se consumen y compactan una
    a una: la RAM no acumula bitmaps aunque el documento tenga cientos de
    páginas (el consumidor natural es el ``iterar`` de la fachada).

    ``salida`` jamás puede ser ``pdf_origen``: el modo presentable REEMPLAZA
    los píxeles y pisar el origen destruiría el original sin vuelta atrás.
    """
    origen, destino = Path(pdf_origen), Path(salida)
    extension = origen.suffix.lower()
    if extension != ".pdf" and extension not in EXTENSIONES_IMAGEN:
        soportadas = ", ".join(sorted(EXTENSIONES_IMAGEN))
        raise ValueError(f"origen no soportado: '{origen}' "
                         f"(se aceptan .pdf, {soportadas})")
    if _es_misma_ruta(origen, destino):
        raise ValueError(
            f"la salida '{destino}' es el origen y en modo presentable jamás "
            "se sobrescribe (los píxeles reconstruidos REEMPLAZAN al original)")
    cifrado = cifrado_del_origen(origen, password) if conservar_cifrado else None
    _rechazar_pdfa_cifrado(pdfa and cifrado is not None)
    with contextlib.ExitStack() as pila:
        pdf = pila.enter_context(Pdf.new())
        respaldo = _RespaldoOrigen(origen, extension, pila, password)
        fuente = None
        vistas: list[Pagina] = []
        for pagina, imagen in pares:
            vistas.append(pagina)
            respaldo.registrar(pagina)
            reconstruible = (pagina.origen_texto == "ocr"
                             and "error" not in (pagina.diagnostico or {})
                             and imagen is not None and getattr(imagen, "size", 0) > 0)
            if reconstruible:
                fuente = _agregar_pagina_presentable(pdf, pagina, imagen,
                                                     mrc_lite, fuente)
            else:
                if pagina.origen_texto == "ocr" and pagina.lineas:
                    _log.warning("página %d OCR sin imagen corregida: se copia "
                                 "del origen SIN capa de texto (modo "
                                 "presentable)", pagina.indice)
                respaldo.copiar_pagina(pdf, pagina)
        if pdfa:
            _aplicar_pdfa(pdf)
        if indice_activo(indice):
            # presentable: una página de salida por cada par, en orden
            aplicar_indice(pdf, vistas, dominio=dominio, idioma=idioma,
                           productor=_productor(), diagnostico=diagnostico)
        verificar_destino(destino)
        destino.parent.mkdir(parents=True, exist_ok=True)
        pdf.save(destino, encryption=cifrado or False)


def _comprobar_opciones(modo: str, mrc_lite: bool) -> None:
    """Valida modo/mrc_lite ANTES de pagar nada (la usa también la fachada)."""
    if modo not in MODOS_PDF:
        raise ValueError(f"modo debe ser uno de {MODOS_PDF}, no {modo!r}")
    if mrc_lite and modo != "presentable":
        raise ValueError("mrc_lite solo aplica al modo presentable: la máscara "
                         "MRC se construye sobre la página reconstruida "
                         "(usa modo=\"presentable\")")


def mapear_caja(caja: tuple[float, float, float, float],
                pagina: Pagina) -> tuple[float, float, float, float]:
    """Caja ``(x0,y0,x1,y1)`` en px de la imagen corregida → pt de la página PDF.

    Devuelve la envolvente ``(x0, y0, x1, y1)`` de las cuatro esquinas mapeadas,
    en puntos del espacio VISUAL de la página (origen abajo-izquierda, Y hacia
    arriba, ``y0`` = borde inferior). Función pura: solo usa ``pagina``
    (transformación, dimensiones y ``diagnostico``).

    Deshace el pipeline en orden inverso, punto a punto:

    1. **Deskew**: rota ``-deskew_grados`` alrededor del centro de la imagen
       corregida y traslada al centro del lienzo pre-deskew (inverso exacto de
       ``pre.geometria.rotar_sin_recorte``, cuya expansión de lienzo se
       invierte analíticamente).
    2. **Rotación de página**: si ``transformacion.rotacion`` es 90/180/270
       (horaria aplicada), vuelve al sistema previo (en 90/270 ancho y alto
       están intercambiados).
    3. **px → pt**: factor ``72 / (dpi_efectivo · escala)``; el DPI sale de
       ``pagina.diagnostico`` o, si falta, se deriva de ``ancho_px/ancho_pt``.
       Si la ingesta redujo la imagen de trabajo (``escala_carga`` < 1 en el
       diagnóstico), ese ``dpi_efectivo`` ya la incorpora (DPI de trabajo =
       DPI original · escala_carga): deshacer el DPI deshace por tanto también
       la escala de carga — un factor más de la cadena, sin término aparte.
    4. **Volteo Y del PDF**: ``y_pdf = alto_pt - y_pt``.
    """
    geo = _geometria(pagina)
    return _mapear_caja_geo(caja, geo)


# --------------------------- geometría / mapeo -------------------------------


@dataclass(frozen=True)
class _GeoPagina:
    """Parámetros precomputados del mapeo px corregidos → pt visuales."""

    cos: float          # cos/sin de deskew_grados
    sin: float
    w1: float           # px de la imagen corregida
    h1: float
    w0: float           # px del lienzo pre-deskew (aún rotado y escalado)
    h0: float
    rotacion: int       # 0/90/180/270 horario aplicado
    factor: float       # px → pt: 72 / (dpi · escala)
    ancho_pt: float     # tamaño visual de la página
    alto_pt: float


def _geometria(pagina: Pagina, vis_ancho_pt: float = 0.0,
               vis_alto_pt: float = 0.0) -> _GeoPagina:
    """Resuelve la geometría inversa de la página.

    ``vis_ancho_pt``/``vis_alto_pt``: tamaño visual real de la página del PDF,
    usado solo como respaldo si ``pagina.diagnostico`` no trae ``ancho_pt``/
    ``alto_pt``. Asume el orden del pipeline: rotación 90/180/270 → escala →
    deskew (hoy ``escala`` es siempre 1.0).
    """
    t = pagina.transformacion
    rot = t.rotacion % 360
    if rot not in (0, 90, 180, 270):
        raise ValueError(f"rotación inválida en la transformación: {t.rotacion}")
    escala = t.escala if t.escala > 0 else 1.0
    rad = math.radians(t.deskew_grados)
    coseno, seno = math.cos(rad), math.sin(rad)
    w1, h1 = float(pagina.ancho), float(pagina.alto)

    if abs(t.deskew_grados) < 1e-9:
        w0, h0 = w1, h1
    else:
        # inverso analítico de la expansión de lienzo de rotar_sin_recorte:
        # w1 = h0·|sin| + w0·|cos|, h1 = h0·|cos| + w0·|sin|
        c, s = abs(coseno), abs(seno)
        det = c * c - s * s        # cos(2·deskew); positivo hasta ±45°
        if det < 0.1:
            raise ValueError(
                f"deskew fuera de rango para invertir: {t.deskew_grados}°")
        w0 = max((c * w1 - s * h1) / det, 1e-6)
        h0 = max((c * h1 - s * w1) / det, 1e-6)

    # dimensiones del render original (pre-rotación) en px corregidos por escala
    if rot in (90, 270):
        wr, hr = h0 / escala, w0 / escala
    else:
        wr, hr = w0 / escala, h0 / escala

    diag = pagina.diagnostico or {}
    ancho_pt = float(diag.get("ancho_pt") or 0.0) or float(vis_ancho_pt or 0.0)
    alto_pt = float(diag.get("alto_pt") or 0.0) or float(vis_alto_pt or 0.0)
    dpi = float(diag.get("dpi_efectivo") or 0.0)
    if not (dpi > 0 and math.isfinite(dpi)):     # 0, negativo, NaN o inf: se deduce, no un factor NaN
        if ancho_pt > 0:
            dpi = wr * 72.0 / ancho_pt
        elif alto_pt > 0:
            dpi = hr * 72.0 / alto_pt
        else:
            dpi = 72.0
            _log.warning("página %d sin dpi_efectivo ni tamaño en pt: se asume "
                         "72 dpi (1 px = 1 pt)", pagina.indice)
    if ancho_pt <= 0:
        ancho_pt = wr * 72.0 / dpi
    if alto_pt <= 0:
        alto_pt = hr * 72.0 / dpi

    return _GeoPagina(cos=coseno, sin=seno, w1=w1, h1=h1, w0=w0, h0=h0,
                      rotacion=rot, factor=72.0 / (dpi * escala),
                      ancho_pt=ancho_pt, alto_pt=alto_pt)


def _mapear_punto(x: float, y: float, g: _GeoPagina) -> tuple[float, float]:
    """Un punto px de la imagen corregida → pt visuales del PDF (Y hacia arriba)."""
    # 1. deshacer deskew (rotación -deskew alrededor del centro, centros trasladados)
    dx, dy = x - g.w1 / 2.0, y - g.h1 / 2.0
    xp = g.cos * dx - g.sin * dy + g.w0 / 2.0
    yp = g.sin * dx + g.cos * dy + g.h0 / 2.0
    # 2. deshacer la rotación horaria 90/180/270 (90/270 intercambian ancho/alto)
    if g.rotacion == 90:
        xr, yr = yp, g.w0 - xp
    elif g.rotacion == 180:
        xr, yr = g.w0 - xp, g.h0 - yp
    elif g.rotacion == 270:
        xr, yr = g.h0 - yp, xp
    else:
        xr, yr = xp, yp
    # 3. px → pt (deshace también la escala)  y  4. volteo del eje Y del PDF
    return xr * g.factor, g.alto_pt - yr * g.factor


def _mapear_caja_geo(caja: tuple[float, float, float, float],
                     g: _GeoPagina) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = caja
    puntos = [_mapear_punto(px, py, g)
              for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    xs = [p[0] for p in puntos]
    ys = [p[1] for p in puntos]
    return min(xs), min(ys), max(xs), max(ys)


# ------------------------- fuente glyphless ----------------------------------


@functools.lru_cache(maxsize=1)
def _bytes_fuente() -> bytes:
    """Bytes de pdf.ttf empaquetada (importlib.resources, con respaldo por ruta)."""
    try:
        recurso = resources.files("legereocr") / "recursos" / "pdf.ttf"
        return recurso.read_bytes()
    except (OSError, ModuleNotFoundError, TypeError):
        ruta = Path(__file__).resolve().parent.parent / "recursos" / "pdf.ttf"
        if ruta.is_file():
            return ruta.read_bytes()
        raise FileNotFoundError(
            "falta legereocr/recursos/pdf.ttf (fuente glyphless de Tesseract; "
            "ver legereocr/recursos/LEEME.txt)") from None


def _crear_fuente(pdf: Pdf) -> pikepdf.Object:
    """Diccionario de fuente Type0 glyphless (uno por documento), indirecto.

    Identity-H + CIDToGIDMap (todo CID → glifo 1, vacío) + ToUnicode identidad
    + FontFile2 = pdf.ttf + DW = 500 (aspecto 2:1).
    """
    datos = _bytes_fuente()
    archivo = Stream(pdf, datos)
    archivo.Length1 = len(datos)
    descriptor = pdf.make_indirect(Dictionary(
        Type=Name.FontDescriptor,
        FontName=Name("/" + _NOMBRE_FUENTE),
        Flags=5,                          # FixedPitch + Symbolic
        FontBBox=[0, 0, _DW, 1000],
        ItalicAngle=0,
        Ascent=1000,
        Descent=-1,
        CapHeight=1000,
        StemV=80,
        FontFile2=archivo,
    ))
    descendiente = pdf.make_indirect(Dictionary(
        Type=Name.Font,
        Subtype=Name.CIDFontType2,
        BaseFont=Name("/" + _NOMBRE_FUENTE),
        CIDToGIDMap=Stream(pdf, b"\x00\x01" * 65536),
        CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
        FontDescriptor=descriptor,
        DW=_DW,
    ))
    return pdf.make_indirect(Dictionary(
        Type=Name.Font,
        Subtype=Name.Type0,
        BaseFont=Name("/" + _NOMBRE_FUENTE),
        Encoding=Name("/Identity-H"),
        DescendantFonts=[descendiente],
        ToUnicode=Stream(pdf, _TO_UNICODE),
    ))


# ----------------------- superposición por página ----------------------------


def _reemplazar_no_invertibles(pdf: Pdf, doc: Documento,
                               imagenes: dict[int, np.ndarray]) -> set[int]:
    """Sustituye por su imagen aplanada las páginas cuya corrección no es invertible.

    Una foto aplanada (UVDoc/perspectiva) deforma la imagen de forma no
    paramétrica: ``Transformacion`` no puede deshacerla y el texto superpuesto
    al original quedaría desplazado. Esas páginas se reconstruyen como en el
    modo presentable (imagen corregida + texto en su mismo espacio) y conservan
    su posición en el PDF. Sin imagen disponible se dejan intactas (sin capa de
    texto: ``_superponer_texto`` las omite con aviso) — jamás texto desplazado.
    Devuelve los índices ya reconstruidos (su texto va incluido).
    """
    hechas: set[int] = set()
    fuente = None
    for pagina in doc.paginas:
        if (pagina.transformacion.invertible or pagina.origen_texto != "ocr"
                or "error" in (pagina.diagnostico or {}) or not pagina.lineas):
            continue
        imagen = imagenes.get(pagina.indice)
        indice = pagina.indice
        if (imagen is None or getattr(imagen, "size", 0) == 0
                or not 0 <= indice < len(pdf.pages)):
            continue
        fuente = _agregar_pagina_presentable(pdf, pagina, imagen, False, fuente)
        nueva = pdf.pages[-1]
        pdf.pages.insert(indice, nueva)
        del pdf.pages[-1]          # la referencia duplicada del final
        del pdf.pages[indice + 1]  # la página original (foto sin aplanar)
        hechas.add(indice)
    return hechas


def _superponer_texto(pdf: Pdf, doc: Documento,
                      aplanadas: frozenset[int] | set[int] = frozenset()) -> None:
    """Añade la capa invisible a cada página OCR del documento que corresponda."""
    fuente = None
    for pagina in doc.paginas:
        if pagina.origen_texto != "ocr" or "error" in (pagina.diagnostico or {}):
            continue
        if not pagina.transformacion.invertible:
            if pagina.indice not in aplanadas and pagina.lineas:
                _log.warning(
                    "página %d: corrección de foto no invertible y sin imagen "
                    "aplanada; se omite la capa de texto (iría desplazada). "
                    "Use modo='presentable' o pase 'imagenes'", pagina.indice)
            continue
        if not pagina.lineas:
            continue
        if not 0 <= pagina.indice < len(pdf.pages):
            _log.warning("página %d del Documento no existe en el PDF origen "
                         "(%d páginas): se omite", pagina.indice, len(pdf.pages))
            continue
        if pagina.ancho <= 0 or pagina.alto <= 0:
            _log.warning("página %d sin dimensiones de imagen: se omite",
                         pagina.indice)
            continue

        pagina_pdf = pdf.pages[pagina.indice]
        rot_pdf = _rotacion_pdf(pagina_pdf)
        caja_usuario = _caja_pagina(pagina_pdf)
        vis_ancho, vis_alto = _dimensiones_visuales(caja_usuario, rot_pdf)
        geo = _geometria(pagina, vis_ancho, vis_alto)
        if abs(geo.ancho_pt - vis_ancho) > 1.0 or abs(geo.alto_pt - vis_alto) > 1.0:
            _log.warning(
                "página %d: el tamaño en pt del Documento (%.1f x %.1f) no "
                "coincide con la página del PDF (%.1f x %.1f); el texto puede "
                "quedar desplazado", pagina.indice, geo.ancho_pt, geo.alto_pt,
                vis_ancho, vis_alto)

        nombre = _nombre_fuente_libre(pagina_pdf)
        cuerpo = _cuerpo_texto(pagina, geo, nombre)
        if cuerpo is None:
            continue
        if fuente is None:
            fuente = _crear_fuente(pdf)
        _asegurar_recursos_propios(pagina_pdf)
        if not capa_vieja_conservada():
            limpieza = quitar_capa_vieja(pdf, pagina_pdf)
            if limpieza.cambio or limpieza.bloques_mixtos:
                _log.info("página %d: capa OCR vieja quitada (%d bloques, %d forms; "
                          "%d bloques mixtos se dejan)", pagina.indice,
                          limpieza.bloques_quitados, limpieza.forms_quitados,
                          limpieza.bloques_mixtos)
        pagina_pdf.add_resource(fuente, Name.Font, name=Name(nombre))

        partes = ["q"]
        matriz = _matriz_visual_a_usuario(rot_pdf, caja_usuario)
        if matriz is not None:
            partes.append(" ".join(_num(v, 6) for v in matriz) + " cm")
        partes += [cuerpo, "Q"]
        # el "q" antepuesto protege el render original; el stream añadido abre
        # con tantos "Q" como niveles de "q" dejara sin cerrar el contenido
        # original (más el antepuesto): un único "Q" solo desharía el último y
        # la capa heredaría una CTM ajena (texto fuera de página). El desbalance
        # se mide ANTES de añadir nuestros streams.
        niveles_sin_cerrar = _desbalance_q(pagina_pdf)
        pagina_pdf.contents_add(Stream(pdf, b"q\n"), prepend=True)
        # abre con \n: pdfium une los flujos con un espacio y un comentario al final del
        # contenido original se comería el primer Q (la capa heredaría su CTM: desplazada)
        contenido = "\n" + "Q\n" * (niveles_sin_cerrar + 1) + "\n".join(partes) + "\n"
        pagina_pdf.contents_add(Stream(pdf, contenido.encode("ascii")))


def _desbalance_q(pagina_pdf: pikepdf.Page) -> int:
    """Niveles de ``q`` que el contenido original deja sin cerrar (0 si ilegible).

    Simula la pila de estados gráficos sobre los operadores ``q``/``Q`` del
    contenido (un ``Q`` de más no descuenta: los visores ignoran el underflow,
    igual que nosotros). Si el contenido no se puede parsear se asume 0, el
    comportamiento histórico.
    """
    try:
        instrucciones = pikepdf.parse_content_stream(pagina_pdf, "q Q")
    except (pikepdf.PdfError, RuntimeError, TypeError, ValueError) as exc:
        _log.warning("no se pudo medir el balance q/Q del contenido original "
                     "(%s): se asume balanceado", exc)
        return 0
    niveles = 0
    for instruccion in instrucciones:
        operador = str(instruccion.operator)
        if operador == "q":
            niveles += 1
        elif operador == "Q" and niveles > 0:
            niveles -= 1
    return niveles


def _cuerpo_texto(pagina: Pagina, geo: _GeoPagina, nombre: str) -> str | None:
    """Bloques BT..ET (uno por línea) de la página, o None si no hay nada útil."""
    origen = _mapear_punto(0.0, 0.0, geo)
    eje_x = _mapear_punto(1.0, 0.0, geo)
    vx, vy = eje_x[0] - origen[0], eje_x[1] - origen[1]
    s = math.hypot(vx, vy)             # similitud: factor pt/px exacto del mapeo
    if not (s > 0 and math.isfinite(s)):
        return None
    cos_a, sin_a = vx / s, vy / s      # dirección de la línea base en el PDF
    bloques = [bloque for linea in pagina.lineas
               if (bloque := _bloque_linea(linea, geo, s, cos_a, sin_a,
                                           nombre, pagina.indice)) is not None]
    return "\n".join(bloques) if bloques else None


def _bloque_linea(linea: Linea, geo: _GeoPagina, s: float, cos_a: float,
                  sin_a: float, nombre: str, indice: int) -> str | None:
    """Sección BT..ET de una línea: Tf+3 Tr+Tm y, por palabra, Tz/Td/Tj + espacio."""
    x0, y0, x1, y1 = linea.caja
    if not _caja_finita(linea.caja) or not (x1 > x0 and y1 > y0):
        return None
    palabras = _palabras_utiles(linea, indice)
    if not palabras:
        return None
    # tamaño = mediana de alturas de PALABRA, no la caja de línea: una línea
    # fusionada (des-guionado) abarca dos renglones físicos y su unión mediría
    # el doble del renglón real; el salto entre renglones lo absorbe el ty del Td
    alturas = sorted(p.caja[3] - p.caja[1] for p in palabras)
    tamano = alturas[len(alturas) // 2] * s
    if tamano <= 0:
        return None

    # línea base en la esquina inferior izquierda de la primera palabra
    ex, ey = _mapear_punto(palabras[0].caja[0], palabras[0].caja[3], geo)
    ops = [
        "BT",
        f"{nombre} {_num(tamano)} Tf",
        "3 Tr",
        f"{_num(cos_a, 6)} {_num(sin_a, 6)} {_num(-sin_a, 6)} {_num(cos_a, 6)} "
        f"{_num(ex)} {_num(ey)} Tm",
    ]
    anterior: Palabra | None = None
    for palabra in palabras:
        px0, _, px1, py1 = palabra.caja
        if anterior is None:
            tx = ty = 0.0
        else:
            hueco = (px0 - anterior.caja[2]) * s
            tx = (px0 - anterior.caja[0]) * s
            ty = (anterior.caja[3] - py1) * s
            if hueco > 0:
                # el espacio explícito viaja en el MISMO Tj que la palabra anterior: un Tj
                # aparte con /Rotate 270 hace que pdfium parta la línea en cada palabra
                ops[-1] = ops[-1][:-4] + "0020> Tj"
            else:
                # palabras contiguas o solapadas: el espacio va al ARRANQUE de la
                # palabra (pdfium reordena un espacio que retrocede) y un segundo
                # Td vacío devuelve el cursor al origen de la palabra
                ops.append(f"{_num(tx)} {_num(ty)} Td")
                ops.append(f"{_num(_TZ_ESPACIO_MIN)} Tz")
                ops.append("<0020> Tj")
                tx = ty = 0.0
            # Td relativo entre arranques de palabra, en unidades de texto
            # (el eje Y de la imagen apunta hacia abajo: se invierte)
        ancho = (px1 - px0) * s
        ops.append(f"{_num(tx)} {_num(ty)} Td")
        ops.append(f"{_num(_tz(ancho, len(palabra.texto), tamano))} Tz")
        ops.append(f"<{palabra.texto.encode('utf-16-be').hex()}> Tj")
        anterior = palabra
    ops.append("ET")
    return "\n".join(ops)


def _palabras_utiles(linea: Linea, indice: int) -> list[Palabra]:
    """Palabras emitibles de la línea (texto no vacío, solo BMP, caja finita).

    Sin posiciones por palabra (``linea.palabras == []``) la línea entera se
    emite como una sola palabra que ocupa su caja: los espacios internos
    reciben el mismo Tz uniforme, pero el texto extraído es exacto.

    Una caja con NaN/inf produciría tokens ``nan``/``inf`` inválidos en el
    content stream (PDF 32000-1 §7.3.3) y los visores descartarían la línea
    entera; un surrogate suelto reventaría la codificación UTF-16BE: ambas
    palabras se descartan con warning sin arrastrar a las sanas. La capa de
    texto no lleva controles bidi de incrustación, anulación ni aislamiento
    (``legereocr._bidi``): copiar y pegar no debe traer «RLO fdp.exe PDI».
    """
    candidatas = linea.palabras or (
        [Palabra(texto=linea.texto.strip(), caja=linea.caja,
                 confianza=linea.confianza)]
        if linea.texto and linea.texto.strip() else [])
    utiles = []
    for palabra in candidatas:
        texto = quitar_bidi(palabra.texto).strip()
        if not texto:
            continue
        if not _caja_finita(palabra.caja):
            # el texto del documento no va a los registros (puede ser un dato personal)
            _log.warning("página %d: una palabra de %d caracteres omitida del PDF buscable "
                         "(caja no finita)", indice, len(texto))
            continue
        if any(ord(c) > 0xFFFF or 0xD800 <= ord(c) <= 0xDFFF for c in texto):
            _log.warning("página %d: una palabra de %d caracteres omitida del PDF buscable "
                         "(codepoint fuera del BMP o surrogate suelto)",
                         indice, len(texto))
            continue
        if texto != palabra.texto:
            palabra = Palabra(texto=texto, caja=palabra.caja,
                              confianza=palabra.confianza)
        utiles.append(palabra)
    return utiles


def _caja_finita(caja: tuple[float, float, float, float]) -> bool:
    """True si los cuatro valores de la caja son números finitos."""
    return all(math.isfinite(v) for v in caja)


def _tz(ancho_pt: float, n_unidades: int, tamano: float) -> float:
    """Escala horizontal (%) para que ``n`` CID midan exactamente ``ancho_pt``.

    Ancho natural de un CID = tamaño/2 (DW=500): Tz = 100·ancho/(n·tamaño/2).
    """
    natural = n_unidades * tamano / 2.0
    if natural <= 0:
        return 100.0
    return max(100.0 * ancho_pt / natural, _TZ_MINIMO)


# ------------------- páginas del PDF: recursos y espacios --------------------


def _heredado(obj: pikepdf.Object, clave: Name, tope: int = 64):
    """Valor de ``clave`` en el dict de página o heredado por la cadena /Parent.

    Tolera árboles malformados (nodos no-dict, ciclos): devuelve None en vez
    de propagar — el atributo heredado es opcional, no vale tumbar la página.
    """
    nodo = obj
    for _ in range(tope):
        if nodo is None:
            return None
        try:
            valor = nodo.get(clave)
            if valor is not None:
                return valor
            nodo = nodo.get(Name.Parent)
        except (TypeError, AttributeError, pikepdf.PdfError):
            return None
    return None


def _rotacion_pdf(pagina_pdf: pikepdf.Page) -> int:
    """/Rotate efectivo (heredable) normalizado a 0/90/180/270."""
    bruto = _heredado(pagina_pdf.obj, Name.Rotate)
    try:
        grados = int(bruto) if bruto is not None else 0
    except (TypeError, ValueError):
        grados = 0
    grados %= 360
    if grados % 90:
        _log.warning("/Rotate no múltiplo de 90 (%d): se redondea", grados)
        grados = round(grados / 90.0) * 90 % 360
    return grados


def _caja_pagina(pagina_pdf: pikepdf.Page) -> tuple[float, float, float, float]:
    """Caja efectiva CropBox ∩ MediaBox (como pdfium) normalizada: x0<=x1, y0<=y1.

    Un CropBox que se sale del MediaBox se recorta a él; sin CropBox, o si la intersección queda
    vacía, vale el MediaBox.
    """
    def normalizada(caja) -> tuple[float, float, float, float]:
        v = [float(x) for x in caja]
        x0, x1 = sorted((v[0], v[2]))
        y0, y1 = sorted((v[1], v[3]))
        return x0, y0, x1, y1

    media = normalizada(pagina_pdf.mediabox)
    try:
        recorte = normalizada(pagina_pdf.cropbox)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return media
    x0, y0 = max(media[0], recorte[0]), max(media[1], recorte[1])
    x1, y1 = min(media[2], recorte[2]), min(media[3], recorte[3])
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return media
    return x0, y0, x1, y1


def _dimensiones_visuales(caja: tuple[float, float, float, float],
                          rot: int) -> tuple[float, float]:
    ancho, alto = caja[2] - caja[0], caja[3] - caja[1]
    return (alto, ancho) if rot in (90, 270) else (ancho, alto)


def _matriz_visual_a_usuario(rot: int, caja: tuple[float, float, float, float]
                             ) -> tuple[float, ...] | None:
    """Matriz ``cm`` del espacio visual (como se muestra) al espacio de usuario.

    Compensa el /Rotate de la página y el origen de su caja; None si es la
    identidad (caso común: sin /Rotate y caja en el origen).
    """
    x0, y0, x1, y1 = caja
    ancho, alto = x1 - x0, y1 - y0
    if rot == 90:
        matriz = (0.0, 1.0, -1.0, 0.0, x0 + ancho, y0)
    elif rot == 180:
        matriz = (-1.0, 0.0, 0.0, -1.0, x0 + ancho, y0 + alto)
    elif rot == 270:
        matriz = (0.0, -1.0, 1.0, 0.0, x0, y0 + alto)
    else:
        matriz = (1.0, 0.0, 0.0, 1.0, x0, y0)
    return None if matriz == (1.0, 0.0, 0.0, 1.0, 0.0, 0.0) else matriz


def _asegurar_recursos_propios(pagina_pdf: pikepdf.Page) -> None:
    """Garantiza /Resources en la página, copiando el heredado si solo existe arriba.

    Copia superficial de dos niveles (el dict y su /Font) para que añadir
    nuestra fuente no mute recursos compartidos por otras páginas.
    """
    obj = pagina_pdf.obj
    if obj.get(Name.Resources) is None:
        heredado = _heredado(obj, Name.Resources)
        obj.Resources = (Dictionary() if heredado is None
                         else Dictionary({k: v for k, v in heredado.items()}))
        fuentes = obj.Resources.get(Name.Font)
        if fuentes is not None:
            obj.Resources.Font = Dictionary({k: v for k, v in fuentes.items()})


def _nombre_fuente_libre(pagina_pdf: pikepdf.Page) -> str:
    """Nombre de recurso /Font no usado por la página (efectivo, con herencia)."""
    recursos = _heredado(pagina_pdf.obj, Name.Resources)
    existentes: set[str] = set()
    if recursos is not None:
        fuentes = recursos.get(Name.Font)
        if fuentes is not None:
            try:
                existentes = {str(k) for k in fuentes.keys()}
            except (TypeError, AttributeError):
                existentes = set()
    nombre, i = "/fLegere", 0
    while nombre in existentes:
        i += 1
        nombre = f"/fLegere{i}"
    return nombre


# ------------------ página presentable, MRC-lite y PDF/A ---------------------


class _RespaldoOrigen:
    """PDF base del origen para las páginas que NO se reconstruyen.

    Carga perezosa: si todas las páginas del documento traen imagen corregida
    el origen no se abre (con origen imagen, construir su PDF base costaría
    re-leer y re-comprimir todos los frames para nada). ``registrar`` acumula
    los diagnósticos vistos: si el respaldo se construye a mitad de stream,
    ``_pdf_desde_imagen`` resuelve el DPI por frame con lo que haya (los
    frames aún no vistos caen a los metadatos de la imagen, como siempre).
    """

    def __init__(self, origen: Path, extension: str,
                 pila: contextlib.ExitStack, password: str | None = None) -> None:
        self._origen = origen
        self._password = password
        self._extension = extension
        self._pila = pila
        self._pdf: Pdf | None = None
        self._diags: dict[int, dict] = {}

    def registrar(self, pagina: Pagina) -> None:
        self._diags[pagina.indice] = pagina.diagnostico or {}

    def copiar_pagina(self, destino: Pdf, pagina: Pagina) -> None:
        base = self._asegurar()
        if base is None or not 0 <= pagina.indice < len(base.pages):
            _log.warning("página %d sin imagen corregida ni página de origen: "
                         "se omite del PDF presentable", pagina.indice)
            return
        destino.pages.append(base.pages[pagina.indice])

    def _asegurar(self) -> Pdf | None:
        if self._pdf is None:
            try:
                if self._extension == ".pdf":
                    verificar_estructura(self._origen)
                    self._pdf = self._pila.enter_context(
                        abrir_pikepdf(self._origen, self._password))
                else:
                    self._pdf = _pdf_desde_imagen(self._origen, self._diags,
                                                  self._pila)
            except (OSError, ValueError, pikepdf.PdfError) as exc:
                _log.warning("no se pudo abrir el origen '%s' para copiar "
                             "páginas sin imagen (%s)", self._origen, exc)
                self._pdf = None
        return self._pdf


def _sin_cunas(pagina: Pagina, imagen: np.ndarray) -> np.ndarray:
    """La hoja enderezada sin las cuñas blancas del giro (solo en lo que se mira; el OCR leyó la imagen original).

    Una foto corregida (``foto_correccion``) tiene su propio fondo: no se toca.
    """
    grados = float(pagina.transformacion.deskew_grados or 0.0)
    if not grados or (pagina.diagnostico or {}).get("foto_correccion"):
        return imagen
    from legereocr.pre.geometria import rellenar_cunas
    return rellenar_cunas(imagen, grados)


def _agregar_pagina_presentable(pdf: Pdf, pagina: Pagina, imagen: np.ndarray,
                                mrc_lite: bool, fuente) -> "pikepdf.Object | None":
    """Añade la página reconstruida desde la imagen corregida + capa de texto.

    La página mide ``px · 72/(dpi·escala)`` — el mismo factor px→pt del mapeo
    fiel (``_geometria``), que deshace también la ``escala_carga``: el tamaño
    físico es el original (más el margen del lienzo expandido del deskew).
    El texto invisible se emite con la geometría IDENTIDAD (las cajas ya viven
    en los px de esta imagen): sin mapeo inverso. Devuelve la ``fuente``
    glyphless (creada una sola vez por documento, solo si hay texto).
    """
    imagen = _sin_cunas(pagina, imagen)
    alto_px, ancho_px = imagen.shape[:2]
    if (ancho_px, alto_px) != (pagina.ancho, pagina.alto):
        _log.warning("página %d: la imagen corregida (%dx%d) no coincide con "
                     "la Pagina (%dx%d); el texto puede quedar desplazado",
                     pagina.indice, ancho_px, alto_px, pagina.ancho, pagina.alto)
    factor = _geometria(pagina).factor
    ancho_pt, alto_pt = ancho_px * factor, alto_px * factor

    pagina_pdf = pagina_en_blanco(pdf, ancho_pt, alto_pt)
    xobjetos = Dictionary()
    cm = f"{_num(ancho_pt)} 0 0 {_num(alto_pt)} 0 0 cm"
    if mrc_lite:
        fondo, tinta, colores = _capas_mrc(
            imagen, [l.caja for l in pagina.lineas], color=True)
        xobjetos.ImF = pdf.make_indirect(fondo(pdf))
        xobjetos.ImT = pdf.make_indirect(tinta(pdf))
        # fondo debajo; máscara de tinta NEGRA encima (0 g = negro de relleno);
        # los trazos de color, cada uno con su máscara y su tono de relleno
        partes = ["q", f"q {cm} /ImF Do Q", "0 g", f"q {cm} /ImT Do Q"]
        for i, (rgb, mascara) in enumerate(colores):
            xobjetos[Name(f"/ImC{i}")] = pdf.make_indirect(mascara(pdf))
            r, g, b = (_num(v) for v in rgb)
            partes.append(f"{r} {g} {b} rg q {cm} /ImC{i} Do Q")
        partes.append("Q")
    else:
        datos, modo = _jpeg_de_imagen(imagen, _JPEG_CALIDAD_PRESENTABLE)
        xobjetos.ImF = pdf.make_indirect(
            _xobjeto_jpeg(pdf, datos, modo, ancho_px, alto_px))
        partes = ["q", f"{cm} /ImF Do", "Q"]
    pagina_pdf.obj.Resources = Dictionary(XObject=xobjetos)

    geo = _GeoPagina(cos=1.0, sin=0.0, w1=float(ancho_px), h1=float(alto_px),
                     w0=float(ancho_px), h0=float(alto_px), rotacion=0,
                     factor=factor, ancho_pt=ancho_pt, alto_pt=alto_pt)
    cuerpo = _cuerpo_texto(pagina, geo, "/fLegere")
    if cuerpo is not None:
        if fuente is None:
            fuente = _crear_fuente(pdf)
        pagina_pdf.add_resource(fuente, Name.Font, name=Name("/fLegere"))
        partes.append(cuerpo)
    contenido = "\n".join(partes) + "\n"
    pagina_pdf.obj.Contents = pdf.make_indirect(
        Stream(pdf, contenido.encode("ascii")))
    return fuente


def _jpeg_de_imagen(imagen: np.ndarray, calidad: int) -> tuple[bytes, str]:
    """``(bytes JPEG, modo PIL)`` de una imagen BGR o gris del pipeline.

    Una imagen de 3 canales con los tres iguales (escaneo gris que viajó como
    BGR) se comprime en gris: mismo render, ~1/3 del peso.
    """
    from PIL import Image

    if imagen.ndim == 3 and imagen.shape[2] == 3:
        if (np.array_equal(imagen[:, :, 0], imagen[:, :, 1])
                and np.array_equal(imagen[:, :, 1], imagen[:, :, 2])):
            plana, modo = imagen[:, :, 0], "L"
        else:
            plana, modo = imagen[:, :, ::-1], "RGB"        # BGR → RGB
    elif imagen.ndim == 2:
        plana, modo = imagen, "L"
    else:
        raise ValueError(f"imagen corregida con forma no soportada: "
                         f"{imagen.shape} (se espera HxW o HxWx3 BGR)")
    salida = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(plana), modo).save(
        salida, format="JPEG", quality=calidad)
    return salida.getvalue(), modo


def _suavizar_ruido(gris: np.ndarray) -> np.ndarray:
    """Gris listo para umbralizar una página ruidosa.

    Grano continuo (gaussiano): desenfoque gaussiano 3x3, que conserva los
    puntos de 2-3 px y los trazos de 1 px. Ruido impulsivo (sal y pimienta):
    sin tocar — el desenfoque lo esparce en manchas y la mediana borra los
    trazos finos; sus píxeles sueltos los quita ``_limpiar_motas``.
    """
    import cv2

    med = cv2.medianBlur(gris, 3)
    impulsos = float((cv2.absdiff(gris, med) > 80).mean())
    return gris if impulsos > 0.005 else cv2.GaussianBlur(gris, (3, 3), 0)


def _pagina_ruidosa(tinta: np.ndarray) -> bool:
    """True si la máscara cruda trae grano denso (componentes de ≤ 3 px)."""
    import cv2

    n, _, st, _ = cv2.connectedComponentsWithStats(tinta, connectivity=8)
    diminutos = int((st[1:, cv2.CC_STAT_AREA] <= 3).sum())
    return diminutos * 1e6 / tinta.size > _RUIDO_DENSIDAD


def _limpiar_motas(tinta: np.ndarray, cajas=()) -> np.ndarray:
    """Quita de la máscara (255 = tinta) el grano que no es trazo de texto.

    ``cajas``: (x0, y0, x1, y1) en px de la máscara; lo que cae dentro de una
    caja de texto del OCR se protege de la regla de aislamiento (no del
    tamaño mínimo). Devuelve una máscara nueva; si no se puede medir la altura
    de letra (página sin texto), la devuelve intacta.
    """
    import cv2

    n, lab, st, _ = cv2.connectedComponentsWithStats(tinta, connectivity=8)
    if n <= 1:
        return tinta
    area, alto = st[:, cv2.CC_STAT_AREA], st[:, cv2.CC_STAT_HEIGHT]
    ref = (area >= 30) & (alto >= 6)
    ref[0] = False
    if int(ref.sum()) < 5:
        return tinta
    h = float(np.median(alto[ref]))
    sustancial = (alto >= 0.4 * h) | (area >= (0.35 * h) ** 2)
    sustancial[0] = False
    chico = area < (_MOTA_AISLADA * h) ** 2
    grano = area < max(3.0, (_MOTA_MIN * h) ** 2)
    protegido = np.zeros(tinta.shape, np.uint8)
    for x0, y0, x1, y1 in cajas:
        protegido[max(0, int(y0)):max(0, int(y1)) + 1,
                  max(0, int(x0)):max(0, int(x1)) + 1] = 1
    k = int(2 * _MOTA_RADIO * h) | 1
    cerca = cv2.dilate(sustancial[lab].astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    prot_c = np.zeros(n, bool)
    prot_c[np.unique(lab[(cerca | protegido).astype(bool)])] = True
    quitar = grano | (chico & ~prot_c)
    quitar[0] = False
    quitar[sustancial] = False
    if not quitar.any():
        return tinta
    return np.where(quitar[lab], 0, tinta).astype(np.uint8)


_FILTRO_RUIDO = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def _grano_papel(fondo: np.ndarray) -> float:
    """Desviación del grano del fondo (px de 8 bits), robusta a bordes y tinta.

    Mediana del filtro laplaciano doble (Immerkaer): los bordes y los sellos
    son minoría de la página y no mueven la mediana.
    """
    import cv2

    gris = fondo if fondo.ndim == 2 else cv2.cvtColor(fondo, cv2.COLOR_BGR2GRAY)
    d = cv2.filter2D(gris.astype(np.float32), -1, _FILTRO_RUIDO)
    return float(1.4826 * np.median(np.abs(d)) / 6.0)


def _alisar_fondo(fondo: np.ndarray) -> np.ndarray:
    """Quita el grano del papel del fondo MRC sin tocar sellos, logos ni fotos.

    Solo actúa si el grano medido supera ``_MRC_GRANO_MIN`` (una imagen limpia
    sale intacta). Filtro bilateral cuyo umbral de color sigue al grano: lo que
    cambia menos que el ruido se promedia; los bordes de sellos y logos, que
    lo superan con holgura, se conservan.
    """
    import cv2

    sigma = _grano_papel(fondo)
    if sigma < _MRC_GRANO_MIN:
        return fondo
    color = max(_MRC_ALISADO_COLOR_MIN, _MRC_ALISADO_COLOR_K * sigma)
    salida = fondo
    for _ in range(_MRC_ALISADO_PASADAS):
        salida = cv2.bilateralFilter(salida, _MRC_ALISADO_D, color, _MRC_ALISADO_ESPACIO)
    return salida


def _separar_tinta_color(imagen: np.ndarray, tinta: np.ndarray):
    """Separa de la máscara negra los trazos de color: ``(tinta_negra, capas)``.

    ``capas`` es una lista de ``(rgb, mascara)``: una máscara 1-bit (255 =
    tinta) por cubo de tono, con su color típico (el de los píxeles más
    cromáticos, no el del borde suavizado). Sin tinta de color devuelve la
    máscara intacta y ``[]``. Un tono con menos de ``_MRC_COLOR_MIN_PX``
    píxeles se queda en la capa negra.
    """
    import cv2

    if imagen.ndim != 3:
        return tinta, []
    croma = (imagen.max(axis=2).astype(np.int16)
             - imagen.min(axis=2).astype(np.int16))
    nucleo = (tinta > 0) & (croma >= _MRC_CROMA)
    if not nucleo.any():
        return tinta, []
    color = (cv2.dilate(nucleo.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)         & (tinta > 0)
    hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)
    ancho_cubo = 180 // _MRC_COLOR_TONOS
    cubo = ((hsv[..., 0].astype(np.int16) + ancho_cubo // 2) // ancho_cubo)         % _MRC_COLOR_TONOS
    capas, negra = [], tinta.copy()
    for k in range(_MRC_COLOR_TONOS):
        del_tono = nucleo & (cubo == k)
        if int(del_tono.sum()) < _MRC_COLOR_MIN_PX:
            continue
        pix, c = imagen[del_tono], croma[del_tono]
        fuertes = pix[c >= np.percentile(c, 85)]
        bgr = np.median(fuertes, axis=0)
        # el borde suavizado de un trazo de ese tono también pasa a su capa
        mascara = np.where(color & (cubo == k), 255, 0).astype(np.uint8)
        negra[mascara > 0] = 0
        capas.append((tuple(float(v) for v in bgr[::-1]), mascara))
    return negra, capas


def _capas_mrc(imagen: np.ndarray, cajas=(), color=False):
    """Capas MRC-lite de la imagen corregida: ``(fondo, tinta)`` como factorías.

    Con ``color=True`` devuelve ``(fondo, tinta, capas_color)``: los trazos de
    color (firma azul, sello rojo) salen de la máscara negra y se pintan cada
    uno en su tono con su propia máscara 1-bit; ``capas_color`` es una lista de
    ``((r, g, b) en 0-1, factoría)`` (vacía si la página no trae color).

    Cada elemento es un callable ``f(pdf) -> Stream`` (los bytes comprimidos ya
    están calculados; solo falta el ``Pdf`` dueño del stream):

    - ``tinta``: máscara 1-bit de la tinta por umbral adaptativo gaussiano
      (ImageMask CCITT G4 — o Flate si el G4 no saliera en un solo strip —
      que el content stream pinta de negro ENCIMA del fondo).
    - ``fondo``: la imagen con la tinta RELLENADA con la mediana local
      (inpaint barato), submuestreada ``_MRC_SUBMUESTREO``x y a JPEG calidad
      ``_MRC_JPEG_CALIDAD_FONDO``, DEBAJO.
    """
    import cv2

    gris = (imagen if imagen.ndim == 2
            else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY))
    tinta = cv2.adaptiveThreshold(gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, _MRC_UMBRAL_VENTANA,
                                  _MRC_UMBRAL_C)            # 255 = tinta
    if _pagina_ruidosa(tinta):
        tinta = cv2.adaptiveThreshold(_suavizar_ruido(gris), 255,
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, _MRC_UMBRAL_VENTANA,
                                      _MRC_UMBRAL_C)
    tinta_bruta = tinta                 # el fondo rellena TODO lo oscuro, grano incluido
    tinta = _limpiar_motas(tinta, cajas)
    capas_color = []
    if color:
        tinta, capas_color = _separar_tinta_color(imagen, tinta)
    alto_px, ancho_px = gris.shape[:2]

    # --- fondo: submuestrear primero (4x menos trabajo), tapar la tinta ---
    fw = max(1, round(ancho_px / _MRC_SUBMUESTREO))
    fh = max(1, round(alto_px / _MRC_SUBMUESTREO))
    base = imagen if imagen.ndim == 3 else gris
    fondo = cv2.resize(base, (fw, fh), interpolation=cv2.INTER_AREA)
    # la tinta submuestreada por área deja grises en los bordes: cualquier
    # rastro (>0) cuenta como tinta y un dilate 3x3 cubre el halo del JPEG
    tinta_f = cv2.dilate((cv2.resize(tinta_bruta, (fw, fh),
                                     interpolation=cv2.INTER_AREA) > 0)
                         .astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    mediana = cv2.medianBlur(fondo, _MRC_MEDIANA)
    seleccion = (tinta_f > 0)[..., None] if fondo.ndim == 3 else (tinta_f > 0)
    relleno = _alisar_fondo(np.where(seleccion, mediana, fondo))
    datos_fondo, modo_fondo = _jpeg_de_imagen(relleno, _MRC_JPEG_CALIDAD_FONDO)

    def fondo_xobj(pdf: Pdf):
        return _xobjeto_jpeg(pdf, datos_fondo, modo_fondo, fw, fh)

    # --- máscara: 1-bit, tinta = 0 (negro PIL) → G4 con BlackIs1 pinta tinta ---
    def fabrica_mascara(mascara):
        g4 = _g4_de_mascara(255 - mascara)
        if g4 is not None:
            filtro = dict(Filter=Name.CCITTFaxDecode,
                          DecodeParms=Dictionary(K=-1, Columns=ancho_px,
                                                 Rows=alto_px, BlackIs1=True),
                          datos=g4)
        else:
            # respaldo sin pérdida: bits crudos (1 = papel, 0 = tinta; con el
            # /Decode [0 1] implícito del ImageMask el 0 PINTA) + Flate
            import zlib

            bits = np.packbits(mascara == 0, axis=1)
            filtro = dict(Filter=Name.FlateDecode, DecodeParms=None,
                          datos=zlib.compress(bits.tobytes(), 6))

        def mascara_xobj(pdf: Pdf):
            xobj = Stream(pdf, filtro["datos"])
            xobj.Type = Name.XObject
            xobj.Subtype = Name.Image
            xobj.Width = ancho_px
            xobj.Height = alto_px
            xobj.ImageMask = True
            xobj.BitsPerComponent = 1
            xobj.Filter = filtro["Filter"]
            if filtro["DecodeParms"] is not None:
                xobj.DecodeParms = filtro["DecodeParms"]
            return xobj

        return mascara_xobj

    tinta_xobj = fabrica_mascara(tinta)
    if color:
        return fondo_xobj, tinta_xobj, [
            (tuple(v / 255.0 for v in rgb), fabrica_mascara(mascara))
            for rgb, mascara in capas_color]
    return fondo_xobj, tinta_xobj


def _g4_de_mascara(mascara: np.ndarray) -> bytes | None:
    """Stream CCITT G4 de una máscara uint8 (0 = tinta) vía Pillow/libtiff.

    Pillow no expone el codificador G4 directamente: se escribe un TIFF en
    memoria forzando UN solo strip (``ROWSPERSTRIP`` = alto; sin eso libtiff
    parte en strips de ~8 KB y el stream no sería un G4 contiguo embebible) y
    se extrae el strip. ``None`` si algo del camino TIFF falla (el llamador
    cae a Flate sin pérdida).
    """
    from PIL import Image, TiffImagePlugin

    try:
        mask = Image.fromarray(mascara, "L").convert("1", dither=Image.Dither.NONE)
        tiff = io.BytesIO()
        mask.save(tiff, format="TIFF", compression="group4",
                  tiffinfo={TiffImagePlugin.ROWSPERSTRIP: mascara.shape[0]})
        tiff.seek(0)
        with Image.open(tiff) as relectura:
            offsets = relectura.tag_v2[TiffImagePlugin.STRIPOFFSETS]
            tamanos = relectura.tag_v2[TiffImagePlugin.STRIPBYTECOUNTS]
            if len(offsets) != 1:
                _log.warning("G4 en %d strips (se esperaba 1): la máscara MRC "
                             "cae a Flate", len(offsets))
                return None
            tiff.seek(offsets[0])
            return tiff.read(tamanos[0])
    except (OSError, KeyError, ValueError) as exc:
        _log.warning("no se pudo codificar la máscara MRC en G4 (%s): cae a "
                     "Flate", exc)
        return None


@functools.lru_cache(maxsize=1)
def _bytes_icc() -> bytes:
    """Bytes del perfil sRGB empaquetado (mismo respaldo de ruta que la fuente)."""
    try:
        recurso = resources.files("legereocr") / "recursos" / _ICC_SRGB
        return recurso.read_bytes()
    except (OSError, ModuleNotFoundError, TypeError):
        ruta = Path(__file__).resolve().parent.parent / "recursos" / _ICC_SRGB
        if ruta.is_file():
            return ruta.read_bytes()
        raise FileNotFoundError(
            f"falta legereocr/recursos/{_ICC_SRGB} (perfil sRGB2014 de "
            "color.org; ver legereocr/recursos/LEEME-sRGB.txt)") from None


def _aplicar_pdfa(pdf: Pdf) -> None:
    """Marca el PDF como PDF/A-2B: OutputIntent GTS_PDFA1 sRGB + XMP pdfaid.

    Marcado ESTRUCTURAL (los dos elementos que distinguen un PDF/A de un PDF
    normal cuando el contenido ya cumple): la conformidad plena se valida con
    veraPDF fuera de esta máquina. pikepdf escribe el XMP sin comprimir (lo
    exige PDF/A) y qpdf añade el /ID del trailer al guardar. El contenido ajeno que
    trae ``/Interpolate true`` o fuentes TrueType sin incrustar se limpia antes
    (``pdfa_fuentes``): sin tocar texto ni píxeles.
    """
    preparar_pdfa(pdf)
    _acotar_cajas_pdfa(pdf)
    perfil = Stream(pdf, _bytes_icc())
    perfil.N = 3
    intento = Dictionary(
        Type=Name.OutputIntent,
        S=Name.GTS_PDFA1,
        OutputConditionIdentifier="sRGB",
        Info="sRGB2014 (IEC 61966-2-1)",
        DestOutputProfile=pdf.make_indirect(perfil),
    )
    pdf.Root.OutputIntents = pikepdf.Array([pdf.make_indirect(intento)])
    with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
        meta["pdfaid:part"] = "2"
        meta["pdfaid:conformance"] = "B"


_CAJAS_PAGINA = ("/MediaBox", "/CropBox", "/BleedBox", "/TrimBox", "/ArtBox")


def _acotar_cajas_pdfa(pdf: Pdf) -> int:
    """ISO 19005-2 §6.1.13: cada lado de las cajas de página debe medir 3..14400 unidades.

    Una página fuera de rango (imagen de 10 px a 300 dpi, o un pliego enorme) se reescala: las cajas, el
    contenido (``cm``) y los ``/Rect`` de las anotaciones se multiplican por ``k`` y ``/UserUnit`` por ``1/k``,
    de modo que el tamaño físico no cambia. Devuelve cuántas páginas se ajustaron.
    """
    ajustadas = 0
    for pag in pdf.pages:
        obj = pag.obj
        cajas = {}
        for clave in _CAJAS_PAGINA:
            try:
                v = obj.get(clave)
                if v is None and clave in ("/MediaBox", "/CropBox"):
                    v = pag.get(clave)
                if v is not None:
                    cajas[clave] = [float(x) for x in v]
            except (TypeError, ValueError, pikepdf.PdfError):
                continue
        lados = [abs(c[i + 2] - c[i]) for c in cajas.values() if len(c) == 4 for i in (0, 1)]
        if not lados or all(3.0 <= x <= 14400.0 for x in lados):
            continue
        menor, mayor = min(lados), max(lados)
        k = 14400.0 * 0.9999 / mayor if mayor > 14400.0 else 3.0 * 1.001 / max(menor, 1e-9)
        if mayor * k > 14400.0:
            k = 14400.0 * 0.9999 / mayor
        for clave, c in cajas.items():
            obj[clave] = pikepdf.Array([c[0] * k, c[1] * k, c[2] * k, c[3] * k])
        pag.contents_add(Stream(pdf, f"q {k:.9g} 0 0 {k:.9g} 0 0 cm\n".encode()), prepend=True)
        pag.contents_add(Stream(pdf, b"\nQ\n"), prepend=False)
        obj["/UserUnit"] = float(obj.get("/UserUnit", 1.0)) / k
        for an in obj.get("/Annots", None) or []:
            r = an.get("/Rect")
            if r is not None and len(r) == 4:
                an["/Rect"] = pikepdf.Array([float(x) * k for x in r])
        ajustadas += 1
    return ajustadas


# ------------------------ origen imagen → PDF base ---------------------------


# Modos de JPEG embebibles tal cual (DCTDecode los decodifica directo). CMYK
# queda fuera: los JPEG Adobe llevan los canales invertidos y exigen /Decode
# especial — esos siguen el camino Pillow.
_ESPACIOS_JPEG = {"L": Name.DeviceGray, "RGB": Name.DeviceRGB}


def _pdf_desde_imagen(origen: Path, diag_doc: dict[int, dict],
                      pila: contextlib.ExitStack) -> Pdf:
    """PDF base desde una imagen (una página por frame), tamaño px·72/dpi.

    ``diag_doc`` es ``{indice: diagnostico}`` de las páginas del documento.
    El DPI por frame sale del diagnóstico de la página correspondiente
    vía ``_dpi_pagina_original`` (que deshace la escala de carga si la
    ingesta redujo la imagen de trabajo: la página SIEMPRE mide el tamaño
    físico original), con respaldo en los metadatos de la imagen y por último
    ``DPI_IMAGEN_DEFECTO``. La rotación EXIF se aplica igual que en la ingesta
    (las cajas del ``doc`` están sobre esos píxeles).

    Un archivo JPEG sin rotación EXIF se embebe byte a byte con pikepdf
    (``_agregar_pagina_jpeg``): passthrough real, sin recomprimir — el escritor
    PDF de Pillow NO tiene passthrough y re-encoda siempre a calidad 75. El
    resto de frames sí pasa por Pillow (que recomprime L/RGB/CMYK a JPEG):
    con las qtables del JPEG fuente (``quality="keep"``) si el frame sigue
    siendo el original, o calidad 95 si hubo transposición/conversión.
    Los PDF intermedios quedan abiertos en ``pila`` hasta el ``save`` final
    (pikepdf difiere la copia de streams ajenos).
    """
    from PIL import Image, ImageOps

    destino = pila.enter_context(Pdf.new())
    try:
        imagen = pila.enter_context(Image.open(origen))
    except OSError as exc:
        raise ValueError(f"no se pudo abrir la imagen '{origen}': {exc}") from exc
    from ..ingesta.imagenes import contar_frames     # tolera la cadena de IFDs rota de un TIFF truncado
    n_frames = contar_frames(origen)
    for indice in range(n_frames):
        if n_frames > 1:
            try:
                imagen.seek(indice)
                imagen.load()
            except (OSError, ValueError, EOFError, SyntaxError) as exc:
                # frame que NO decodifica (TIFF truncado o dañado): página en blanco para conservar el nº de
                # páginas. Solo por fallo real de decodificación: un error de OCR o de tiempo en el diagnóstico
                # no debe quitar del PDF una imagen legible.
                _log.warning("'%s' frame %d ilegible; página en blanco en el PDF: %s", origen.name, indice, exc)
                pagina_en_blanco(destino, 612, 792)
                continue
        orientacion = _orientacion_exif(imagen)
        sin_rotar = orientacion == 1
        # dimensiones VISUALES del frame original (las orientaciones EXIF 5-8
        # transponen ancho y alto): el espacio donde el doc declara sus pt
        ancho_visual, alto_visual = (imagen.size if orientacion < 5
                                     else (imagen.size[1], imagen.size[0]))
        dpi = _dpi_pagina_original(diag_doc.get(indice, {}), ancho_visual,
                                   alto_visual, imagen)
        if sin_rotar and imagen.format == "JPEG" and imagen.mode in _ESPACIOS_JPEG:
            _agregar_pagina_jpeg(destino, origen.read_bytes(), imagen, dpi)
            continue
        frame = imagen if sin_rotar else ImageOps.exif_transpose(imagen)
        frame = _modo_compatible_pdf(frame)
        # un frame transpuesto o convertido pierde .format y va a calidad 95;
        # los encoders no-JPEG del escritor de Pillow ignoran "quality"
        calidad = "keep" if getattr(frame, "format", None) == "JPEG" else 95
        pagina_pdf = io.BytesIO()
        if frame.mode == "1":
            # bilevel: Pillow lo escribe sin pérdida (CCITT G4) y rechaza ``quality`` para ese modo
            frame.save(pagina_pdf, format="PDF", resolution=dpi)
        else:
            frame.save(pagina_pdf, format="PDF", resolution=dpi, quality=calidad)
        pagina_pdf.seek(0)
        intermedio = pila.enter_context(Pdf.open(pagina_pdf))
        destino.pages.extend(intermedio.pages)
    return destino


def _orientacion_exif(imagen) -> int:
    """Orientación EXIF 1-8 con el mismo saneo que la ingesta (inválida → 1)."""
    orientacion = imagen.getexif().get(0x0112, 1)
    if not isinstance(orientacion, int) or not 1 <= orientacion <= 8:
        return 1
    return orientacion


def _dpi_pagina_original(diag: dict, ancho_visual: int, alto_visual: int,
                         imagen) -> float:
    """DPI que reproduce el tamaño de página ORIGINAL del frame, en pt.

    Si la ingesta redujo la imagen de trabajo (``escala_carga`` < 1), el
    ``dpi_efectivo`` del diagnóstico describe esa imagen REDUCIDA: aplicarlo
    tal cual a los píxeles originales agrandaría la página 1/escala veces.
    Prioridad del cálculo:

    1. tamaño en pt del diagnóstico (``px_visuales · 72 / pt``): exacto por
       construcción — la ingesta fija ``ancho_pt``/``alto_pt`` con los píxeles
       y el DPI ORIGINALES, así que deshace la escala de carga sin redondeos;
    2. ``dpi_efectivo / escala_carga`` (la deshace explícitamente) si el
       diagnóstico no trae los pt;
    3. metadatos de la imagen y, en último término, ``DPI_IMAGEN_DEFECTO``.

    Un diagnóstico corrupto (no numérico, NaN/inf, ceros) cae al siguiente
    nivel: jamás rompe la página.
    """
    ancho_pt = _float_finito(diag.get("ancho_pt"))
    alto_pt = _float_finito(diag.get("alto_pt"))
    if ancho_pt > 0 and ancho_visual > 0:
        dpi = ancho_visual * 72.0 / ancho_pt
    elif alto_pt > 0 and alto_visual > 0:
        dpi = alto_visual * 72.0 / alto_pt
    else:
        dpi_efectivo = _float_finito(diag.get("dpi_efectivo"))
        escala = _float_finito(diag.get("escala_carga"), defecto=1.0)
        dpi = dpi_efectivo / escala if dpi_efectivo > 0 and escala > 0 else 0.0
    if not (math.isfinite(dpi) and dpi > 0):
        dpi = float(_dpi_metadatos(imagen) or DPI_IMAGEN_DEFECTO)
    return dpi


def _float_finito(valor, defecto: float = 0.0) -> float:
    """``valor`` como float finito; ``defecto`` si es inconvertible o no finito."""
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return defecto
    return numero if math.isfinite(numero) else defecto


def _xobjeto_jpeg(pdf: Pdf, datos: bytes, modo: str,
                  ancho_px: int, alto_px: int) -> Stream:
    """XObject de imagen ``/DCTDecode`` con los bytes JPEG tal cual (sin recomprimir)."""
    xobjeto = Stream(pdf, datos)
    xobjeto.Type = Name.XObject
    xobjeto.Subtype = Name.Image
    xobjeto.Width = ancho_px
    xobjeto.Height = alto_px
    xobjeto.ColorSpace = _ESPACIOS_JPEG[modo]
    xobjeto.BitsPerComponent = 8
    xobjeto.Filter = Name.DCTDecode
    return xobjeto


def _agregar_pagina_jpeg(pdf: Pdf, datos: bytes, imagen, dpi: float) -> None:
    """Añade una página cuyo XObject ``/DCTDecode`` ES el archivo JPEG original.

    Técnica img2pdf/OCRmyPDF: el stream de imagen lleva los bytes del archivo
    sin recomprimir (fidelidad byte a byte, verificable por hash) y el content
    stream lo pinta a página completa (``cm`` = ancho x alto en pt).
    """
    ancho_px, alto_px = imagen.size
    xobjeto = _xobjeto_jpeg(pdf, datos, imagen.mode, ancho_px, alto_px)
    ancho_pt, alto_pt = ancho_px * 72.0 / dpi, alto_px * 72.0 / dpi
    pagina = pagina_en_blanco(pdf, ancho_pt, alto_pt)
    pagina.obj.Resources = Dictionary(
        XObject=Dictionary(Im0=pdf.make_indirect(xobjeto)))
    dibujo = f"q {_num(ancho_pt)} 0 0 {_num(alto_pt)} 0 0 cm /Im0 Do Q"
    pagina.obj.Contents = pdf.make_indirect(Stream(pdf, dibujo.encode("ascii")))


def _dpi_metadatos(imagen) -> float | None:
    """DPI declarado por la imagen, descartando valores absurdos (sin unidad)."""
    dpi = imagen.info.get("dpi")
    if isinstance(dpi, (tuple, list)) and dpi:
        dpi = dpi[0]
    try:
        dpi = float(dpi)
    except (TypeError, ValueError):
        return None
    return dpi if 25.0 <= dpi <= 2400.0 else None


def _modo_compatible_pdf(imagen):
    """Convierte al modo más cercano que el escritor PDF de Pillow acepta."""
    from PIL import Image

    if imagen.mode in ("1", "L", "RGB", "CMYK"):
        return imagen
    if imagen.mode == "P":
        return _modo_compatible_pdf(
            imagen.convert("RGBA" if "transparency" in imagen.info else "RGB"))
    if imagen.mode in ("RGBA", "LA", "PA"):
        fondo = Image.new("RGB", imagen.size, (255, 255, 255))
        fondo.paste(imagen, mask=imagen.getchannel("A"))
        return fondo
    if imagen.mode.startswith("I") or imagen.mode == "F":
        return imagen.convert("L")
    return imagen.convert("RGB")


# --------------------------------- utilidades --------------------------------


def _num(valor: float, decimales: int = 4) -> str:
    """Número PDF compacto: sin ceros de cola ni ``-0``.

    Defensa en profundidad: un valor no finito formatearía como ``nan``/``inf``,
    que no son números PDF válidos; se emite ``0`` con warning para que jamás
    salga un token inválido al content stream.
    """
    if not math.isfinite(valor):
        _log.warning("valor no finito en el content stream (%r): se emite 0",
                     valor)
        return "0"
    texto = f"{valor:.{decimales}f}".rstrip("0").rstrip(".")
    return "0" if texto in ("-0", "") else texto


def _es_misma_ruta(a: Path, b: Path) -> bool:
    """True si ambas rutas apuntan al mismo archivo (case-insensitive en Windows)."""
    try:
        return os.path.samefile(a, b)
    except OSError:  # alguna no existe aún: comparación léxica normalizada
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))
