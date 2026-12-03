"""Ingesta de documentos: PDF (pypdfium2) e imágenes sueltas como páginas crudas.

Punto de entrada único: ``iterar_paginas(ruta, dpi=0, paginas=None)`` enruta por
extensión — los PDF van a ``pdf.iterar_paginas_pdf`` y las imágenes sueltas se
tratan como documentos de una sola página.
"""

import functools
import logging
from collections.abc import Iterator
from pathlib import Path

from .. import limites
from ..limites import SeguridadError
from . import imagenes
from .pdf import (
    CHARS_TEXTO_NATIVO,
    IngestaError,
    LineaNativa,
    PaginaCruda,
    PalabraNativa,
    PdfCifradoError,
    _pagina_degradada,
    iterar_paginas_pdf,
)

# Nombres en inglés: los MISMOS objetos clase (``except`` vale con cualquiera de los dos).
IngestError = IngestaError
EncryptedPdfError = PdfCifradoError
SecurityError = SeguridadError

__all__ = ["IngestaError", "PdfCifradoError", "SeguridadError", "PaginaCruda",
           "LineaNativa", "PalabraNativa",
           "iterar_paginas", "iterar_paginas_pdf", "EXTENSIONES_IMAGEN",
           "CHARS_TEXTO_NATIVO", "DPI_IMAGEN_DEFECTO"]

_log = logging.getLogger("legereocr.ingesta")

EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".heic", ".heif"}
# Único formato de imagen que tratamos como documento multipágina real.
_EXTENSIONES_MULTIFRAME = {".tif", ".tiff"}
# Si la imagen no declara densidad en sus metadatos se asume escaneo típico.
DPI_IMAGEN_DEFECTO = 300


def _rechazar_imagen_con_extension_pdf(ruta: Path) -> None:
    """Un ``.pdf`` cuyo contenido es una imagen (p. ej. un JPG renombrado) se rechaza con el formato real."""
    try:
        with open(ruta, "rb") as archivo:
            cabecera = archivo.read(16)
    except OSError:
        return                       # la apertura del PDF informa el fallo de lectura
    formato = imagenes.formato_por_firma(cabecera)
    if formato is not None:
        raise IngestaError(f"'{ruta}' tiene extensión .pdf pero su contenido es una imagen {formato}: "
                           f"renómbrelo con su extensión real (.{formato.lower()})")


def iterar_paginas(ruta: str | Path, dpi: int = 0, paginas: slice | None = None,
                   password: str | None = None) -> Iterator[PaginaCruda]:
    """Itera las páginas de un documento (PDF o imagen suelta) como ``PaginaCruda``.

    - ``dpi=0``: adaptativo. En PDF apunta a un lado largo de 2000-3200 px (nunca
      por debajo de 150 DPI); en imágenes se usa el DPI de los metadatos o 300.
      ``dpi>0`` fija el render del PDF o declara la densidad ORIGINAL de la
      imagen. En imágenes, si el lado largo excede el tope de trabajo
      (``LEGERE_MAX_LADO_IMG``; por defecto 3200 px, 0 = sin tope) la imagen se
      reduce con INTER_AREA: ``escala_carga`` < 1.0 y ``dpi_efectivo`` describen
      la imagen reducida y ``ancho_pt``/``alto_pt`` conservan el tamaño físico
      original.
    - ``paginas``: slice sobre los índices 0-based. Una imagen suelta es 1
      página, salvo TIFF multipágina: cada frame es una página (los escáneres
      de archivo producen un frame por hoja; perderlos sería pérdida de datos).
    - ``password``: contraseña para PDFs cifrados (en imágenes se ignora).

    Archivo inexistente, extensión no soportada, dpi negativo o PDF corrupto
    lanzan ``IngestaError`` en esta llamada — un PDF cifrado sin contraseña
    válida lanza la subclase ``PdfCifradoError``; los fallos de render por
    página se lanzan al acceder a ``PaginaCruda.imagen`` (capturables página a
    página).
    """
    try:
        ruta = Path(ruta)
    except TypeError as exc:
        raise IngestaError(f"ruta inválida: se esperaba un str o Path y llegó {type(ruta).__name__}") from exc
    if dpi < 0:
        raise IngestaError(f"dpi inválido: {dpi} (0 = adaptativo, >0 = fijo)")
    if paginas is not None and not isinstance(paginas, slice):
        raise IngestaError(f"paginas debe ser un slice (p. ej. slice(0, 3)) o None, no {type(paginas).__name__}")
    if ruta.is_dir():
        raise IngestaError(f"'{ruta}' es una carpeta, no un archivo (pase un PDF o una imagen)")
    if not ruta.is_file():
        raise IngestaError(f"no existe el archivo '{ruta}'")
    # Primera barrera (barata): tamaño del archivo, antes de entregarlo a
    # cualquier parser en C (PDFium/Pillow/OpenCV) — entrada hostil.
    try:
        limites.verificar_bytes(ruta.stat().st_size, origen=f"archivo '{ruta}'")
    except OSError as exc:
        raise IngestaError(f"no se pudo consultar el tamaño de '{ruta}': {exc}") from exc
    extension = ruta.suffix.lower()
    if extension == ".pdf":
        _rechazar_imagen_con_extension_pdf(ruta)
        return iterar_paginas_pdf(ruta, dpi=dpi, paginas=paginas,
                                  password=password)
    if extension in EXTENSIONES_IMAGEN:
        return _iterar_imagen(ruta, dpi, paginas)
    soportadas = ", ".join(sorted(EXTENSIONES_IMAGEN))
    raise IngestaError(f"extensión no soportada: '{extension}' en '{ruta}' "
                       f"(se aceptan .pdf, {soportadas})")


def _iterar_imagen(ruta: Path, dpi: int, paginas: slice | None) -> Iterator[PaginaCruda]:
    """Imagen como documento: 1 página, o 1 por frame en TIFF multipágina.

    Cada frame se decodifica al llegar su turno (RAM plana: nunca hay más de
    un frame en memoria por esta función) y conserva un cargador propio para
    recargar tras ``liberar_imagen()``.

    Tope de MPx (espejo del render adaptativo de PDF): si el lado largo del
    frame excede ``imagenes.max_lado_trabajo()`` se reduce con INTER_AREA.
    ``escala_carga`` y ``dpi_efectivo`` (= DPI original · escala) describen la
    imagen de TRABAJO reducida — sobre ella vivirán las cajas —, mientras
    ``ancho_pt``/``alto_pt`` conservan el tamaño físico ORIGINAL (el PDF
    buscable mantiene así la página original). El cargador de recarga lleva la
    escala fijada: reproduce exactamente las mismas dimensiones.
    """
    n_frames = (imagenes.contar_frames(ruta)
                if ruta.suffix.lower() in _EXTENSIONES_MULTIFRAME else 1)
    # Tope de frames (entrada hostil): un TIFF que declara millones de frames se
    # rechaza por el conteo de cabeceras IFD, ANTES de iterar/decodificar.
    limites.verificar_paginas(n_frames, origen=f"imagen multipágina '{ruta}'")
    indices = range(n_frames)[paginas] if paginas is not None else range(n_frames)
    if limites.max_pixeles_doc() > 0:
        # Σ de las cabeceras de todos los frames, ANTES de decodificar el primero
        limites.verificar_pixeles_doc(imagenes.pixeles_declarados(ruta, indices),
                                      origen=f"imagen '{ruta}'")
    max_lado = imagenes.max_lado_trabajo()
    con_exif_camara = imagenes.tiene_exif_camara(ruta)
    for indice in indices:
        try:
            img, dpi_metadatos, truncada = imagenes.leer_frame_y_estado(ruta, indice)
        except IngestaError as exc:
            if n_frames <= 1:
                raise
            # un frame dañado de un TIFF multipágina es un error DE ESA página (como en PDF), no del documento
            _log.warning("'%s' frame %d ilegible: %s", ruta.name, indice, exc)
            yield _pagina_degradada(indice, exc)
            continue
        if truncada:
            _log.warning("'%s' frame %d: el JPEG está truncado; se lee la parte presente "
                         "(el resto queda en gris)", ruta.name, indice)
        if dpi > 0:
            dpi_original = dpi
        elif dpi_metadatos is not None:
            dpi_original = round(dpi_metadatos)
        else:
            dpi_original = DPI_IMAGEN_DEFECTO
        alto_px, ancho_px = img.shape[:2]      # ORIGINALES: fijan el tamaño en pt
        escala, dpi_efectivo = imagenes.escala_de_carga(
            max(alto_px, ancho_px), dpi_original, max_lado)
        if escala < 1.0:
            img = imagenes.reescalar(img, escala)
            cargador = functools.partial(imagenes.leer_frame_reescalado,
                                         ruta, indice, escala)
            _log.info("'%s' frame %d: %.1f MPx supera el tope de %d px de lado: "
                      "imagen de trabajo reducida a %.1f MPx (escala %.4f, "
                      "%d dpi de trabajo)", ruta.name, indice,
                      ancho_px * alto_px / 1e6, max_lado,
                      img.shape[0] * img.shape[1] / 1e6, escala, dpi_efectivo)
        else:
            cargador = functools.partial(imagenes.leer_frame, ruta, indice)
        yield PaginaCruda(
            indice=indice,
            texto_nativo=None,
            ancho_pt=ancho_px * 72.0 / dpi_original,
            alto_pt=alto_px * 72.0 / dpi_original,
            dpi_efectivo=dpi_efectivo,
            escala_carga=escala,
            exif_camara=con_exif_camara,
            imagen_truncada=truncada,
            _imagen=img,
            _cargador=cargador,
        )
