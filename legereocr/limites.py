"""Límites de recursos por documento de entrada (hardening de la ingesta).

El OCR es un SERVICIO EXPUESTO: en producción procesa documentos de TERCEROS,
es decir, entrada NO confiable abierta por parsers en C (PDFium, Pillow,
OpenCV) con historial de CVEs. Este módulo centraliza los topes que CONTIENEN
el daño de un documento hostil — antes de que reviente la RAM, cuelgue el
proceso o materialice millones de páginas — y los expone como helpers
reutilizables que lanzan una excepción tipada y clara.

Cada límite se lee de su variable de entorno (overrides de operación) con un
default razonable; un valor inválido NO cambia el comportamiento en silencio:
se ignora con ``warning`` y rige el default (misma política que
``LEGERE_MAX_LADO_IMG`` en ``ingesta.imagenes``). ``0`` desactiva el tope
(escotilla de escape explícita para procesar lotes propios sin restricción).

Límites y sus defaults
----------------------
==========================  =======================  ==============  ============================================
constante                   variable de entorno      default         qué contiene
==========================  =======================  ==============  ============================================
``MAX_PIXELES``             ``LEGERE_MAX_PIXELS``    150_000_000     bomba de descompresión: px DECODIFICADOS de
                                                                     una imagen/frame (un PNG/TIFF de 138 B puede
                                                                     declarar 60000×60000 = 3.6 Gpx → 10.8 GB en
                                                                     BGR → OOM). Se verifica con las dimensiones
                                                                     de la CABECERA, antes de decodificar.
``MAX_PAGINAS``             ``LEGERE_MAX_PAGINAS``   5000            PDF/TIFF que declara millones de páginas o
                                                                     frames: tope del número de páginas iteradas.
``MAX_PIXELES_PAGINA``      ``LEGERE_MAX_PIXELS_PAGINA`` 300_000_000   suma de px DECLARADOS de los objetos imagen de
                                                                     UNA página PDF. pdfium decodifica y cachea cada
                                                                     imagen al renderizar: N imágenes medianas
                                                                     (4000x4000, ~15 MB c/u) llevaron el proceso a
                                                                     5.4 GB con 300 imágenes en 4.7 MB de archivo.
                                                                     Se lee de los metadatos, sin decodificar.
``MAX_LADO_TRABAJO``        ``LEGERE_MAX_LADO_IMG``  3200            tope del lado largo de la imagen de TRABAJO
                                                                     (no de seguridad: rendimiento — la imagen se
                                                                     REDUCE, no se rechaza). Definido y aplicado
                                                                     en ``ingesta.imagenes``; se documenta aquí
                                                                     para tener el mapa de topes en un solo sitio.
``MAX_CHARS_PAGINA``        ``LEGERE_MAX_CHARS_PAGINA`` 200_000      caracteres de la capa de texto de UNA página
                                                                     PDF (``count_chars`` de pdfium, ANTES de
                                                                     extraer): 1 M de caracteres en 11 KiB costaban
                                                                     5 s y 0.4 GB por página en el recorrido por
                                                                     carácter. La página se rechaza (diferido).
``MAX_BYTES``               ``LEGERE_MAX_BYTES``     536_870_912     tamaño máximo del archivo de entrada en disco
                                                                     (512 MiB): un único helper barato antes de
                                                                     entregar el archivo a cualquier parser en C.
``MAX_CONTENIDO_PAGINA``    ``LEGERE_MAX_CONTENIDO_PAGINA`` 32 MiB     TRABAJO del contenido de UNA página PDF: bytes
                                                                     DESCOMPRIMIDOS de sus flujos, cada invocación
                                                                     de formulario con su trabajo y un costo fijo,
                                                                     y los flujos auxiliares (Type3, patrones,
                                                                     máscaras, anotaciones). pdfium lo analiza al
                                                                     ABRIR la página (~1 s por MB): un PDF de 1.3 KB
                                                                     declaraba 240 MB. Se mide con QPDF antes de
                                                                     abrirla (``ingesta.presupuesto``). Máximo real
                                                                     medido: 535 KB en 5111 páginas.
``MAX_RAZON_CONTENIDO``     ``LEGERE_MAX_RAZON_CONTENIDO`` 100          trabajo ACUMULADO del documento / bytes del
                                                                     archivo (piso: el tope de una página). Miles de
                                                                     páginas que comparten un flujo no multiplican
                                                                     el costo. Máximo real medido: 6.2.
``MAX_ESTRUCTURA``          ``LEGERE_MAX_ESTRUCTURA`` 64 MiB        Σ inflado de /ObjStm y /XRef de un PDF, medido ANTES
                                                                     de abrirlo (``ingesta.estructura``). Máximo real
                                                                     medido: 1.22 MB en 93 PDF.
``MAX_PIXELES_DOC``         ``LEGERE_MAX_PIXELS_DOC`` 0 (apagado)   Σ px de TODAS las páginas del documento según
                                                                     las cabeceras (frames de TIFF; en PDF, el
                                                                     render de cada página, cota superior), ANTES
                                                                     de decodificar. Apagado: un TIFF hostil de
                                                                     60 frames de 36 Mpx (2.2 Gpx) suma menos que
                                                                     5000 páginas A4 legítimas a 300 DPI (43 Gpx);
                                                                     ningún valor separa los dos. El control real
                                                                     es el tiempo (``MAX_SEGUNDOS``).
``MAX_SEGUNDOS``            ``LEGERE_MAX_SEGUNDOS``  0 (apagado)     presupuesto de reloj por documento: vencido, no
                                                                     se procesan más páginas y el resultado sale
                                                                     PARCIAL con ``TiempoAgotadoError`` anotado
                                                                     (``PresupuestoTiempo``). Apagado en la
                                                                     librería; el servicio lo enciende (80 % de su
                                                                     plazo) para devolver algo antes de matar.
==========================  =======================  ==============  ============================================

``MAX_PIXELES`` por defecto (150 Mpx) está MUY por encima del techo de trabajo
real del pipeline (una A4 a 300 DPI ≈ 8.7 Mpx; ``MAX_LADO_TRABAJO`` ya recorta
a ~10 Mpx de trabajo) con holgura amplia para escaneos legítimos de gran
formato, y por debajo del guardia interno de Pillow
(``2·MAX_IMAGE_PIXELS`` ≈ 179 Mpx). Quedar por DEBAJO de Pillow es deliberado:
así NUESTRO guardia es la autoridad y el comportamiento es determinista (Pillow
solo AVISA — sin fallar — entre ``MAX_IMAGE_PIXELS`` y el doble, y ese aviso se
puede tragar). A diferencia del de Pillow, este guardia cubre TAMBIÉN el camino
de OpenCV (``cv2.imdecode``), que no tiene protección propia alguna. En la
banda 150–179 Mpx rechaza nuestro tope; por encima, si Pillow lanza primero su
``DecompressionBombError`` al abrir, se traduce a ``SeguridadError`` para que el
rechazo sea uniforme.

El render de una página PDF también respeta ``MAX_PIXELES`` (MediaBox × zoom,
calculado ANTES de que pdfium asigne el bitmap): a DPI adaptativo el zoom se
reduce hasta caber; a DPI fijo, la página que lo excede se rechaza con
``SeguridadError`` (por página, diferido a ``.imagen``). Ver ``ingesta.pdf``.
"""

from __future__ import annotations

import contextvars
import logging
import os
import sys
import threading
import time
import warnings
from contextlib import contextmanager

from PIL import Image

from .ingesta.pdf import IngestaError

def _abrir_imagen(fuente):
    """``Image.open`` sin el aviso de Pillow entre MAX_IMAGE_PIXELS y el doble.

    El tope de Legere es la autoridad y rechaza lo excesivo, así que ese aviso sobre una imagen ACEPTADA es ruido.
    El filtro vale solo durante la apertura: no toca los filtros globales del proceso de quien importa Legere.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Image size .* exceeds limit of",
                                category=Image.DecompressionBombWarning)
        return Image.open(fuente)


_log = logging.getLogger("legereocr.limites")

__all__ = [
    "SeguridadError",
    "VAR_MAX_PIXELES", "VAR_MAX_PAGINAS", "VAR_MAX_BYTES", "VAR_MAX_LADO",
    "VAR_MAX_PIXELES_PAGINA", "VAR_MAX_CHARS_PAGINA",
    "VAR_MAX_CONTENIDO_PAGINA", "VAR_MAX_RAZON_CONTENIDO",
    "MAX_CONTENIDO_PAGINA_DEFECTO", "MAX_RAZON_CONTENIDO_DEFECTO",
    "max_contenido_pagina", "max_razon_contenido", "tope_contenido_documento",
    "VAR_MAX_ESTRUCTURA", "MAX_ESTRUCTURA_DEFECTO", "max_estructura",
    "verificar_contenido_pagina", "verificar_contenido_documento",
    "MAX_PIXELES_DEFECTO", "MAX_PAGINAS_DEFECTO", "MAX_BYTES_DEFECTO",
    "MAX_PIXELES_PAGINA_DEFECTO", "MAX_CHARS_PAGINA_DEFECTO",
    "max_pixeles", "max_paginas", "max_bytes", "max_pixeles_pagina", "max_chars_pagina",
    "verificar_pixeles", "verificar_paginas", "verificar_bytes",
    "verificar_pixeles_pagina", "verificar_chars_pagina",
    "VAR_MAX_PIXELES_DOC", "MAX_PIXELES_DOC_DEFECTO", "max_pixeles_doc", "verificar_pixeles_doc",
    "VAR_MAX_SEGUNDOS", "MAX_SEGUNDOS_DEFECTO", "max_segundos", "TiempoAgotadoError",
    "PresupuestoTiempo", "CorteTrabajo", "corte_trabajo", "con_corte",
]


class SeguridadError(IngestaError):
    """Un documento de entrada supera un límite de recursos (entrada hostil).

    Subclase de ``IngestaError`` (igual que ``PdfCifradoError``): quien ya
    captura el genérico de ingesta sigue funcionando, pero un rechazo por
    límite de seguridad es distinguible programáticamente de un archivo
    meramente corrupto o ilegible. Se lanza ANTES de comprometer el recurso
    (RAM, número de páginas), no como reacción a un OOM ya ocurrido.
    """


class MemoriaInsuficienteError(SeguridadError, MemoryError):
    """La página no cabe en lo que queda bajo un tope de memoria que mata (cgroup).

    Es ``SeguridadError``, porque se lanza antes de comprometer el recurso, y ``MemoryError``, porque eso es lo que pasa:
    el servicio responde su ``memoria`` de siempre."""


class TiempoAgotadoError(SeguridadError):
    """El documento agotó su presupuesto de tiempo (``LEGERE_MAX_SEGUNDOS``).

    No se lanza: se ANOTA en el resultado parcial (``diagnostico["error"]`` de la página
    marca y del documento, más ``diagnostico["tiempo_agotado"]``). Ver ``PresupuestoTiempo``.
    """


# Nombres de las variables de entorno (referenciables desde tests/CLI).
VAR_MAX_PIXELES = "LEGERE_MAX_PIXELS"
VAR_MAX_PAGINAS = "LEGERE_MAX_PAGINAS"
VAR_MAX_BYTES = "LEGERE_MAX_BYTES"
VAR_MAX_PIXELES_PAGINA = "LEGERE_MAX_PIXELS_PAGINA"
VAR_MAX_CHARS_PAGINA = "LEGERE_MAX_CHARS_PAGINA"
VAR_MAX_CONTENIDO_PAGINA = "LEGERE_MAX_CONTENIDO_PAGINA"
VAR_MAX_RAZON_CONTENIDO = "LEGERE_MAX_RAZON_CONTENIDO"
VAR_MAX_ESTRUCTURA = "LEGERE_MAX_ESTRUCTURA"
VAR_MAX_PIXELES_DOC = "LEGERE_MAX_PIXELS_DOC"
VAR_MAX_SEGUNDOS = "LEGERE_MAX_SEGUNDOS"
# El tope del lado de TRABAJO es de rendimiento y vive en ingesta.imagenes; su
# nombre se reexporta aquí solo para tener el mapa de topes completo.
VAR_MAX_LADO = "LEGERE_MAX_LADO_IMG"

# Defaults (ver tabla del docstring del módulo).
MAX_PIXELES_DEFECTO = 150_000_000     # px decodificados por imagen/frame
MAX_PAGINAS_DEFECTO = 5000            # páginas/frames por documento
MAX_BYTES_DEFECTO = 512 * 1024 * 1024  # 512 MiB por archivo de entrada
MAX_PIXELES_PAGINA_DEFECTO = 300_000_000  # Σ px declarados de las imágenes de una página PDF
MAX_CHARS_PAGINA_DEFECTO = 200_000    # caracteres de la capa de texto de una página PDF
MAX_CONTENIDO_PAGINA_DEFECTO = 32 * 1024 * 1024  # trabajo del contenido de una página PDF (bytes)
MAX_RAZON_CONTENIDO_DEFECTO = 100     # trabajo acumulado del documento / bytes del archivo
MAX_ESTRUCTURA_DEFECTO = 64 * 1024 * 1024  # Σ inflado de /ObjStm y /XRef de un PDF (bytes)
MAX_PIXELES_DOC_DEFECTO = 0           # Σ px declarados de todas las páginas: apagado (ver la tabla)
MAX_SEGUNDOS_DEFECTO = 0              # reloj por documento: apagado en la librería
# una página del motor nativo en vuelo al vencer el presupuesto tiene esta fracción más para terminar; luego su
# llamada se corta (cooperativo, sin matar el proceso). En el servicio (presupuesto = 80 % del plazo) el corte cae al
# 88 % y el plazo duro de la cola, que mata el proceso, queda de respaldo.
GRACIA_CORTE_NATIVO = 0.1


def _entero_no_negativo(var: str, defecto: int) -> int:
    """Lee ``var`` como entero >= 0 (0 = sin tope); default ante ausencia/errata.

    Una variable ausente o vacía rige el default. Un valor no entero o negativo
    se IGNORA con warning y rige el default: una errata de operación jamás debe
    desactivar un límite de seguridad en silencio (subir un tope con 0 sí es
    una elección explícita y se respeta).
    """
    crudo = os.environ.get(var)
    if crudo is None or not crudo.strip():
        return defecto
    try:
        valor = int(crudo)
        if valor < 0:
            raise ValueError("debe ser >= 0 (0 = sin tope)")
    except ValueError as exc:
        _log.warning("%s=%r ignorada (%s): rige el tope por defecto de %d",
                     var, crudo, exc, defecto)
        return defecto
    if valor == 0 and defecto != 0 and var not in _AVISADOS_SIN_TOPE:
        # Como LEGERE_VERIFICAR_MODELOS=0: apagar una defensa nunca pasa en silencio.
        _AVISADOS_SIN_TOPE.add(var)
        _log.warning("%s=0: tope de seguridad DESACTIVADO (la entrada no tiene límite); "
                     "úselo solo con documentos confiables", var)
    return valor


_AVISADOS_SIN_TOPE: set[str] = set()


def max_pixeles() -> int:
    """Tope de px decodificados por imagen/frame (``LEGERE_MAX_PIXELS``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_PIXELES, MAX_PIXELES_DEFECTO)


def max_paginas() -> int:
    """Tope de páginas/frames por documento (``LEGERE_MAX_PAGINAS``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_PAGINAS, MAX_PAGINAS_DEFECTO)


def max_bytes() -> int:
    """Tamaño máximo del archivo de entrada en bytes (``LEGERE_MAX_BYTES``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_BYTES, MAX_BYTES_DEFECTO)


def max_pixeles_pagina() -> int:
    """Tope de la suma de px de las imágenes de una página PDF (``LEGERE_MAX_PIXELS_PAGINA``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_PIXELES_PAGINA, MAX_PIXELES_PAGINA_DEFECTO)


def max_chars_pagina() -> int:
    """Tope de caracteres de la capa de texto de una página PDF (``LEGERE_MAX_CHARS_PAGINA``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_CHARS_PAGINA, MAX_CHARS_PAGINA_DEFECTO)


def max_contenido_pagina() -> int:
    """Tope del trabajo del contenido de una página PDF (``LEGERE_MAX_CONTENIDO_PAGINA``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_CONTENIDO_PAGINA, MAX_CONTENIDO_PAGINA_DEFECTO)


def max_estructura() -> int:
    """Tope de la suma inflada de los flujos /ObjStm y /XRef de un PDF (``LEGERE_MAX_ESTRUCTURA``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_ESTRUCTURA, MAX_ESTRUCTURA_DEFECTO)


def max_razon_contenido() -> int:
    """Trabajo acumulado del documento por byte del archivo (``LEGERE_MAX_RAZON_CONTENIDO``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_RAZON_CONTENIDO, MAX_RAZON_CONTENIDO_DEFECTO)


def max_pixeles_doc() -> int:
    """Tope de la suma de px declarados de todas las páginas (``LEGERE_MAX_PIXELS_DOC``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_PIXELES_DOC, MAX_PIXELES_DOC_DEFECTO)


def max_segundos() -> int:
    """Presupuesto de reloj por documento en segundos (``LEGERE_MAX_SEGUNDOS``; 0 = sin tope)."""
    return _entero_no_negativo(VAR_MAX_SEGUNDOS, MAX_SEGUNDOS_DEFECTO)


def tope_contenido_documento(bytes_archivo: int) -> int:
    """Trabajo máximo del documento entero: razón × bytes, nunca menos que una página (0 = sin tope)."""
    razon, pagina = max_razon_contenido(), max_contenido_pagina()
    if razon <= 0 or pagina <= 0:
        return 0
    return max(pagina, razon * max(0, bytes_archivo))


def verificar_contenido_pagina(trabajo: int, *, origen: str = "página PDF",
                               tope: int | None = None) -> None:
    """Rechaza una página cuyo contenido cuesta más que el tope (bomba de CPU o de RAM).

    ``trabajo`` es la medida de ``ingesta.presupuesto`` (bytes descomprimidos con las
    invocaciones de formularios expandidas), tomada ANTES de que pdfium abra la página.
    """
    limite = max_contenido_pagina() if tope is None else tope
    if limite <= 0 or trabajo <= limite:
        return
    raise SeguridadError(
        f"{origen}: su contenido descomprimido (con los formularios que invoca) pasa del tope de "
        f"{limite} bytes ({VAR_MAX_CONTENIDO_PAGINA}); posible bomba de descompresión. Subir el "
        "tope con la variable de entorno si el documento es legítimo (0 = sin tope).")


def verificar_contenido_documento(acumulado: int, bytes_archivo: int, *,
                                  origen: str = "documento PDF") -> None:
    """Rechaza la página que lleva el trabajo acumulado del documento sobre su presupuesto."""
    limite = tope_contenido_documento(bytes_archivo)
    if limite <= 0 or acumulado <= limite:
        return
    raise SeguridadError(
        f"{origen}: el contenido acumulado del documento ({acumulado} bytes) pasa de "
        f"{max_razon_contenido()} veces el tamaño del archivo ({VAR_MAX_RAZON_CONTENIDO}); "
        "posible bomba de descompresión (0 = sin tope).")


def verificar_pixeles(ancho: int, alto: int, *, origen: str = "imagen",
                      tope: int | None = None) -> None:
    """Rechaza una imagen cuyo nº de px DECODIFICADOS superaría el tope (bomba).

    ``ancho``/``alto`` deben venir de la CABECERA (sin decodificar píxeles): el
    objetivo es rechazar ANTES de que el decodificador asigne la matriz. Lanza
    ``SeguridadError`` si ``ancho·alto`` supera ``max_pixeles()`` (o ``tope``
    explícito). Dimensiones <= 0 o un tope 0 (sin límite) no rechazan nunca.
    ``origen`` identifica el documento en el mensaje (ruta, "frame N de …").
    """
    limite = max_pixeles() if tope is None else tope
    if limite <= 0 or ancho <= 0 or alto <= 0:
        return
    pixeles = ancho * alto
    if pixeles > limite:
        raise SeguridadError(
            f"{origen}: {ancho}x{alto} = {pixeles} px supera el tope de "
            f"{limite} px ({VAR_MAX_PIXELES}); posible bomba de descompresión. "
            "Subir el tope con la variable de entorno si la imagen es legítima "
            f"(0 = sin tope).")


def verificar_memoria(necesita: int, *, origen: str = "imagen") -> None:
    """Rechaza decodificar o renderizar lo que no cabe bajo un tope que mata (cgroup, ``MemoriaInsuficienteError``).

    Allí la reserva no falla: el núcleo mata el proceso, y la admisión del motor llega tarde, con la imagen ya en memoria.
    Mide lo que queda ahora, no un tope fijo como ``LEGERE_MAX_PIXELS``: si sobra memoria, nada cambia. Sin cgroup
    (Windows, ``RLIMIT_AS``, sin tope) no hace nada: ahí la reserva que no cabe falla y se atrapa."""
    if sys.platform == "win32":
        return
    from legereocr.motores.pagina_nativa import FRACCION_TOPE, TOPES_QUE_MATAN, topes_memoria_proceso

    for tipo, tope, medir in topes_memoria_proceso():
        previsto = medir() + necesita
        if tipo in TOPES_QUE_MATAN and previsto > FRACCION_TOPE * tope:
            raise MemoriaInsuficienteError(
                f"{origen}: sin memoria: pediría unos {necesita >> 20} MiB y el proceso quedaría en {previsto >> 20} de "
                f"{tope >> 20} MiB de su tope ({tipo})")


def verificar_paginas(n_paginas: int, *, origen: str = "documento",
                      tope: int | None = None) -> None:
    """Rechaza un documento que declara más páginas/frames que el tope.

    Lanza ``SeguridadError`` si ``n_paginas`` supera ``max_paginas()`` (o
    ``tope`` explícito). Un tope 0 desactiva el límite. Pensado para llamarse
    con el conteo barato de cabeceras (``len(doc)`` de pdfium, ``n_frames`` de
    TIFF) ANTES de iterar — la ingesta sigue siendo perezosa, pero ni siquiera
    se entra al bucle de millones de páginas.
    """
    limite = max_paginas() if tope is None else tope
    if limite <= 0:
        return
    if n_paginas > limite:
        raise SeguridadError(
            f"{origen}: declara {n_paginas} páginas/frames, supera el tope de "
            f"{limite} ({VAR_MAX_PAGINAS}). Subir el tope con la variable de "
            "entorno si el documento es legítimo (0 = sin tope).")


def verificar_bytes(n_bytes: int, *, origen: str = "archivo",
                    tope: int | None = None) -> None:
    """Rechaza un archivo de entrada más grande que el tope de bytes.

    Lanza ``SeguridadError`` si ``n_bytes`` supera ``max_bytes()`` (o ``tope``
    explícito). Un tope 0 desactiva el límite. Es la primera barrera, barata,
    antes de entregar el archivo a cualquier parser en C.
    """
    limite = max_bytes() if tope is None else tope
    if limite <= 0:
        return
    if n_bytes > limite:
        raise SeguridadError(
            f"{origen}: {n_bytes} bytes supera el tope de {limite} "
            f"({VAR_MAX_BYTES}). Subir el tope con la variable de entorno si "
            "el archivo es legítimo (0 = sin tope).")


def verificar_pixeles_pagina(pixeles: int, *, origen: str = "página PDF",
                             tope: int | None = None) -> None:
    """Rechaza una página PDF cuyas imágenes embebidas suman más px que el tope.

    ``pixeles`` es la suma de ``ancho·alto`` DECLARADOS en los metadatos de cada
    objeto imagen (sin decodificar). Cubre la imagen única gigante (declarada o
    en flate) y el enjambre de imágenes medianas que pdfium decodifica y cachea
    una a una. Lanza ``SeguridadError``; un tope 0 desactiva el límite.
    """
    limite = max_pixeles_pagina() if tope is None else tope
    if limite <= 0 or pixeles <= limite:
        return
    raise SeguridadError(
        f"{origen}: las imágenes embebidas suman {pixeles} px, supera el tope de "
        f"{limite} px por página ({VAR_MAX_PIXELES_PAGINA}); posible bomba de "
        "descompresión. Subir el tope con la variable de entorno si el "
        "documento es legítimo (0 = sin tope).")


def verificar_chars_pagina(n_chars: int, *, origen: str = "página PDF",
                           tope: int | None = None) -> None:
    """Rechaza una página PDF cuya capa de texto declara más caracteres que el tope.

    ``n_chars`` es el ``count_chars`` de pdfium, barato frente al recorrido por
    carácter (cajas, tuplas por carácter) que se ahorra. Lanza ``SeguridadError``;
    un tope 0 desactiva el límite.
    """
    limite = max_chars_pagina() if tope is None else tope
    if limite <= 0 or n_chars <= limite:
        return
    raise SeguridadError(
        f"{origen}: la capa de texto tiene {n_chars} caracteres, supera el tope de "
        f"{limite} por página ({VAR_MAX_CHARS_PAGINA}); posible PDF hostil. Subir "
        "el tope con la variable de entorno si el documento es legítimo (0 = sin tope).")


def verificar_pixeles_doc(pixeles: int, *, origen: str = "documento",
                          tope: int | None = None) -> None:
    """Rechaza un documento cuyas páginas suman, según sus cabeceras, más px que el tope.

    ``pixeles`` se suma ANTES de decodificar (frames de un TIFF, render previsto de cada
    página de un PDF). Lanza ``SeguridadError``; un tope 0 (el default) desactiva el límite.
    """
    limite = max_pixeles_doc() if tope is None else tope
    if limite <= 0 or pixeles <= limite:
        return
    raise SeguridadError(
        f"{origen}: sus páginas suman {pixeles} px según las cabeceras, supera el tope de "
        f"{limite} px por documento ({VAR_MAX_PIXELES_DOC}). Subir el tope con la variable "
        "de entorno si el documento es legítimo (0 = sin tope).")


class CorteTrabajo:
    """Cancelación cooperativa de UN trabajo: la pide otro hilo y la miran las páginas.

    El servicio crea uno por trabajo en el proceso trabajador y lo fija con ``con_corte`` mientras corre. Cancelado,
    el presupuesto del documento deja de entregar páginas (``PresupuestoTiempo.filtrar``), una página que aún no
    llamó al motor nativo no lo llama y las llamadas nativas en vuelo de ESTE trabajo terminan en su siguiente
    renglón: cada una registra aquí su ``tesela.Cancelacion`` (``registrar``/``soltar``). Uno por trabajo, nunca de la
    instancia ``Legere`` ni del proceso: un aviso tardío solo puede tocar el objeto de un trabajo que ya terminó.
    """

    def __init__(self) -> None:
        self._candado = threading.Lock()
        self._cancelado = False
        self._vivas: set = set()

    @property
    def cancelado(self) -> bool:
        return self._cancelado

    def cancelar(self) -> None:
        """Idempotente; se puede llamar desde cualquier hilo."""
        with self._candado:
            if self._cancelado:
                return
            self._cancelado = True
            vivas = list(self._vivas)
        for cancelacion in vivas:
            _levantar(cancelacion)

    def registrar(self, cancelacion) -> None:
        """La ``Cancelacion`` de una llamada que va a empezar; si el trabajo ya se canceló, se levanta en el acto."""
        with self._candado:
            if not self._cancelado:
                self._vivas.add(cancelacion)
                return
        _levantar(cancelacion)

    def soltar(self, cancelacion) -> None:
        with self._candado:
            self._vivas.discard(cancelacion)


def _levantar(cancelacion) -> None:
    try:
        cancelacion.cancelar()
    except Exception as exc:              # una extensión rota no tumba al que cancela
        _log.warning("no se pudo cancelar una llamada nativa: %s", type(exc).__name__)


_CORTE_TRABAJO: contextvars.ContextVar[CorteTrabajo | None] = contextvars.ContextVar(
    "legere_corte_trabajo", default=None)


def corte_trabajo() -> CorteTrabajo | None:
    """El ``CorteTrabajo`` del trabajo en curso en este contexto (None fuera del servicio)."""
    return _CORTE_TRABAJO.get()


@contextmanager
def con_corte(corte: CorteTrabajo | None):
    """Fija ``corte`` para los documentos que se abran dentro (lo lee ``PresupuestoTiempo`` al crearse)."""
    ficha = _CORTE_TRABAJO.set(corte)
    try:
        yield corte
    finally:
        _CORTE_TRABAJO.reset(ficha)


class PresupuestoTiempo:
    """Reloj de UN documento: vencido, la fuente deja de entregar páginas nuevas.

    ``filtrar(crudas)`` envuelve el iterador de páginas de la ingesta. Antes de entregar
    cada página mira el reloj; vencido, anota la primera página no procesada (``omitida``)
    y termina. Lo que ya estaba en vuelo en el pool termina normal: el exceso sobre el
    presupuesto es, a lo sumo, el de esas páginas. Solo se pide la página siguiente para
    saber si quedaba alguna (un documento que acaba justo al vencer NO sale parcial).

    El estado es de la llamada (un objeto por documento, nunca de la instancia ``Legere``)
    y solo lo toca el hilo que consume el pool: sin carreras entre documentos concurrentes.
    Con el presupuesto apagado (0, el default) y sin ``CorteTrabajo`` en el contexto, ``filtrar`` devuelve la fuente
    tal cual. Con un corte (el del trabajo del servicio), cancelarlo corta igual que vencer el reloj.
    """

    def __init__(self, segundos: int | None = None, *, reloj=time.monotonic, corte: CorteTrabajo | None = None):
        self.segundos = max_segundos() if segundos is None else max(0, int(segundos))
        self.corte = corte_trabajo() if corte is None else corte
        self._reloj = reloj
        self._inicio = reloj()
        self.omitida: int | None = None
        self.entregadas = 0
        self._transcurrido = 0.0

    @property
    def activo(self) -> bool:
        return self.segundos > 0 or self.corte is not None

    @property
    def cancelado(self) -> bool:
        return self.corte is not None and self.corte.cancelado

    @property
    def agotado(self) -> bool:
        return self.omitida is not None

    def transcurrido(self) -> float:
        return self._reloj() - self._inicio

    def restante_corte(self) -> float | None:
        """Segundos hasta el corte de una llamada nativa en vuelo: el presupuesto más su gracia
        (``GRACIA_CORTE_NATIVO``). None con el presupuesto apagado. Solo lee campos fijos: sirve desde los hilos del
        pool (el resto del objeto es del hilo que consume). 0 con el trabajo cancelado."""
        if self.cancelado:
            return 0.0
        if self.segundos <= 0:
            return None
        return self.segundos * (1.0 + GRACIA_CORTE_NATIVO) - self.transcurrido()

    def filtrar(self, crudas):
        """``crudas`` tal cual si el presupuesto está apagado; si no, el generador que corta."""
        if not self.activo:
            return crudas
        return self._filtrar(crudas)

    def _filtrar(self, crudas):
        for cruda in crudas:
            transcurrido = self.transcurrido()
            cancelado = self.cancelado
            if cancelado or 0 < self.segundos < transcurrido:
                self.omitida = getattr(cruda, "indice", self.entregadas)
                self._transcurrido = transcurrido
                if cancelado:
                    _log.info("trabajo cancelado tras %.1f s y %d páginas: no se procesa desde la página %d",
                              transcurrido, self.entregadas, self.omitida)
                else:
                    _log.warning("presupuesto de %d s agotado tras %.1f s y %d páginas: resultado "
                                 "parcial desde la página %d (%s)", self.segundos, transcurrido,
                                 self.entregadas, self.omitida, VAR_MAX_SEGUNDOS)
                del cruda                       # la sobrante no se procesa
                _cerrar_fuente(crudas)          # el archivo no queda abierto hasta el gc
                return
            self.entregadas += 1
            yield cruda

    def error(self) -> TiempoAgotadoError:
        if self.cancelado:
            return TiempoAgotadoError(f"trabajo cancelado tras {self.entregadas} páginas: sin procesar desde la "
                                      f"página {self.omitida}")
        return TiempoAgotadoError(
            f"el documento agotó su presupuesto de {self.segundos} s ({VAR_MAX_SEGUNDOS}) tras "
            f"{self.entregadas} páginas: resultado parcial, sin procesar desde la página {self.omitida}")

    def diagnostico(self) -> dict:
        datos = {"limite_s": self.segundos, "transcurrido_s": round(self._transcurrido, 3),
                 "paginas_procesadas": self.entregadas, "primera_omitida": self.omitida}
        if self.cancelado:
            datos["cancelado"] = True
        return datos


def _cerrar_fuente(fuente) -> None:
    """Cierra en el acto la fuente de páginas (si es un generador), en el hilo que la consume."""
    cerrar = getattr(fuente, "close", None)
    if cerrar is None:
        return
    try:
        cerrar()
    except Exception as exc:              # nunca enmascarar el corte
        _log.warning("cierre de la fuente de páginas tras el presupuesto: %s", exc)
