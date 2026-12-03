"""Lectura de PDF con pypdfium2: render adaptativo por página y capa de texto nativa.

Define el vocabulario de la ingesta (``PaginaCruda``, ``IngestaError``,
``PdfCifradoError``) y el iterador de páginas de PDF. Las páginas con capa de
texto útil salen con ``texto_nativo`` lleno e imagen perezosa (solo se
renderiza si alguien la pide); las páginas escaneadas salen con la imagen ya
renderizada en BGR.

Una página irrenderizable NO corta la iteración: el error se difiere y se lanza
como ``IngestaError`` al acceder a ``.imagen``, de modo que el pipeline pueda
capturarlo página a página y seguir con las demás.

PDFs cifrados (cotidianos en certificados bancarios y nóminas): ``password``
abre los protegidos con contraseña de usuario. Sin ella (o con una incorrecta)
se lanza ``PdfCifradoError`` — subclase de ``IngestaError`` distinguible
programáticamente de un PDF corrupto, vía el ``err_code`` de pdfium
(``FPDF_ERR_PASSWORD``), no parseando mensajes en inglés.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import importlib
import itertools
import logging
import math
import os
import re
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from legereocr import _entorno, blanco
from legereocr._bidi import RANGO_BIDI, contar_bidi

_log = logging.getLogger(__name__)


class _Perezoso:
    """Módulo que se importa la primera vez que se le pide un atributo.

    ``pypdfium2`` cuesta ~160 ms de import y solo hace falta al abrir un PDF:
    leer una imagen suelta o solo ``import legereocr`` no lo paga. Las anotaciones
    son cadenas (``from __future__ import annotations``), así que no lo disparan.
    """

    def __init__(self, nombre: str):
        self._nombre = nombre

    def __getattr__(self, atributo: str):
        modulo = importlib.import_module(self._nombre)
        return getattr(modulo, atributo)


pdfium = _Perezoso("pypdfium2")
pdfium_c = _Perezoso("pypdfium2.raw")

# Umbral del contrato: una capa de texto con más de esto se considera útil.
CHARS_TEXTO_NATIVO = 50
# Render adaptativo (dpi=0): lado largo objetivo y límites duros de DPI.
LADO_LARGO_OBJETIVO_PX = 3200
DPI_MAX = 300
DPI_MIN = 150
# Tope absoluto de píxeles del lado largo: protege de páginas gigantes (planos)
# donde el piso de 150 DPI produciría bitmaps de GB.
LADO_ABSOLUTO_MAX_PX = 10_000
# Página híbrida (escaneo con texto encima) → OCR. Ver ``_hibrida_por_imagen``: la suma de las
# imágenes ha de llegar a esta fracción Y debe haber una componente grande (unión de cajas de
# al menos MIN_COMPONENTE de la página) con tinta que la capa de texto no explique. Logos, sellos
# y firmas sueltos, y los membretes o marcas de agua de fondo, dejan la página nativa.
FRACCION_HIBRIDA = 0.30
MIN_COMPONENTE = 0.10
REJILLA_IMAGEN = 100              # celdas por lado (cada una ~1 % del lado)

# pdfium NO es thread-safe (estado global de la librería C): todas las llamadas
# se serializan con este candado, incluso sobre documentos distintos. Reentrante
# por defensa: ningún documento queda abierto entre páginas (ver
# ``_generar_paginas``), pero un finalizador que el gc corra con el candado
# tomado por este hilo no debe poder colgarlo.
_BLOQUEO_PDFIUM = threading.RLock()


class IngestaError(Exception):
    """Fallo de ingesta: archivo ilegible, PDF corrupto o página irrenderizable."""


class PdfCifradoError(IngestaError):
    """El PDF está cifrado: falta la contraseña o la dada es incorrecta.

    Subclase de ``IngestaError`` para no romper a quien ya captura el genérico,
    pero distinguible: un PDF cifrado NO está corrupto — se abre pasando
    ``password=`` a ``iterar_paginas``/``Legere.analizar``.
    """


@dataclass(eq=False)
class PaginaCruda:
    """Página tal como sale de la ingesta, antes de cualquier corrección.

    ``imagen`` es perezosa: si la página trae texto nativo no se renderiza nada
    hasta que alguien la pida. El cargador es autocontenido (reabre el documento
    por ruta), así que la página sobrevive al cierre del iterador y puede
    recargarse tras ``liberar_imagen()``.
    """

    indice: int                       # 0-based, absoluto dentro del documento
    texto_nativo: str | None          # lleno solo si la capa de texto es útil
    ancho_pt: float                   # tamaño visual en puntos (con /Rotate aplicado)
    alto_pt: float
    dpi_efectivo: int                 # DPI con el que se renderiza (o se renderizaría)
    # Reducción aplicada al cargar una imagen suelta que excedía el tope de
    # trabajo (<1.0 solo en ese caso). dpi_efectivo ya la incorpora (DPI de
    # trabajo = DPI original · escala_carga); ancho_pt/alto_pt conservan el
    # tamaño físico ORIGINAL. En PDF es siempre 1.0.
    escala_carga: float = 1.0
    # Geometría MEDIDA de la capa de texto nativa (solo páginas nativas y solo
    # si la extracción de cajas funcionó): líneas con palabras y cajas en pt
    # VISUALES (origen arriba-izquierda, /Rotate aplicado — el mismo marco que
    # el render). None = sin geometría (comportamiento clásico: texto plano).
    lineas_nativas: list | None = None
    # La imagen suelta trae metadatos de cámara (Make/Model/exposición): refuerza la
    # detección de «foto de celular» en pre.diagnosticar. Siempre False en PDF.
    exif_camara: bool = False
    # Caracteres de la capa nativa descartados por invisibles (modo de render
    # 3/7) o diminutos (< 1 pt); 0 si no hubo o con LEGERE_TEXTO_OCULTO=1.
    texto_oculto: int = 0
    # Controles bidi (U+202A-202E, U+2066-2069) quitados de la capa nativa usada; 0 si no hubo.
    bidi_descartados: int = 0
    # El archivo de imagen venía truncado: se decodificó lo que había (el resto, gris).
    imagen_truncada: bool = False
    # La página PDF no tiene objetos de dibujo ni anotaciones (``FPDFPage_CountObjects`` = 0): sale en blanco sin
    # renderizar. Solo se fija con el camino rápido de páginas en blanco activo (``LEGERE_BLANCO``).
    # El valor es el tamaño (ancho, alto) en px del render que se evitó; None = página normal.
    sin_objetos: tuple[int, int] | None = None
    # Cajas de los objetos imagen de la página NATIVA, en fracciones de la página ``(x0, y0, x1, y1)`` con origen
    # arriba-izquierda (marco visual). Logos, direcciones y gráficos en imagen no están en la capa de texto: quien
    # compara contra un escaneo las usa para saber dónde el texto leído por OCR no tiene par. None = no medidas.
    cajas_imagen: list | None = None
    # Páginas NATIVAS con regiones de imagen que traen texto propio (diagrama, sello con texto): cajas en fracciones de
    # la página ``(x0, y0, x1, y1)``, origen arriba-izquierda. ``api`` las lee con el OCR y funde el resultado con el
    # texto nativo. None = ninguna (lo normal).
    regiones_ocr: list | None = None
    _imagen: np.ndarray | None = field(default=None, repr=False)
    _cargador: Callable[[], np.ndarray] | None = field(default=None, repr=False)
    _error_render: IngestaError | None = field(default=None, repr=False)
    _candado: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def imagen(self) -> np.ndarray | None:
        """Imagen BGR de la página; renderiza bajo demanda la primera vez.

        Lanza ``IngestaError`` si la página no se pudo renderizar (el error se
        recuerda: accesos posteriores vuelven a lanzarlo sin reintentar).
        """
        with self._candado:
            if self._error_render is not None:
                raise self._error_render
            if self._imagen is None and self._cargador is not None:
                try:
                    self._imagen = self._cargador()
                except IngestaError as exc:
                    self._error_render = exc
                    raise
                except Exception as exc:
                    self._error_render = IngestaError(
                        f"no se pudo cargar la imagen de la página {self.indice}: {exc}")
                    raise self._error_render from exc
            return self._imagen

    @property
    def imagen_cargada(self) -> bool:
        """True si la imagen ya está decodificada en memoria (sin disparar el render)."""
        return self._imagen is not None

    def cargar_imagen(self) -> np.ndarray:
        """Variante explícita de ``imagen`` que garantiza un ndarray o falla."""
        img = self.imagen
        if img is None:
            raise IngestaError(f"la página {self.indice} no tiene imagen ni cargador asociado")
        return img

    def liberar_imagen(self) -> None:
        """Suelta los píxeles para mantener la RAM plana; ``imagen`` recarga si hace falta."""
        with self._candado:
            if self._cargador is not None:
                self._imagen = None


def iterar_paginas_pdf(ruta: str | Path, dpi: int = 0,
                       paginas: slice | None = None,
                       password: str | None = None) -> Iterator[PaginaCruda]:
    """Itera las páginas de un PDF como ``PaginaCruda``.

    - ``dpi=0``: render adaptativo (lado largo objetivo entre 2000 y 3200 px,
      nunca por debajo de 150 DPI ni por encima de 300).
    - ``paginas``: slice sobre los índices 0-based; ``indice`` conserva la
      posición absoluta en el documento.
    - ``password``: contraseña de un PDF cifrado (de usuario o propietario).

    El PDF corrupto o ilegible lanza ``IngestaError`` en esta llamada (no al
    iterar) y el cifrado sin contraseña válida ``PdfCifradoError``; los fallos
    por página se difieren al acceso a ``.imagen``.
    """
    ruta = Path(ruta)
    if dpi < 0:
        raise IngestaError(f"dpi inválido: {dpi} (0 = adaptativo, >0 = fijo)")
    # import perezoso: legereocr.limites depende de IngestaError (definido
    # arriba) — importarlo a nivel de módulo crearía un ciclo de carga.
    from .. import limites
    # Validación EAGER (cifrado, corrupto, conteo de páginas) y cierre en el
    # acto: ningún PdfDocument cruza un ``yield``. Si cruzara, un iterador sin
    # arrancar o abandonado dejaría el archivo abierto (Windows: WinError 32)
    # y su cierre en manos del gc, que finaliza el documento SIN el candado de
    # pdfium y en cualquier hilo (llamadas concurrentes a una librería que no
    # es thread-safe).
    pixeles_doc = 0
    with _BLOQUEO_PDFIUM:
        _cerrar_pendientes()
        doc = _abrir(ruta, password)
        try:
            n_paginas = len(doc)
            if limites.max_pixeles_doc() > 0:
                # el conteo primero: no se recorren millones de páginas para rechazarlas después
                limites.verificar_paginas(n_paginas, origen=f"PDF '{ruta}'")
                seleccion = range(n_paginas)[paginas] if paginas is not None else range(n_paginas)
                pixeles_doc = _pixeles_render_documento(doc, seleccion, dpi)
        finally:
            doc.close()
    # Tope de páginas (entrada hostil): un PDF que declara millones de páginas
    # se rechaza por el conteo de cabecera, ANTES de iterar.
    limites.verificar_paginas(n_paginas, origen=f"PDF '{ruta}'")
    limites.verificar_pixeles_doc(pixeles_doc, origen=f"PDF '{ruta}'")
    indices = range(n_paginas)[paginas] if paginas is not None else range(n_paginas)
    return _generar_paginas(ruta, indices, dpi, password)


def _pixeles_render_documento(doc, indices, dpi: int) -> int:
    """Σ px del bitmap que pdfium asignaría a cada página de ``indices`` (cota superior de
    ``LEGERE_MAX_PIXELS_DOC``: las nativas no se renderizan). Solo tamaños de página, sin cargarlas."""
    total = 0
    for i in indices:
        try:
            ancho_pt, alto_pt = doc.get_page_size(i)
        except Exception:
            continue
        ancho, alto = _pixeles_bitmap(ancho_pt, alto_pt, _calcular_zoom(dpi, ancho_pt, alto_pt)[0])
        total += ancho * alto
    return total


# Lote de páginas por apertura del documento: reabrir cuesta O(tamaño de la
# xref) (0.7 ms con 350 páginas, 2.4 ms con 3000: +12 % en el camino nativo si
# fuera una apertura por página). El lote crece 1, 2, 4… (la primera página sale
# enseguida), se corta en la primera página con imagen ya renderizada (RAM de
# a lo sumo una imagen) y por texto acumulado (RAM acotada ante capas enormes).
_LOTE_PAGINAS_MAX = 32
_LOTE_CHARS_MAX = 60_000


def _generar_paginas(ruta: Path, indices: range, dpi: int,
                     password: str | None = None) -> Iterator[PaginaCruda]:
    """Lee las páginas por lotes bajo el candado, con UNA apertura del documento por ventana.

    Ningún handle del ARCHIVO cruza un ``yield`` y el gc nunca cierra un documento sin el
    candado (ver ``_DocumentoIterador``): cerrar o abandonar el generador (incluso sin
    arrancarlo, o desde el gc con el candado tomado por otro hilo) no espera a pdfium.
    """
    sesion = _DocumentoIterador(ruta, password)
    try:
        pendientes = iter(indices)
        tam = 1
        while True:
            lote = _leer_lote(sesion, pendientes, dpi, tam)
            if not lote:
                return
            while lote:
                yield lote.popleft()
            tam = min(tam * 2, _LOTE_PAGINAS_MAX)
    except GeneratorExit:
        sesion.soltar()                    # cierre o gc: quizá en otro hilo y con el candado tomado
        raise
    finally:
        sesion.cerrar()


# Un documento pdfium por iterador y ventana de páginas, no uno por página de OCR: pdfium vuelve a
# analizar en cada apertura lo que comparten las páginas (un /Resources compartido de 200 000 fuentes:
# 1.95 s por página de OCR reabriendo, 0.12 s con una apertura) y a inflar los flujos de objetos.
# - Se carga EN MEMORIA: entre un ``yield`` y el siguiente no queda abierto el archivo (Windows: se puede
#   borrar a mitad de la iteración o tras abandonarla). Más de ``_MAX_BYTES_EN_MEMORIA``: apertura por
#   archivo y cierre al final de cada lote, como antes.
# - Lo referencia el MÓDULO (``_DOCS_ITERADORES``), no solo el marco del generador: si el generador queda
#   en un ciclo, el gc no ve el documento como basura y el finalizador de pypdfium2 nunca lo cierra sin
#   el candado ni en otro hilo. Lo cierra, con el candado, el fin de la ventana o del iterador.
# - Abandonado (``close()`` o el gc): se cierra en el acto si el candado está libre y este hilo no lo
#   tiene (no está a mitad de pdfium); si no, queda en ``_POR_CERRAR`` y lo cierra el siguiente que
#   entre a pdfium por la ingesta. Nadie más usa ese documento: los cargadores perezosos reabren.
# - Compuerta (oct-2026): en un PDF normal reabrir cuesta milisegundos (la xref) y la ventana no ganaba nada
#   (razón de velocidad 1.025, IC95 0.969-1.083) pero subía el pico de RAM 1.00 -> 1.20 GB (la copia y el
#   estado de pdfium de 32 páginas). Cada lote reabre por archivo, como antes, y el iterador pasa a la ventana
#   (para siempre) solo cuando lo ya medido dice que reabrir sale caro: ver ``_reabrir_es_caro``.
_VENTANA_DOCUMENTO = 32
_MAX_BYTES_EN_MEMORIA = 64 * 1024 * 1024
_ESTRUCTURA_CARA = 8 * 1024 * 1024      # Σ inflado de /ObjStm y /XRef que pdfium repite en cada apertura
_RECURSOS_CAROS = 1024 * 1024           # costo de la poda de un /Resources (bytes + 64 por entrada)
_DOCS_ITERADORES: dict[int, object] = {}
_POR_CERRAR: list = []
_FICHAS = itertools.count()


def _cerrar_pendientes() -> None:
    """Cierra los documentos de iteradores abandonados. Requiere ``_BLOQUEO_PDFIUM`` tomado."""
    while _POR_CERRAR:
        doc = _POR_CERRAR.pop()
        try:
            doc.close()
        except Exception:
            pass


def _reabrir_es_caro(ruta: Path, password: str | None) -> bool:
    """Lo que pdfium vuelve a analizar en cada apertura, según lo ya medido (sin abrir nada): los flujos de
    estructura (medición acotada de ``estructura``) y los ``/Resources`` y anotaciones de las páginas que midió
    QPDF (un ``/Resources`` compartido que no cabe en la poda o la cuesta cara, anotaciones ignoradas)."""
    from .estructura import inflado_medido
    if (inflado_medido(ruta) or 0) > _ESTRUCTURA_CARA:
        return True
    try:
        estado = os.stat(ruta)
        clave = (os.path.abspath(ruta), estado.st_size, estado.st_mtime_ns, password)
    except OSError:
        return False
    medidas = _MEDIDAS_FUERA_DE_PDFIUM.get(clave)
    if medidas is None:
        return False
    if medidas.sin_anotaciones or _GRAFO_HOSTIL in medidas.pixeles.values():
        return True
    return any(not cabe or costo > _RECURSOS_CAROS
               for cabe, costo in medidas.memo.get("poda", {}).values())


class _DocumentoIterador:
    """Documento abierto de un iterador de páginas (ver el comentario de ``_VENTANA_DOCUMENTO``)."""

    __slots__ = ("ruta", "password", "ficha", "servidas", "en_memoria", "grande")

    def __init__(self, ruta: Path, password: str | None):
        self.ruta, self.password = ruta, password
        self.ficha = next(_FICHAS)
        self.servidas = 0
        self.en_memoria = False         # True: ventana de 32 páginas con la copia en memoria
        self.grande = False             # más de _MAX_BYTES_EN_MEMORIA: siempre por archivo

    def documento(self):
        """El documento abierto (lo abre si hace falta). Requiere ``_BLOQUEO_PDFIUM`` tomado."""
        _cerrar_pendientes()
        doc = _DOCS_ITERADORES.get(self.ficha)
        if doc is not None and self.servidas >= _VENTANA_DOCUMENTO:
            self.cerrar()
            doc = None
        if doc is None:
            if not self.en_memoria and not self.grande and _reabrir_es_caro(self.ruta, self.password):
                self.en_memoria = True
            datos = None
            if self.en_memoria:
                try:
                    with open(self.ruta, "rb") as archivo:
                        datos = archivo.read(_MAX_BYTES_EN_MEMORIA + 1)
                except OSError as exc:
                    raise IngestaError(f"no se pudo abrir el PDF '{self.ruta}': {exc}") from exc
                if len(datos) > _MAX_BYTES_EN_MEMORIA:
                    datos, self.en_memoria, self.grande = None, False, True
            doc = _abrir(self.ruta, self.password, datos)
            _DOCS_ITERADORES[self.ficha] = doc
            self.servidas = 0
        return doc

    def fin_de_lote(self, paginas: int) -> None:
        """Requiere ``_BLOQUEO_PDFIUM`` tomado. Sin copia en memoria, el archivo no cruza el ``yield``."""
        self.servidas += paginas
        if not self.en_memoria:
            self.cerrar()

    def cerrar(self) -> None:
        doc = _DOCS_ITERADORES.get(self.ficha)
        if doc is None:
            return
        with _BLOQUEO_PDFIUM:
            doc = _DOCS_ITERADORES.pop(self.ficha, None)
            if doc is not None:
                doc.close()

    def soltar(self) -> None:
        """Abandono: cierra sin esperar el candado; si no se puede ahora, lo deja a ``_cerrar_pendientes``."""
        doc = _DOCS_ITERADORES.get(self.ficha)
        if doc is None:
            return
        # Con el candado ya tomado por este hilo (un gc a mitad de otra operación de pdfium) no se cierra.
        if not _BLOQUEO_PDFIUM._is_owned() and _BLOQUEO_PDFIUM.acquire(blocking=False):
            try:
                doc = _DOCS_ITERADORES.pop(self.ficha, None)
                if doc is not None:
                    doc.close()
            finally:
                _BLOQUEO_PDFIUM.release()
            return
        doc = _DOCS_ITERADORES.pop(self.ficha, None)
        if doc is not None:
            _POR_CERRAR.append(doc)


def _leer_lote(sesion: _DocumentoIterador, pendientes: Iterator[int], dpi: int,
               tam: int) -> deque[PaginaCruda]:
    """Hasta ``tam`` páginas de ``pendientes`` con el documento de la sesión."""
    ruta, password = sesion.ruta, sesion.password
    lote: deque[PaginaCruda] = deque()
    chars = 0
    with _BLOQUEO_PDFIUM:
        doc = None
        try:
            for indice in pendientes:
                # Una página rota jamás corta el documento: si ni siquiera se
                # pueden leer sus metadatos, sale degradada (tamaño 0) y el
                # IngestaError se lanza al acceder a .imagen.
                if doc is None:
                    try:
                        _medidas_documento(ruta, indice, password)   # la compuerta de la ventana lo consulta
                    except Exception:
                        pass                     # lo vuelve a intentar (y rechaza) verificar_contenido
                    try:
                        doc = sesion.documento()
                    except IngestaError as exc:
                        lote.append(_pagina_degradada(indice, exc))
                        break
                try:
                    pagina = _construir_pagina(ruta, doc, indice, dpi, password)
                except IngestaError as exc:
                    pagina = _pagina_degradada(indice, exc)
                except Exception as exc:
                    pagina = _pagina_degradada(indice, IngestaError(
                        f"página {indice} de '{ruta}' ilegible: {exc}"))
                lote.append(pagina)
                chars += len(pagina.texto_nativo or "")
                # RAM: a lo sumo una imagen renderizada por lote (el documento sigue abierto)
                if (pagina.texto_nativo is None or len(lote) >= tam
                        or chars >= _LOTE_CHARS_MAX):
                    break
        finally:
            if doc is not None:
                sesion.fin_de_lote(len(lote))
    return lote


def _pagina_degradada(indice: int, error: IngestaError) -> PaginaCruda:
    return PaginaCruda(indice=indice, texto_nativo=None, ancho_pt=0.0,
                       alto_pt=0.0, dpi_efectivo=0, _error_render=error)


def _construir_pagina(ruta: Path, doc: pdfium.PdfDocument, indice: int,
                      dpi: int, password: str | None = None) -> PaginaCruda:
    """Arma una ``PaginaCruda``. Debe llamarse con ``_BLOQUEO_PDFIUM`` tomado."""
    verificar_contenido(ruta, indice, password)       # pdfium analiza el contenido al abrir
    try:
        pagina_pdf = doc[indice]
    except Exception as exc:
        raise IngestaError(f"no se pudo abrir la página {indice} de '{ruta}': {exc}") from exc
    try:
        ancho_pt, alto_pt = pagina_pdf.get_size()
        zoom, dpi_efectivo = _calcular_zoom(dpi, ancho_pt, alto_pt)
        texto = _extraer_texto(pagina_pdf, origen=f"página {indice} de '{ruta}'")
        regiones: list = []
        if not _texto_util(texto):
            hibrida = False
        elif _regiones_activas():
            plan, regiones = _plan_imagenes(pagina_pdf, ancho_pt, alto_pt)
            hibrida = plan == "ocr"
        else:
            hibrida = _hibrida_por_imagen(pagina_pdf, ancho_pt, alto_pt)
        nativa = (_texto_util(texto) and not hibrida
                  and not _capa_sin_unicode(ruta, indice, password, pagina_pdf))
        lineas_nativas = None
        ocultos = bidi = 0
        if nativa:
            # se cuentan en la capa cruda: los del texto oculto también se descartan
            bidi = contar_bidi(texto)
            # Geometría MEDIDA de la capa de texto: texto y cajas salen del
            # MISMO recorrido de caracteres (si funciona, ese texto reemplaza
            # al de get_text_bounded — misma secuencia, cero divergencia).
            extraccion = _extraer_lineas_nativas(pagina_pdf, ancho_pt, alto_pt, (ruta, indice, password))
            if extraccion is CAPAS_INDETERMINADAS:
                # capas (contenido opcional) cuya visibilidad no se decide: se lee lo que pdfium dibuja
                _log.info("página %d: contenido opcional no decidible; la página va a OCR", indice)
                nativa, ocultos, bidi = False, 0, 0
            elif extraccion is not None and (extraccion[1] or extraccion[2]):
                # con texto descartado y sin líneas, el texto de get_text_bounded traería lo descartado
                lineas_nativas, texto, ocultos = extraccion
            else:
                texto = _sanear_texto(texto)
            # Sin el texto oculto puede no quedar capa útil (p. ej. solo texto
            # invisible sobre una imagen pequeña): esa página va a OCR.
            if ocultos and not _texto_util(texto):
                nativa, lineas_nativas, ocultos, bidi = False, None, 0, 0
            if nativa and regiones and not lineas_nativas:
                # sin cajas de la capa nativa no se puede saber qué lee ya el texto: regla de antes
                if _fraccion_imagen(pagina_pdf, ancho_pt, alto_pt) >= FRACCION_HIBRIDA:
                    nativa, ocultos, bidi = False, 0, 0
                regiones = []
        sin_objetos = (_pixeles_bitmap(ancho_pt, alto_pt, zoom)
                       if not nativa and blanco.activo() and _sin_objetos(pagina_pdf) else None)
        pagina = PaginaCruda(
            indice=indice,
            cajas_imagen=_cajas_imagen(pagina_pdf, ancho_pt, alto_pt) if nativa else None,
            regiones_ocr=regiones if (nativa and regiones) else None,
            sin_objetos=sin_objetos,
            texto_nativo=texto if nativa else None,
            texto_oculto=ocultos,
            bidi_descartados=bidi,
            ancho_pt=ancho_pt,
            alto_pt=alto_pt,
            dpi_efectivo=dpi_efectivo,
            lineas_nativas=lineas_nativas,
            # el cargador perezoso reabre el documento: conserva la contraseña
            _cargador=functools.partial(_renderizar_por_ruta, str(ruta), indice,
                                        zoom, password,
                                        con_reglas=lineas_nativas is not None),
        )
        if not nativa and sin_objetos is None:
            # Página para OCR: render inmediato con el documento ya abierto.
            # Si falla, el error se difiere al acceso a .imagen para no cortar
            # la iteración de las páginas restantes.
            try:
                pagina._imagen = _renderizar(pagina_pdf, zoom,
                                             origen=f"página {indice} de '{ruta}'",
                                             fuente=(str(ruta), indice, password))
            except IngestaError as exc:
                # conserva el tipo (SeguridadError del tope de píxeles)
                pagina._error_render = exc
            except Exception as exc:
                pagina._error_render = IngestaError(
                    f"página {indice} de '{ruta}' irrenderizable: {exc}")
        return pagina
    finally:
        pagina_pdf.close()


_MOTIVOS_PDFIUM = {1: "no se pudo leer el archivo", 2: "formato inválido (archivo corrupto, truncado o no es un PDF)",
                   4: "protección no soportada", 5: "página no encontrada"}


def _motivo_apertura(exc: Exception) -> str:
    """Motivo en español de un fallo de apertura de pdfium (su mensaje es inglés y con ``Success`` si no hay páginas)."""
    return _MOTIVOS_PDFIUM.get(getattr(exc, "err_code", None),
                               "no se pudo cargar el documento (corrupto, sin páginas o no es un PDF)")


def _abrir(ruta: Path, password: str | None = None, datos: bytes | None = None) -> pdfium.PdfDocument:
    """Abre el PDF por ruta o, con ``datos``, desde esa copia en memoria (sin handle del archivo).

    Antes, la medición acotada de sus flujos de estructura (``estructura.verificar``, una vez por archivo):
    pdfium infla entero el /XRef y el /ObjStm del catálogo ya al abrir."""
    from .estructura import verificar
    verificar(ruta)
    try:
        return pdfium.PdfDocument(ruta if datos is None else datos, password=password)
    except pdfium.PdfiumError as exc:
        # err_code de pdfium: la ÚNICA forma fiable de distinguir "cifrado" de
        # "corrupto" (el mensaje es un string en inglés que no hay que parsear).
        if getattr(exc, "err_code", None) == pdfium_c.FPDF_ERR_PASSWORD:
            detalle = ("la contraseña dada es incorrecta" if password is not None
                       else "requiere contraseña (parámetro password)")
            raise PdfCifradoError(
                f"el PDF '{ruta}' está cifrado: {detalle}") from exc
        raise IngestaError(f"no se pudo abrir el PDF '{ruta}': {_motivo_apertura(exc)}") from exc
    except OSError as exc:
        raise IngestaError(f"no se pudo abrir el PDF '{ruta}': {exc}") from exc


def _calcular_zoom(dpi: int, ancho_pt: float, alto_pt: float) -> tuple[float, int]:
    """Resuelve el factor de escala pt→px y el DPI efectivo resultante.

    En modo adaptativo (``dpi=0``) el zoom se reduce además hasta que el bitmap
    quepa en ``LEGERE_MAX_PIXELS``: la resolución la elige la librería, así que
    se acota en vez de rechazar. Un ``dpi`` fijo es un contrato del llamador y
    no se rebaja: si excede el tope, lo rechaza ``_renderizar``.
    """
    lado_largo_pt = max(ancho_pt, alto_pt, 1.0)
    if dpi > 0:
        zoom = dpi / 72.0
    else:
        zoom = min(DPI_MAX / 72.0, LADO_LARGO_OBJETIVO_PX / lado_largo_pt)
        zoom = max(zoom, DPI_MIN / 72.0)
        zoom = min(zoom, LADO_ABSOLUTO_MAX_PX / lado_largo_pt)
        zoom = _acotar_zoom_a_pixeles(zoom, ancho_pt, alto_pt)
    return zoom, round(zoom * 72.0)


def _sin_objetos(pagina_pdf) -> bool:
    """La página no dibuja nada: ni objetos de contenido ni anotaciones (sellos, campos de formulario)."""
    try:
        return (pdfium_c.FPDFPage_CountObjects(pagina_pdf) == 0
                and pdfium_c.FPDFPage_GetAnnotCount(pagina_pdf) == 0)
    except Exception:                                  # noqa: BLE001  ante la duda, se renderiza como siempre
        return False


def _pixeles_bitmap(ancho_pt: float, alto_pt: float, zoom: float) -> tuple[int, int]:
    """Ancho y alto del bitmap que asignará pdfium (misma fórmula que ``PdfPage.render``)."""
    return math.ceil(ancho_pt * zoom), math.ceil(alto_pt * zoom)


def _acotar_zoom_a_pixeles(zoom: float, ancho_pt: float, alto_pt: float) -> float:
    """Mayor zoom <= ``zoom`` cuyo bitmap no supera ``LEGERE_MAX_PIXELS`` (0 = sin tope)."""
    from .. import limites  # import perezoso: limites depende de IngestaError
    tope = limites.max_pixeles()
    if tope <= 0 or ancho_pt <= 0 or alto_pt <= 0:
        return zoom
    ancho, alto = _pixeles_bitmap(ancho_pt, alto_pt, zoom)
    if ancho * alto <= tope:
        return zoom
    # bisección sobre el producto de techos (monótono en el zoom): exacta pese
    # al redondeo hacia arriba de pdfium y a páginas de proporción extrema
    bajo, techo = 0.0, zoom
    for _ in range(60):
        medio = (bajo + techo) / 2.0
        ancho, alto = _pixeles_bitmap(ancho_pt, alto_pt, medio)
        if ancho * alto <= tope:
            bajo = medio
        else:
            techo = medio
    return bajo


def _extraer_texto(pagina_pdf: pdfium.PdfPage, origen: str = "página PDF") -> str:
    """Capa de texto completa de la página; '' si no hay o la extracción falla.

    Antes de extraer nada, el conteo de caracteres pasa por
    ``limites.verificar_chars_pagina`` (``SeguridadError``: la página se rechaza).
    """
    from .. import limites  # import perezoso: limites depende de IngestaError
    try:
        textpage = pagina_pdf.get_textpage()
    except Exception:
        return ""
    try:
        try:
            n_chars = textpage.count_chars()
        except Exception:
            n_chars = 0
        limites.verificar_chars_pagina(n_chars, origen=origen)
        return textpage.get_text_bounded() or ""
    except limites.SeguridadError:
        raise
    except Exception:
        return ""
    finally:
        textpage.close()


@dataclass(frozen=True)
class PalabraNativa:
    """Palabra de la capa de texto nativa con su caja MEDIDA (no inventada).

    ``caja_pt``: (x0, y0, x1, y1) en puntos VISUALES — origen arriba-izquierda
    y ``/Rotate`` ya aplicado, el mismo marco del render de la página. Escalar
    por ``dpi/72`` da píxeles de la imagen renderizada.
    """

    texto: str
    caja_pt: tuple[float, float, float, float]
    # Identidad de una palabra que pdfium había unido por guion de fin de renglón: +k en la mitad «xxx-», -k en la
    # continuación «yyy» (mismo k); 0 si no aplica. Las dos mitades se reúnen por este número, no por vecindad.
    par: int = 0


@dataclass(frozen=True)
class LineaNativa:
    """Línea de la capa nativa: texto CRUDO (espacios intactos) + palabras con caja.

    ``texto`` reproduce exactamente el segmento de la capa de texto (mismo
    contenido que ``texto_nativo.splitlines()``): la geometría se añade sin
    alterar ni un carácter del texto. Una palabra sin caja válida en el PDF
    conserva su texto en la línea pero no aparece en ``palabras``.
    """

    texto: str
    caja_pt: tuple[float, float, float, float]   # (0,0,0,0) si ninguna palabra tiene caja
    palabras: tuple[PalabraNativa, ...]


# Separadores de la capa de texto: mismos saltos que ``str.splitlines`` (la
# línea resultante debe calcar ``texto_nativo.splitlines()``) y los espacios
# en blanco que parten palabras dentro de una línea.
_SALTOS_NATIVOS = frozenset("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
_ESPACIOS_NATIVOS = frozenset(" \t\xa0")


def marco_pagina(pagina_pdf) -> tuple[int, float, float, float, float]:
    """``(rotacion, base_w, base_h, origen_x, origen_y)`` del espacio de usuario de la página.

    ``origen``: esquina inferior izquierda de la caja efectiva (CropBox ∩ MediaBox) en
    coordenadas de usuario — distinta de (0, 0) con CropBox/MediaBox desplazados. Las
    dimensiones son las de esa caja SIN rotar. Es la única fuente de este marco: todo
    lo que lee geometría de pdfium (caracteres, objetos, rutas) la pasa por ``caja_visual``.
    """
    l, b, r, t = pagina_pdf.get_bbox()
    return pagina_pdf.get_rotation(), r - l, t - b, l, b


def caja_visual(pagina_pdf, l: float, b: float, r: float, t: float
                ) -> tuple[float, float, float, float]:
    """Caja de pdfium en espacio de usuario → pt visuales (origen arriba-izq, ``/Rotate`` aplicado)."""
    rotacion, base_w, base_h, ox, oy = marco_pagina(pagina_pdf)
    return _caja_visual(l, b, r, t, rotacion, base_w, base_h, ox, oy)


def _caja_visual(l: float, b: float, r: float, t: float, rotacion: int,
                 base_w: float, base_h: float, ox: float = 0.0, oy: float = 0.0
                 ) -> tuple[float, float, float, float]:
    """Caja de pdfium (pt, origen abajo-izq, espacio SIN rotar) → pt visuales.

    ``base_w``/``base_h`` son las dimensiones SIN rotar de la caja de la página (con
    ``/Rotate`` 90/270 el ``get_size()`` visual las trae permutadas) y ``ox``/``oy`` su
    origen en espacio de usuario (CropBox/MediaBox desplazados). Se mapean
    las cuatro esquinas porque la rotación permuta qué esquina es mínima.
    """
    l, r, b, t = l - ox, r - ox, b - oy, t - oy
    puntos = []
    for x, y in ((l, b), (r, t), (l, t), (r, b)):
        if rotacion == 90:
            puntos.append((y, x))
        elif rotacion == 180:
            puntos.append((base_w - x, y))
        elif rotacion == 270:
            puntos.append((base_h - y, base_w - x))
        else:
            puntos.append((x, base_h - y))
    xs = [p[0] for p in puntos]
    ys = [p[1] for p in puntos]
    return (min(xs), min(ys), max(xs), max(ys))


# Marcas internas de ``chars`` (sin texto ni caja; el segundo elemento es el número de par): el guion que acaba de
# restituirse viene de pdfium (GUION) y la palabra que sigue es su continuación (CONT).
_MARCA_GUION = ""
_MARCA_CONT = ""


def _agrupar_chars_nativos(chars: list) -> list[LineaNativa]:
    """``[(carácter, caja visual | None)]`` → líneas nativas con palabras.

    El texto de cada línea es el segmento CRUDO entre saltos (espacios
    interiores/finales intactos, para que ``"\\n".join`` de las líneas
    reproduzca la capa de texto). Las cajas de palabra son la unión de las
    cajas de sus caracteres con área positiva.
    """
    lineas: list[LineaNativa] = []
    linea_txt: list[str] = []
    palabras: list[PalabraNativa] = []
    palabra_txt: list[str] = []
    palabra_cajas: list[tuple] = []
    par = {"palabra": 0, "siguiente": 0}

    def cerrar_palabra() -> None:
        if palabra_txt:
            if palabra_cajas:
                caja = (min(c[0] for c in palabra_cajas),
                        min(c[1] for c in palabra_cajas),
                        max(c[2] for c in palabra_cajas),
                        max(c[3] for c in palabra_cajas))
                palabras.append(PalabraNativa(texto="".join(palabra_txt), caja_pt=caja, par=par["palabra"]))
            palabra_txt.clear()
            palabra_cajas.clear()
            par["palabra"] = 0

    def cerrar_linea() -> None:
        cerrar_palabra()
        if palabras:
            caja = (min(p.caja_pt[0] for p in palabras),
                    min(p.caja_pt[1] for p in palabras),
                    max(p.caja_pt[2] for p in palabras),
                    max(p.caja_pt[3] for p in palabras))
        else:
            caja = (0.0, 0.0, 0.0, 0.0)
        lineas.append(LineaNativa(texto="".join(linea_txt), caja_pt=caja,
                                  palabras=tuple(palabras)))
        linea_txt.clear()
        palabras.clear()

    anterior = ""
    for car, caja in chars:
        if car == _MARCA_GUION:
            par["palabra"] = caja
            continue
        if car == _MARCA_CONT:
            par["siguiente"] = -caja
            continue
        if car in _SALTOS_NATIVOS:
            if car == "\n" and anterior == "\r":
                anterior = car               # \r\n = UN salto (como splitlines)
                continue
            cerrar_linea()
            anterior = car
            continue
        linea_txt.append(car)
        if car in _ESPACIOS_NATIVOS:
            cerrar_palabra()
        else:
            if not palabra_txt and par["siguiente"]:
                par["palabra"], par["siguiente"] = par["siguiente"], 0
            palabra_txt.append(car)
            if caja is not None and caja[2] > caja[0] and caja[3] > caja[1]:
                palabra_cajas.append(caja)
        anterior = car
    if linea_txt or palabra_txt:
        cerrar_linea()
    return lineas


def _horizontalidad(lineas: list) -> float:
    """Fracción de líneas con texto (>= 4 caracteres y caja) más anchas que altas."""
    util = [ln for ln in lineas if len(ln.texto.strip()) >= 4 and ln.caja_pt[2] > ln.caja_pt[0]]
    if not util:
        return 0.0
    return sum((ln.caja_pt[2] - ln.caja_pt[0]) >= (ln.caja_pt[3] - ln.caja_pt[1]) for ln in util) / len(util)


def _mas_horizontal(lineas_usuario: list, lineas_visual: list) -> bool:
    """¿El texto corre en horizontal en el marco sin rotar y NO en el visual? (hoja de lado o boca abajo)."""
    return _horizontalidad(lineas_usuario) >= 0.8 and _horizontalidad(lineas_visual) < 0.5


def _flujo_invertido(lineas: list) -> bool:
    """¿El texto, en el orden en que lo emite el PDF, sube por la hoja (hoja boca abajo)?"""
    centros = [(ln.caja_pt[1] + ln.caja_pt[3]) / 2 for ln in lineas
               if len(ln.texto.strip()) >= 4 and ln.caja_pt[3] > ln.caja_pt[1]]
    suben = sum(b < a for a, b in zip(centros, centros[1:]))
    bajan = sum(b > a for a, b in zip(centros, centros[1:]))
    return suben > bajan


def _caja_usuario_a_visual(caja, rotacion: int, base_w: float, base_h: float):
    x0, y0, x1, y1 = caja
    return _caja_visual(x0, base_h - y1, x1, base_h - y0, rotacion, base_w, base_h)


def _linea_a_visual(ln, rotacion: int, base_w: float, base_h: float):
    from dataclasses import replace
    palabras = tuple(replace(p, caja_pt=_caja_usuario_a_visual(p.caja_pt, rotacion, base_w, base_h))
                     for p in ln.palabras)
    return replace(ln, caja_pt=_caja_usuario_a_visual(ln.caja_pt, rotacion, base_w, base_h), palabras=palabras)


def _extraer_lineas_nativas(pagina_pdf: pdfium.PdfPage, ancho_pt: float, alto_pt: float,
                            fuente: tuple | None = None) -> tuple[list[LineaNativa], str, int] | None | object:
    """Líneas nativas con geometría + el texto completo (misma fuente de chars).

    Devuelve ``(lineas, texto, ocultos)`` donde ``ocultos`` cuenta los caracteres
    invisibles o diminutos descartados, y ``texto`` es la concatenación exacta de
    los caracteres de pdfium (equivale a ``get_text_bounded``, verificado en
    corpus real) — usarlo como ``texto_nativo`` garantiza que texto y geometría
    salen del MISMO recorrido. Cualquier fallo devuelve ``None`` (la página se
    comporta como siempre: texto plano sin cajas). Debe llamarse con
    ``_BLOQUEO_PDFIUM`` tomado y la página abierta.

    ``fuente`` = ``(ruta, indice, password)`` activa el filtro de capas apagadas (``ingesta.capas``): su texto cuenta
    en ``ocultos``. Si la visibilidad no se puede decidir, o la extracción falla con capas apagadas en la página,
    devuelve ``CAPAS_INDETERMINADAS`` (la página va a OCR: nunca el texto sin filtrar).
    """
    from .capas import CapaIndeterminada
    filtrar = os.environ.get(VAR_TEXTO_OCULTO, "").strip() != "1"
    capas = None
    if filtrar and fuente is not None:
        try:
            capas = _filtro_capas(*fuente, pagina_pdf)
        except Exception:                 # CapaIndeterminada o fallo del análisis: no se certifica la capa
            return CAPAS_INDETERMINADAS
    try:
        textpage = pagina_pdf.get_textpage()
    except Exception:
        return None if capas is None else CAPAS_INDETERMINADAS
    try:
        n = textpage.count_chars()
        rotacion, base_w, base_h, ox, oy = marco_pagina(pagina_pdf)
        chars: list = []
        chars_usuario: list = []          # mismas cajas en el marco SIN rotar (solo si la página trae /Rotate)
        partes: list[str] = []
        objeto_previo, oculto_previo, ocultos = None, False, 0
        n_pares, cont_pendiente = 0, 0
        for i in range(n):
            car = chr(pdfium_c.FPDFText_GetUnicode(textpage, i))
            if car in _SALTOS_C0:
                car = "\n"                  # splitlines ya lo trataba como salto
            elif car in _INVALIDOS_BMP:
                if car in ("\x02", "\ufffe") and partes and partes[-1].isalpha():
                    # pdfium une las dos mitades de una palabra partida por guion de fin de renglón y deja U+FFFE
                    # donde estaba el guion: la «palabra» abarcaría dos renglones (caja de dos filas) y desordena la
                    # página. Para la GEOMETRÍA se restituye guion + salto; el texto plano (``partes``) no cambia.
                    n_pares += 1
                    cont_pendiente = n_pares
                    for destino in ((chars, chars_usuario) if rotacion else (chars,)):
                        destino.append(("-", None))
                        destino.append((_MARCA_GUION, n_pares))
                        destino.append(("\n", None))
                continue                     # no es texto en XML 1.0: rompe hOCR/ALTO/Word
            if filtrar:
                # Texto invisible (modo de render 3/7) o diminuto (< 1 pt): sin
                # uso legítimo en una página nativa y canal de inyección hacia el
                # consumidor (LLM). Se decide por objeto de texto (mismo Tf y
                # matriz para todos sus caracteres); los separadores que inserta
                # pdfium no tienen objeto y no se tocan.
                objeto = pdfium_c.FPDFText_GetTextObject(textpage, i)
                direccion = ctypes.cast(objeto, ctypes.c_void_p).value if objeto else None
                if direccion is not None and direccion != objeto_previo:
                    objeto_previo = direccion
                    # capa apagada (contenido opcional): pdfium no la dibuja pero la entrega como texto
                    oculto_previo = (_es_oculto(textpage, i, objeto)
                                     or (capas is not None and capas.oculto(objeto, direccion)))
                if direccion is not None and oculto_previo:
                    ocultos += 1
                    continue
            if car in _SALTOS_NATIVOS:
                cont_pendiente = 0
                partes.append(car)
                chars.append((car, None))    # separador: su caja no aporta
                if rotacion:
                    chars_usuario.append((car, None))
                continue
            l, b, r, t = textpage.get_charbox(i)
            # Paridad con get_text_bounded (el texto_nativo clásico): un
            # carácter cuyo ORIGEN cae fuera de la caja de página se descarta
            # — es texto invisible al imprimir y, en un PDF hostil, un canal
            # de inyección oculta hacia el consumidor (LLM). El texto queda
            # byte-idéntico al del camino clásico.
            if not (ox <= l <= ox + base_w and oy <= b <= oy + base_h):
                continue
            partes.append(car)
            if cont_pendiente:
                if car not in _ESPACIOS_NATIVOS:
                    for destino in ((chars, chars_usuario) if rotacion else (chars,)):
                        destino.append((_MARCA_CONT, cont_pendiente))
                cont_pendiente = 0
            if car in _ESPACIOS_NATIVOS:
                chars.append((car, None))
                if rotacion:
                    chars_usuario.append((car, None))
                continue
            chars.append((car, _caja_visual(l, b, r, t, rotacion, base_w, base_h, ox, oy)))
            if rotacion:
                chars_usuario.append((car, _caja_visual(l, b, r, t, 0, base_w, base_h, ox, oy)))
        # Orden/segmentación por geometría: el texto (``partes``) queda crudo; solo las
        # líneas con cajas se reordenan (ver orden_nativo).
        from .orden_nativo import ordenar_lineas_nativas
        texto = "".join(partes)
        lineas = _agrupar_chars_nativos(chars)
        if _RARO_RE.search(texto):
            # pdfium entrega los caracteres fuera del BMP como pares de
            # sustitutos: se unen y los sueltos o no-caracteres se quitan,
            # igual en el texto y en cada línea (no son saltos: la
            # correspondencia con splitlines se conserva).
            texto = _sanear_texto(texto)
            lineas = [_sanear_linea(ln) for ln in lineas]
        if rotacion and (_mas_horizontal(_agrupar_chars_nativos(chars_usuario), lineas)
                         or (rotacion == 180 and _flujo_invertido(lineas))):
            # Página girada con /Rotate cuyo texto corre en horizontal en el marco SIN rotar (hoja «de lado»):
            # el orden por renglones solo sabe de texto horizontal, así que se ordena en ese marco y las cajas
            # vuelven después al marco visual.
            lineas_u = _agrupar_chars_nativos(chars_usuario)
            if _RARO_RE.search(texto):
                lineas_u = [_sanear_linea(ln) for ln in lineas_u]
            lineas_u = ordenar_lineas_nativas(lineas_u, base_w, base_h)
            return [_linea_a_visual(ln, rotacion, base_w, base_h) for ln in lineas_u], texto, ocultos
        lineas = ordenar_lineas_nativas(lineas, ancho_pt, alto_pt)
        return lineas, texto, ocultos
    except CapaIndeterminada:
        return CAPAS_INDETERMINADAS
    except Exception:
        return None if capas is None else CAPAS_INDETERMINADAS
    finally:
        textpage.close()


# Veredicto de ``_extraer_lineas_nativas``: hay contenido opcional cuya visibilidad no se decide; la página va a OCR.
CAPAS_INDETERMINADAS = object()


# Saneo del texto nativo (entrada hostil): solo queda lo que es texto en XML 1.0.
# Los separadores C0 de línea pasan a "\n" (splitlines ya los trataba como salto);
# el resto de C0 salvo \t\n\r, los no-caracteres y los sustitutos sueltos se quitan.
_SALTOS_C0 = frozenset("\v\f\x1c\x1d\x1e")
_INVALIDOS_BMP = frozenset([chr(c) for c in range(0x20) if chr(c) not in "\t\n\r\v\f\x1c\x1d\x1e"]
                           + [chr(c) for c in range(0xFDD0, 0xFDF0)] + ["\ufffe", "\uffff"])
# El bloque de ETIQUETAS Unicode (U+E0000\u2013U+E007F) se trata como \u00abraro\u00bb y se quita (A3-12):
# es invisible para quien lee el documento, pero codifica ASCII que un LLM consumidor s\u00ed
# interpreta (instrucciones ocultas). Su \u00fanico uso leg\u00edtimo son las banderas de subdivisi\u00f3n
# de emoji (Escocia, Gales, Inglaterra), ausentes del texto de un documento.
# Los controles bidi de incrustaci\u00f3n, anulaci\u00f3n y aislamiento (U+202A-202E, U+2066-2069) tambi\u00e9n se
# quitan: \u00abRLO fdp.exe PDI\u00bb se ve \u00abexe.pdf\u00bb (Trojan Source). Las marcas LRM/RLM/ALM y ZWJ/ZWNJ NO se
# tocan: tienen uso leg\u00edtimo en \u00e1rabe, hebreo, persa, escrituras \u00edndicas y emoji (``legereocr._bidi``).
_ETIQUETAS = "\\U000e0000-\\U000e007f" + RANGO_BIDI
_RARO_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufdd0-\ufdef\ufffe\uffff" + _ETIQUETAS
                      + "".join(f"\\U{p:04x}fffe\\U{p:04x}ffff" for p in range(1, 17)) + "]")
_SALTO_C0_RE = re.compile("[\x0b\x0c\x1c-\x1e]")
_INVALIDO_RE = re.compile("[\x00-\x08\x0e-\x1b\x1f\ufdd0-\ufdef\ufffe\uffff" + _ETIQUETAS
                          + "".join(f"\\U{p:04x}fffe\\U{p:04x}ffff" for p in range(1, 17)) + "]")
# Kill-switch: LEGERE_TEXTO_OCULTO=1 conserva el texto invisible o diminuto.
VAR_TEXTO_OCULTO = "LEGERE_TEXTO_OCULTO"
TAMANO_MIN_PT = 1.0


def _sanear_texto(texto: str) -> str:
    """Texto apto para XML 1.0: une pares de sustitutos y quita controles (también los bidi) y no-caracteres."""
    if not _RARO_RE.search(texto):
        return texto
    texto = _SALTO_C0_RE.sub("\n", texto)
    # une los pares de sustitutos (UTF-16 de pdfium) y descarta los sueltos
    texto = texto.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "ignore")
    return _INVALIDO_RE.sub("", texto)


def _sanear_linea(linea: LineaNativa) -> LineaNativa:
    palabras = tuple(PalabraNativa(texto=t, caja_pt=p.caja_pt, par=p.par)
                     for p in linea.palabras if (t := _sanear_texto(p.texto)))
    return LineaNativa(texto=_sanear_texto(linea.texto), caja_pt=linea.caja_pt,
                       palabras=palabras)


def _es_oculto(textpage, indice: int, objeto) -> bool:
    """¿El objeto de texto es invisible (modo 3/7) o de tamaño efectivo < 1 pt?"""
    try:
        if pdfium_c.FPDFTextObj_GetTextRenderMode(objeto) in (3, 7):
            return True
        matriz = pdfium_c.FS_MATRIX()
        if not pdfium_c.FPDFText_GetMatrix(textpage, indice, ctypes.byref(matriz)):
            return False
        escala = math.sqrt(abs(matriz.a * matriz.d - matriz.b * matriz.c))
        return pdfium_c.FPDFText_GetFontSize(textpage, indice) * escala < TAMANO_MIN_PT
    except Exception:
        return False


def _texto_util(texto: str) -> bool:
    """Texto suficiente (contrato: >50 chars) y sin basura de codificación."""
    limpio = texto.strip()
    if len(limpio) <= CHARS_TEXTO_NATIVO:
        return False
    # Capas rotas (ToUnicode dañado) producen U+FFFD o controles: no fiarse.
    raros = sum(1 for c in limpio if c == "�" or (ord(c) < 32 and c not in "\n\r\t")
                or "\ue000" <= c <= "\uf8ff")    # uso privado: fuente simbólica sin mapeo a Unicode
    return raros / len(limpio) < 0.05


def _rects_imagen(pagina_pdf: pdfium.PdfPage, ancho_pt: float, alto_pt: float
                  ) -> list[tuple[float, float, float, float]]:
    """Cajas de los objetos imagen en fracciones de página recortadas a [0, 1] (marco visual)."""
    salida = []
    try:
        for obj in pagina_pdf.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_IMAGE,)):
            try:
                izq, arriba, der, abajo = caja_visual(pagina_pdf, *obj.get_bounds())
            except Exception:
                continue
            x0, x1 = max(0.0, izq / ancho_pt), min(1.0, der / ancho_pt)
            y0, y1 = max(0.0, arriba / alto_pt), min(1.0, abajo / alto_pt)
            if x1 > x0 and y1 > y0:
                salida.append((x0, y0, x1, y1))
    except Exception:
        return []
    return salida


def _fraccion_imagen(pagina_pdf: pdfium.PdfPage, ancho_pt: float, alto_pt: float) -> float:
    """SUMA de las áreas de los objetos imagen sobre el área de la página (métrica histórica, sin unión)."""
    if ancho_pt * alto_pt <= 0:
        return 0.0
    return sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in _rects_imagen(pagina_pdf, ancho_pt, alto_pt))


def _analizar_imagenes(rects: list[tuple[float, float, float, float]]
                       ) -> tuple[float, float, float, np.ndarray | None]:
    """``(unión, mayor, grande, máscara)`` como fracciones de página.

    Las cajas se unen en una rejilla gruesa; las componentes conexas (con dilatación de 1 celda, para
    juntar un escaneo partido en tiras) se miden por las celdas realmente cubiertas. ``grande`` es el
    área de las componentes de al menos ``MIN_COMPONENTE``; ``máscara`` marca sus celdas (``None`` si
    no hay ninguna)."""
    if not rects:
        return 0.0, 0.0, 0.0, None
    n = REJILLA_IMAGEN
    mapa = np.zeros((n, n), np.uint8)
    for x0, y0, x1, y1 in rects:
        c0, c1 = int(x0 * n + 0.5), int(x1 * n + 0.5)
        f0, f1 = int(y0 * n + 0.5), int(y1 * n + 0.5)
        if c1 > c0 and f1 > f0:
            mapa[f0:f1, c0:c1] = 1
    union = int(mapa.sum())
    if union == 0:
        return 0.0, 0.0, 0.0, None
    cantidad, etiquetas = cv2.connectedComponents(cv2.dilate(mapa, np.ones((3, 3), np.uint8)), connectivity=8)
    areas = np.bincount(etiquetas[mapa > 0], minlength=cantidad)[1:]
    es_grande = areas >= MIN_COMPONENTE * n * n
    mascara = None
    if es_grande.any():
        mascara = (mapa > 0) & np.isin(etiquetas, np.flatnonzero(es_grande) + 1)
    total = float(n * n)
    return union / total, float(areas.max()) / total, float(areas[es_grande].sum()) / total, mascara


def _componentes_imagen(rects: list[tuple[float, float, float, float]]) -> tuple[float, float, float]:
    """``(unión, mayor, grande)``: ver ``_analizar_imagenes``."""
    return _analizar_imagenes(rects)[:3]


PPP_TINTA = 50                    # resolución a la que se mide la tinta de las imágenes
GRIS_TINTA = 200                  # por debajo de este gris (0-255) un píxel de imagen cuenta como tinta
TINTA_MAX = 0.008                 # tinta sin explicar (fracción del área grande) que aún deja la página nativa
MAX_IMAGENES_E2 = 64              # más objetos imagen que esto (mosaicos) no se miden: la página va a OCR


def _tinta_cruda(pagina_pdf: pdfium.PdfPage, ancho_pt: float, alto_pt: float, mascara: np.ndarray):
    """Tinta de las imágenes dentro de ``mascara`` (rejilla de celdas) a ``PPP_TINTA``.

    Devuelve ``(tinta, objetivo, imagenes, textos)`` con ``tinta`` y ``objetivo`` booleanas de la página a 50 ppp;
    ``imagenes``/``textos`` son lo necesario para restar el texto visible (``_restar_explicado``). ``None`` si la
    página está rotada, no hay imágenes, hay demasiadas o una no se puede decodificar."""
    if pagina_pdf.get_rotation() % 360 != 0:
        return None
    marco = marco_pagina(pagina_pdf)
    ancho_px = max(8, int(round(ancho_pt * PPP_TINTA / 72.0)))
    alto_px = max(8, int(round(alto_pt * PPP_TINTA / 72.0)))
    imagenes: list[tuple[int, object, tuple[float, float, float, float]]] = []
    textos: list[tuple[int, tuple[float, float, float, float]]] = []
    tipos = (pdfium_c.FPDF_PAGEOBJ_IMAGE, pdfium_c.FPDF_PAGEOBJ_TEXT)
    for orden, obj in enumerate(pagina_pdf.get_objects(filter=tipos)):
        try:
            if obj.type == pdfium_c.FPDF_PAGEOBJ_TEXT and (
                    not imagenes or pdfium_c.FPDFTextObj_GetTextRenderMode(obj.raw) in (3, 7)):
                continue    # antes de toda imagen no explica nada de ellas; 3 y 7: invisible
            izq, arriba, der, abajo = _caja_visual(*obj.get_bounds(), *marco)
            caja = (max(0.0, izq / ancho_pt), max(0.0, arriba / alto_pt), min(1.0, der / ancho_pt), min(1.0, abajo / alto_pt))
            if caja[2] <= caja[0] or caja[3] <= caja[1]:
                continue
            if obj.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
                imagenes.append((orden, obj, caja))
            else:
                textos.append((orden, caja))
        except Exception:
            continue
    if not imagenes or len(imagenes) > MAX_IMAGENES_E2:
        return None
    objetivo = cv2.resize(mascara.astype(np.uint8), (ancho_px, alto_px), interpolation=cv2.INTER_NEAREST) > 0
    tinta = np.zeros((alto_px, ancho_px), bool)
    if not objetivo.any():
        return tinta, objetivo, imagenes, textos
    for _, obj, (x0, y0, x1, y1) in imagenes:
        px0, py0 = int(x0 * ancho_px), int(y0 * alto_px)
        px1, py1 = max(px0 + 1, int(round(x1 * ancho_px))), max(py0 + 1, int(round(y1 * alto_px)))
        try:
            matriz = obj.get_bitmap(render=True, scale_to_original=False).to_numpy()
        except Exception:
            return None
        if matriz.ndim == 3:
            gris = matriz[:, :, :3].mean(axis=2)
            if matriz.shape[2] == 4:
                gris = np.where(matriz[:, :, 3] > 127, gris, 255)
        else:
            gris = matriz
        gris = cv2.resize(gris.astype(np.uint8), (px1 - px0, py1 - py0), interpolation=cv2.INTER_AREA)
        tinta[py0:py1, px0:px1] |= gris < GRIS_TINTA
    tinta &= objetivo
    return tinta, objetivo, imagenes, textos


def _restar_explicado(tinta: np.ndarray, imagenes: list, textos: list) -> None:
    """Borra de ``tinta`` (en sitio) lo que cubre texto visible dibujado DESPUÉS de la primera imagen."""
    alto_px, ancho_px = tinta.shape
    primera = imagenes[0][0]
    for orden, (x0, y0, x1, y1) in textos:
        area = (x1 - x0) * (y1 - y0)
        if orden < primera or any(
                o > orden and (min(x1, c[2]) - max(x0, c[0])) > 0 and (min(y1, c[3]) - max(y0, c[1])) > 0
                and (min(x1, c[2]) - max(x0, c[0])) * (min(y1, c[3]) - max(y0, c[1])) >= 0.5 * area
                for o, _, c in imagenes):
            continue        # bajo una imagen posterior (o antes de todas): no explica
        tinta[int(y0 * alto_px):int(math.ceil(y1 * alto_px)), int(x0 * ancho_px):int(math.ceil(x1 * ancho_px))] = False


def _tinta_sin_explicar(pagina_pdf: pdfium.PdfPage, ancho_pt: float, alto_pt: float,
                        mascara: np.ndarray) -> float | None:
    """Fracción del área de imagen grande SIN explicar que lleva tinta propia de la imagen.

    Una celda queda explicada si la cubre una caja de texto visible dibujado DESPUÉS de la imagen en el
    orden z (un texto bajo una imagen posterior está oculto y no explica nada: es un canal de inyección).
    La tinta se mide sobre los píxeles de las imágenes, no sobre el render de la página, para que
    las rayas y rellenos vectoriales de una tabla nativa no cuenten. ``None`` si no se puede medir."""
    medida = _tinta_cruda(pagina_pdf, ancho_pt, alto_pt, mascara)
    if medida is None:
        return None
    tinta, objetivo, imagenes, textos = medida
    total = int(np.count_nonzero(objetivo))
    if total == 0:
        return 0.0
    if np.count_nonzero(tinta) / total <= TINTA_MAX:
        return np.count_nonzero(tinta) / total        # ni el texto hace falta: casi no hay tinta
    _restar_explicado(tinta, imagenes, textos)
    return float(np.count_nonzero(tinta)) / total


def _hibrida_por_imagen(pagina_pdf: pdfium.PdfPage, ancho_pt: float, alto_pt: float) -> bool:
    """¿Las imágenes de la página traen texto que su capa nativa no tiene? (Si sí, va a OCR.)

    E1 (geometría, ~0.3 ms): suma de cajas < ``FRACCION_HIBRIDA`` o ninguna componente conexa de la unión
    llega a ``MIN_COMPONENTE`` (logos, sellos y firmas sueltos) → no.
    E2 (solo si E1 duda): tinta de la imagen grande que el texto visible posterior no explica;
    ``> TINTA_MAX`` → sí (un escaneo o un diagrama con texto); poca (membrete o marca de agua de fondo) → no."""
    if ancho_pt * alto_pt <= 0:
        return False
    rects = _rects_imagen(pagina_pdf, ancho_pt, alto_pt)
    if sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects) < FRACCION_HIBRIDA:
        return False
    mascara = _analizar_imagenes(rects)[3]
    if mascara is None:
        return False
    try:
        tinta = _tinta_sin_explicar(pagina_pdf, ancho_pt, alto_pt, mascara)
    except Exception:
        return True
    return tinta is None or tinta > TINTA_MAX


# Páginas nativas con imágenes: tres salidas (ver ``_plan_imagenes``). Con ``LEGERE_OCR_REGIONES=0`` rige la regla
# binaria de ``_hibrida_por_imagen``.
MIN_REGION = 0.10                 # componente de imagen (fracción de página) que se mide en busca de texto sin explicar
COBERTURA_ESCANEO = 0.50          # componentes con tinta sin explicar que cubren esto de la página: es un escaneo → OCR
MARGEN_REGION = 0.012             # margen (fracción del lado de la página) alrededor de la tinta de una región
MIN_TINTA_REGION_PX = 40          # píxeles (a 50 ppp) de tinta sin explicar por debajo de los cuales no hay región
MAX_REGIONES = 6                  # tope de recortes que se leen por página; con más, la página va entera a OCR


MAX_ALTO_BANDA = 0.15             # una región entera dentro de la franja superior/inferior de esta altura es membrete o pie
MAX_AREA_BANDA = 0.05            # ...y de poca área (fracción de la página); un diagrama grande al pie sí se lee
MIN_ASPECTO_REGION = 0.2         # lado corto / lado largo (en puntos) por debajo del cual es una tira lateral de adorno


def _regiones_activas() -> bool:
    return _entorno.booleano("LEGERE_OCR_REGIONES", True)


def _regiones_desde_ocr() -> bool:
    """Las páginas que la regla binaria mandaba a OCR completo NO pasan a regiones salvo que se pida (en la
    verificación independiente con olmOCR-bench su capa nativa mal ordenada perdía 8 pruebas de orden contra 2)."""
    return _entorno.booleano("LEGERE_OCR_REGIONES_DESDE_OCR", False)


def _es_mobiliario(caja: tuple[float, float, float, float], ancho_pt: float, alto_pt: float) -> bool:
    """¿La región es membrete, pie o tira lateral (logo con dirección, banda con lema) y no contenido?"""
    x0, y0, x1, y1 = caja
    w, h = (x1 - x0) * ancho_pt, (y1 - y0) * alto_pt
    if min(w, h) / max(w, h, 1e-9) < MIN_ASPECTO_REGION:
        return True
    en_banda = y1 <= MAX_ALTO_BANDA or y0 >= 1.0 - MAX_ALTO_BANDA
    return en_banda and (x1 - x0) * (y1 - y0) <= MAX_AREA_BANDA


def _plan_imagenes(pagina_pdf: pdfium.PdfPage, ancho_pt: float, alto_pt: float
                   ) -> tuple[str, list[tuple[float, float, float, float]]]:
    """Qué hacer con una página que tiene capa de texto: ``("nativa", [])``, ``("regiones", cajas)`` u ``("ocr", [])``.

    Para cada componente de imagen de al menos ``MIN_REGION`` de la página se mide la tinta que ningún texto visible
    explica. Sin tinta (logo claro, membrete o marca de agua de fondo) la componente no cuenta; con tinta, es una
    región con texto propio (diagrama, sello con texto). Si las regiones cubren ``COBERTURA_ESCANEO`` o más de la
    página es esencialmente un escaneo → OCR completo; si no, cada región es un recorte (caja de su tinta más margen,
    fracciones de página, origen arriba-izquierda) que ``api`` lee con el OCR normal y funde con el texto nativo.
    Si no se puede medir (página rotada, mosaico, imagen ilegible) rige la regla de antes: suma de cajas >=
    ``FRACCION_HIBRIDA`` con una componente grande → OCR."""
    if ancho_pt * alto_pt <= 0:
        return "nativa", []
    rects = _rects_imagen(pagina_pdf, ancho_pt, alto_pt)
    if not rects:
        return "nativa", []
    n = REJILLA_IMAGEN
    mapa = np.zeros((n, n), np.uint8)
    for x0, y0, x1, y1 in rects:
        c0, c1 = int(x0 * n + 0.5), int(x1 * n + 0.5)
        f0, f1 = int(y0 * n + 0.5), int(y1 * n + 0.5)
        if c1 > c0 and f1 > f0:
            mapa[f0:f1, c0:c1] = 1
    cantidad, etiquetas = cv2.connectedComponents(cv2.dilate(mapa, np.ones((3, 3), np.uint8)), connectivity=8)
    areas = np.bincount(etiquetas[mapa > 0], minlength=cantidad)[1:]
    grandes = np.flatnonzero(areas >= MIN_REGION * n * n) + 1
    if len(grandes) == 0:
        return "nativa", []
    suma = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects)
    respaldo = "ocr" if (suma >= FRACCION_HIBRIDA and (areas >= MIN_COMPONENTE * n * n).any()) else "nativa"
    try:
        medida = _tinta_cruda(pagina_pdf, ancho_pt, alto_pt, (mapa > 0) & np.isin(etiquetas, grandes))
    except Exception:
        return respaldo, []
    if medida is None:
        return respaldo, []
    tinta, objetivo, imagenes, textos = medida
    _restar_explicado(tinta, imagenes, textos)
    alto_px, ancho_px = tinta.shape
    regiones = []
    cobertura = 0.0
    for etiqueta in grandes:
        comp = cv2.resize(((etiquetas == etiqueta) & (mapa > 0)).astype(np.uint8), (ancho_px, alto_px),
                          interpolation=cv2.INTER_NEAREST) > 0
        mia = tinta & comp
        total = int(np.count_nonzero(comp))
        cuenta = int(np.count_nonzero(mia))
        if total == 0 or cuenta / total <= TINTA_MAX:
            continue
        cobertura += float(areas[etiqueta - 1]) / (n * n)
        ys, xs = np.nonzero(mia)
        if cuenta < MIN_TINTA_REGION_PX:
            continue
        # la caja de la tinta (percentiles 0.5 / 99.5: una mota suelta no agranda el recorte)
        x0, x1 = np.percentile(xs, 0.5) / ancho_px, (np.percentile(xs, 99.5) + 1) / ancho_px
        y0, y1 = np.percentile(ys, 0.5) / alto_px, (np.percentile(ys, 99.5) + 1) / alto_px
        regiones.append((max(0.0, x0 - MARGEN_REGION), max(0.0, y0 - MARGEN_REGION),
                         min(1.0, x1 + MARGEN_REGION), min(1.0, y1 + MARGEN_REGION)))
    if cobertura >= COBERTURA_ESCANEO or len(regiones) > MAX_REGIONES:
        return "ocr", []
    if not regiones:
        return "nativa", []
    if not _regiones_desde_ocr() and _hibrida_por_imagen(pagina_pdf, ancho_pt, alto_pt):
        return "ocr", []
    regiones = [r for r in regiones if not _es_mobiliario(r, ancho_pt, alto_pt)]
    if not regiones:
        return "nativa", []
    return "regiones", [tuple(round(float(v), 4) for v in r) for r in regiones]


def _fraccion_grande(pagina_pdf: pdfium.PdfPage, ancho_pt: float, alto_pt: float) -> float:
    """Fracción de la página cubierta por imágenes GRANDES (componentes de la unión; diagnóstico)."""
    if ancho_pt * alto_pt <= 0:
        return 0.0
    return _componentes_imagen(_rects_imagen(pagina_pdf, ancho_pt, alto_pt))[2]


MIN_LADO_CAJA_IMAGEN = 0.004     # fracción de la página: por debajo es una raya o un punto, no un logo
MAX_CAJAS_IMAGEN = 200           # tope por página (mosaicos de miles de teselas)


def _cajas_imagen(pagina_pdf: pdfium.PdfPage, ancho_pt: float, alto_pt: float) -> list[tuple[float, float, float, float]]:
    """Cajas de los objetos imagen de la página, en fracciones de página (origen arriba-izquierda, marco visual).

    Lista vacía si no hay o si pdfium falla: es información de ayuda y nunca corta la lectura."""
    if ancho_pt <= 0 or alto_pt <= 0:
        return []
    salida: list[tuple[float, float, float, float]] = []
    try:
        for obj in pagina_pdf.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_IMAGE,)):
            try:
                izq, arriba, der, abajo = caja_visual(pagina_pdf, *obj.get_bounds())
            except Exception:
                continue
            caja = (max(0.0, izq / ancho_pt), max(0.0, arriba / alto_pt), min(1.0, der / ancho_pt), min(1.0, abajo / alto_pt))
            if caja[2] - caja[0] >= MIN_LADO_CAJA_IMAGEN and caja[3] - caja[1] >= MIN_LADO_CAJA_IMAGEN:
                salida.append(tuple(round(v, 4) for v in caja))
                if len(salida) >= MAX_CAJAS_IMAGEN:
                    break
    except Exception:
        return []
    return salida


class ImagenNativa(np.ndarray):
    """Imagen BGR de una página NATIVA + las reglas vectoriales de la página (px).

    ``reglas_px``: cajas ``(x0, y0, x1, y1)`` en píxeles de ESTA imagen de las líneas
    dibujadas en el PDF (``reglas_nativas``). Las lee ``salidas.estructura_tabla``
    para derivar las celdas de una tabla con bordes sin pasar por la morfología. Es un
    ndarray normal para todo lo demás; una vista recortada o de otra forma pierde las
    reglas (sus coordenadas dejarían de valer).
    """

    reglas_px: tuple = ()

    def __array_finalize__(self, obj) -> None:
        mismas = getattr(obj, "shape", None) == self.shape
        self.reglas_px = getattr(obj, "reglas_px", ()) if mismas else ()


def _con_reglas(imagen: np.ndarray, pagina_pdf: pdfium.PdfPage, zoom: float) -> np.ndarray:
    """Adjunta a ``imagen`` las reglas vectoriales de la página (o la devuelve igual)."""
    from .reglas_nativas import extraer_reglas
    ancho_pt, alto_pt = pagina_pdf.get_size()
    reglas = extraer_reglas(pagina_pdf, ancho_pt, alto_pt)
    if not reglas:
        return imagen
    salida = imagen.view(ImagenNativa)
    salida.reglas_px = tuple((x0 * zoom, y0 * zoom, x1 * zoom, y1 * zoom)
                             for x0, y0, x1, y1 in reglas)
    return salida


def _renderizar_por_ruta(ruta: str, indice: int, zoom: float,
                         password: str | None = None,
                         con_reglas: bool = False) -> np.ndarray:
    """Render autocontenido (reabre el documento): cargador perezoso thread-safe.

    ``con_reglas`` (páginas nativas): devuelve una ``ImagenNativa`` con las líneas
    vectoriales de la página, para las tablas con bordes.
    """
    with _BLOQUEO_PDFIUM:
        _cerrar_pendientes()
        doc = _abrir(Path(ruta), password)
        try:
            verificar_contenido(ruta, indice, password)
            try:
                pagina_pdf = doc[indice]
            except Exception as exc:
                raise IngestaError(
                    f"no se pudo abrir la página {indice} de '{ruta}': {exc}") from exc
            try:
                imagen = _renderizar(pagina_pdf, zoom,
                                     origen=f"página {indice} de '{ruta}'",
                                     fuente=(ruta, indice, password))
                return _con_reglas(imagen, pagina_pdf, zoom) if con_reglas else imagen
            except IngestaError:
                raise
            except Exception as exc:
                raise IngestaError(
                    f"página {indice} de '{ruta}' irrenderizable: {exc}") from exc
            finally:
                pagina_pdf.close()
        finally:
            doc.close()


# Modos de bitmap de pdfium distintos de BGR que sabemos convertir.
_CONVERSION_A_BGR = {
    "BGRA": cv2.COLOR_BGRA2BGR,
    "BGRX": cv2.COLOR_BGRA2BGR,
    "L": cv2.COLOR_GRAY2BGR,
}


def _pixeles_imagenes(pagina_pdf: pdfium.PdfPage,
                      fuente: tuple[str, int, str | None] | None = None) -> int:
    """Suma de ancho·alto DECLARADOS de los objetos imagen de la página.

    Sale de los metadatos del objeto (pdfium no decodifica nada). Si el tope está
    desactivado ni se recorren los objetos. Un objeto sin metadatos legibles se
    ignora: el render ya degrada por su cuenta las imágenes rotas. Con ``fuente``
    (ruta, índice, contraseña) suma además lo que pdfium no lista
    (``_pixeles_fuera_de_pdfium``).
    """
    from .. import limites
    if limites.max_pixeles_pagina() <= 0:
        return 0
    total = 0
    for obj in pagina_pdf.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_IMAGE,)):
        try:
            meta = obj.get_metadata()
        except Exception:
            continue
        total += max(0, meta.width) * max(0, meta.height)
    if fuente is not None:
        total += _pixeles_fuera_de_pdfium(*fuente)
    return total


# Tope de objetos que recorre el conteo de imágenes fuera de pdfium: una página
# legítima usa decenas; un grafo de recursos desmesurado es entrada hostil.
_MAX_OBJETOS_RECURSOS = 100_000
# Abrir con QPDF cuesta ~24 ms en un PDF de 428 páginas (la xref): se miden 32
# páginas por apertura y se guardan solo los enteros (ningún archivo queda abierto).
# Lo protege _BLOQUEO_PDFIUM, que tienen tomado todos los que abren páginas.
_VENTANA_FUERA_DE_PDFIUM = 32
_DOCS_MEDIDOS_MAX = 8
_MEDIDAS_FUERA_DE_PDFIUM: OrderedDict[tuple, _MedidasQpdf] = OrderedDict()
_GRAFO_HOSTIL = -1
# Veredictos del presupuesto de contenido (además de un trabajo >= 0).
_CONTENIDO_EXCEDE = -1
_CONTENIDO_NO_MEDIBLE = -2
_CONTENIDO_DOC_AGOTADO = -3        # el documento ya gastó su presupuesto: ni se mide
# Copia descifrada del último PDF cifrado medido (QPDF entrega los flujos crudos cifrados).
_DESCIFRADO: dict[tuple, bytes] = {}


@dataclass
class _MedidasQpdf:
    """Lo medido con QPDF de un documento: px fuera de pdfium y trabajo del contenido por página."""
    pixeles: dict[int, int] = field(default_factory=dict)
    contenido: dict[int, tuple[int, int]] = field(default_factory=dict)   # (trabajo, acumulado)
    acumulado: int = 0
    # Fuentes de texto por página: (nombres sin mapeo a Unicode fiable, cuántas SÍ lo tienen); ver _fuentes_sin_unicode.
    fuentes: dict[int, tuple[frozenset, int]] = field(default_factory=dict)
    # Memorias por objeto compartido (objgen), válidas para todo el documento: clase de cada fuente, lo que costaría
    # la poda de QPDF desde cada diccionario de recursos y los bytes de cada forma (ver _poda_acotada).
    memo: dict = field(default_factory=dict)
    # Páginas cuyas anotaciones se ignoran (ni se miden ni pdfium las dibuja): ver _anotaciones_acotadas.
    sin_anotaciones: set = field(default_factory=set)
    # Contenido opcional (capas) por página: None (nada apagado), ``capas.VeredictoCapas`` o ``capas.INDETERMINADO``.
    capas: dict = field(default_factory=dict)


def _medidas_documento(ruta: str | Path, indice: int,
                       password: str | None = None) -> _MedidasQpdf:
    """Medidas QPDF del documento con ``indice`` incluido (una apertura por ventana)."""
    try:
        estado = os.stat(ruta)
        clave = (os.path.abspath(ruta), estado.st_size, estado.st_mtime_ns, password)
    except OSError:
        clave = None
    medidas = _MEDIDAS_FUERA_DE_PDFIUM.get(clave) if clave else None
    if medidas is None or indice not in medidas.pixeles:
        if medidas is None:
            medidas = _MedidasQpdf()
            if clave is not None:
                _MEDIDAS_FUERA_DE_PDFIUM[clave] = medidas
                while len(_MEDIDAS_FUERA_DE_PDFIUM) > _DOCS_MEDIDOS_MAX:
                    _MEDIDAS_FUERA_DE_PDFIUM.popitem(last=False)
        _medir_ventana(ruta, indice, password, medidas, clave)
    if clave in _MEDIDAS_FUERA_DE_PDFIUM:
        _MEDIDAS_FUERA_DE_PDFIUM.move_to_end(clave)
    return medidas


def verificar_contenido(ruta: str | Path, indice: int, password: str | None = None) -> None:
    """Presupuesto del contenido de la página ANTES de que pdfium la abra (``SeguridadError``).

    pdfium analiza el flujo de contenido al cargar la página: cualquier camino que haga
    ``doc[indice]`` sobre un PDF no confiable debe llamar esto antes. El trabajo se mide
    con QPDF (``ingesta.presupuesto``), sin descomprimir más allá del tope. Si QPDF no
    puede abrir o medir el archivo, la página se rechaza: sin medir no se abre.
    """
    from .. import limites
    from . import capas
    tope = limites.max_contenido_pagina()
    if tope <= 0:
        return
    origen = f"página {indice} de '{ruta}'"
    # las cachés de medidas son globales: el candado (reentrante) aunque quien llama no lo tenga
    with _BLOQUEO_PDFIUM:
        medidas = _medidas_documento(ruta, indice, password)
        trabajo, acumulado = medidas.contenido.get(indice, (_CONTENIDO_NO_MEDIBLE, 0))
        explosiva = medidas.capas.get(indice) == capas.EXPLOSIVO
    if explosiva:
        raise limites.SeguridadError(
            f"{origen}: su contenido opcional trae una expresión /VE de crecimiento exponencial (pdfium la evalúa "
            f"sin memoria al dibujar: minutos u horas por página)")
    if trabajo == _CONTENIDO_NO_MEDIBLE:
        raise limites.SeguridadError(
            f"{origen}: QPDF no pudo medir su flujo de contenido; no se abre sin medir "
            f"({limites.VAR_MAX_CONTENIDO_PAGINA}=0 desactiva el presupuesto)")
    if trabajo != _CONTENIDO_DOC_AGOTADO:
        limites.verificar_contenido_pagina(tope + 1 if trabajo == _CONTENIDO_EXCEDE else trabajo,
                                           origen=origen, tope=tope)
    try:
        bytes_archivo = os.path.getsize(ruta)
    except OSError:
        bytes_archivo = 0
    limites.verificar_contenido_documento(acumulado, bytes_archivo, origen=origen)
    if trabajo == _CONTENIDO_DOC_AGOTADO:          # sin medida no se abre, cambie o no el tope
        raise limites.SeguridadError(
            f"{origen}: el documento agotó su presupuesto de contenido antes de esta página")


@contextlib.contextmanager
def pagina_validada(ruta: str | Path, indice: int, password: str | None = None):
    """Página ``indice`` de ``ruta`` abierta con los límites de la ingesta y el candado de pdfium.

    Para los caminos fuera de la ingesta que abren páginas de un PDF del usuario (figuras,
    anonimización, servicio): tope de bytes, presupuesto de contenido ANTES de abrir la
    página y el mismo ``_BLOQUEO_PDFIUM``. El documento se cierra al salir del ``with``.
    """
    from .. import limites
    ruta = Path(ruta)
    try:
        limites.verificar_bytes(ruta.stat().st_size, origen=f"archivo '{ruta}'")
    except OSError as exc:
        raise IngestaError(f"no se pudo consultar el tamaño de '{ruta}': {exc}") from exc
    with _BLOQUEO_PDFIUM:
        doc = _abrir(ruta, password)
        try:
            if not 0 <= indice < len(doc):
                raise IngestaError(f"la página {indice} no existe en '{ruta}'")
            verificar_contenido(ruta, indice, password)
            pagina = doc[indice]
            try:
                yield pagina
            finally:
                pagina.close()
        finally:
            doc.close()


def _pixeles_fuera_de_pdfium(ruta: str | Path, indice: int,
                             password: str | None = None) -> int:
    """Px DECLARADOS de imágenes que pdfium decodifica sin listarlas como objetos.

    ``get_objects`` no ve la ``/SMask`` ni la ``/Mask`` de una imagen, ni lo que
    dibujan un patrón de mosaico, un glifo Type3, el grupo de una máscara suave
    (``ExtGState``) o la apariencia de una anotación. Se recorren con pikepdf los
    recursos que la página USA (``remove_unreferenced_resources`` poda en memoria
    el diccionario que comparten todas las páginas de algunos productores), cada
    imagen una vez. Las imágenes en línea (``BI … EI``) de esos flujos auxiliares
    no se cuentan: medirlas obliga a descomprimir flujos que pdfium quizá ni use.
    Si QPDF no abre o no recorre el archivo se devuelve 0 (pdfium tolera archivos
    que QPDF no y una página nunca se pierde por este conteo).
    """
    from .. import limites
    with _BLOQUEO_PDFIUM:
        pixeles = _medidas_documento(ruta, indice, password).pixeles.get(indice, 0)
    if pixeles == _GRAFO_HOSTIL:
        raise limites.SeguridadError(
            f"página {indice} de '{ruta}': usa más de {_MAX_OBJETOS_RECURSOS} objetos "
            f"de recursos; posible PDF hostil")
    return pixeles


def abrir_pikepdf(origen, password: str | None, **opciones):
    """``pikepdf.open`` con contraseña tolerante a Latin-1.

    En el cifrado R<=4 la contraseña viaja como bytes PDFDoc/Latin-1; pikepdf manda un ``str`` como UTF-8 y rechaza
    ('invalid password') una contraseña con acentos que pdfium sí acepta. Si falla, se reintenta con sus bytes Latin-1.
    """
    import pikepdf
    try:
        return pikepdf.open(origen, password=password or "", **opciones)
    except pikepdf.PasswordError:
        if not isinstance(password, str) or not password or password.isascii():
            raise
        try:
            clave = password.encode("latin-1")
        except UnicodeEncodeError:
            clave = None
        if clave is None:
            raise                         # la PasswordError original, no un UnicodeEncodeError
        return pikepdf.open(origen, password=clave, **opciones)


def _abrir_qpdf(ruta: str | Path, password: str | None, clave):
    """Abre con pikepdf; si está cifrado, una copia descifrada en memoria (cacheada)."""
    import io

    import pikepdf

    from .estructura import verificar
    verificar(ruta)                     # QPDF también infla el /XRef y el /ObjStm del catálogo al abrir
    if clave is not None and clave in _DESCIFRADO:
        return pikepdf.open(io.BytesIO(_DESCIFRADO[clave]), inherit_page_attributes=False)
    # Sin empujar los atributos heredados a las páginas: eso recorre el árbol con ``getAllPages`` de QPDF,
    # que analiza las anotaciones de TODO el documento (ver _paginas_qpdf). /Resources heredado: _recursos_heredados.
    pdf = abrir_pikepdf(ruta, password, inherit_page_attributes=False)
    if not pdf.is_encrypted:
        return pdf
    try:
        buf = io.BytesIO()
        pdf.save(buf, encryption=False, compress_streams=False,
                 stream_decode_level=pikepdf.StreamDecodeLevel.none)
    finally:
        pdf.close()
    _DESCIFRADO.clear()
    if clave is not None:
        _DESCIFRADO[clave] = buf.getvalue()
    return pikepdf.open(io.BytesIO(buf.getvalue()), inherit_page_attributes=False)


# Nodos del árbol de páginas que se examinan como mucho por ventana (un /Kids hostil de millones de entradas).
_MAX_NODOS_PAGINAS = 1_000_000


def _paginas_qpdf(pdf, hasta: int) -> list:
    """Las primeras ``hasta`` páginas (objetos) en el orden de pdfium, sin ``pdf.pages``.

    ``pdf.pages`` (``getAllPages`` de QPDF) recorre las anotaciones de todas las páginas: con un /Annots
    compartido de 300 000 referencias, 81 s y GB solo para abrir. Aquí, como pdfium: un nodo con /Kids
    (arreglo) es intermedio y se visita una vez (ciclos); los demás diccionarios son páginas.
    """
    from pikepdf import Array, Dictionary
    paginas: list = []
    vistos: set = set()
    examinados = 0
    pila = [iter([pdf.Root.get("/Pages")])]
    while pila and len(paginas) < hasta and examinados < _MAX_NODOS_PAGINAS:
        nodo = next(pila[-1], None)
        if nodo is None:
            pila.pop()
            continue
        examinados += 1
        if not isinstance(nodo, Dictionary):
            continue
        hijos = nodo.get("/Kids")
        if isinstance(hijos, Array):
            clave = nodo.objgen
            if clave != (0, 0):
                if clave in vistos:
                    continue
                vistos.add(clave)
            if len(pila) < 1024:
                pila.append(iter(hijos))
            continue
        paginas.append(nodo)
    return paginas


def _medir_ventana(ruta: str | Path, indice: int, password: str | None,
                   medidas: _MedidasQpdf, clave=None) -> None:
    """Mide ``indice`` y las páginas siguientes con UNA apertura de QPDF.

    Primero el presupuesto de contenido (incremental, con tope); el conteo de px solo
    corre si el contenido cabe, porque la poda de recursos de QPDF descomprime el
    contenido entero.
    """
    from .. import limites
    from .presupuesto import Excede, Medidor
    tope = limites.max_contenido_pagina()
    try:
        bytes_archivo = os.path.getsize(ruta)
    except OSError:
        bytes_archivo = 0
    tope_doc = limites.tope_contenido_documento(bytes_archivo)
    medidas.memo["tope_poda_doc"] = tope_doc        # mismo presupuesto para lo que la poda de QPDF re-analiza
    medidas.pixeles.setdefault(indice, 0)
    medidas.contenido.setdefault(indice, (_CONTENIDO_NO_MEDIBLE, medidas.acumulado))
    try:
        pdf = _abrir_qpdf(ruta, password, clave)
    except Exception:
        return
    try:
        import pikepdf
        paginas = _paginas_qpdf(pdf, indice + _VENTANA_FUERA_DE_PDFIUM)
        medidor = Medidor(tope) if tope > 0 else None
        evaluadores: list = []                   # el evaluador de capas del documento, creado al primer uso
        for j in range(indice, min(len(paginas), indice + _VENTANA_FUERA_DE_PDFIUM)):
            if j in medidas.pixeles and j != indice:
                continue
            cabe = True
            try:
                con_anotaciones = _anotaciones_acotadas(paginas[j], medidas)
            except Exception:
                con_anotaciones = True           # ilegibles: las mide (y rechaza) el presupuesto, como antes
            if not con_anotaciones:
                medidas.sin_anotaciones.add(j)
            if medidor is not None:
                if tope_doc and medidas.acumulado > tope_doc:
                    trabajo = _CONTENIDO_DOC_AGOTADO
                else:
                    try:
                        obj = paginas[j]
                        trabajo = medidor.pagina(obj, _recursos_heredados(obj), con_anotaciones)
                    except Excede:
                        trabajo = _CONTENIDO_EXCEDE
                    except Exception:
                        trabajo = _CONTENIDO_NO_MEDIBLE
                medidas.acumulado += tope + 1 if trabajo == _CONTENIDO_EXCEDE else max(0, trabajo)
                medidas.contenido[j] = (trabajo, medidas.acumulado)
                cabe = trabajo >= 0 and not (tope_doc and medidas.acumulado > tope_doc)
            podados = None
            try:
                props_originales = _recursos_heredados(paginas[j]).get("/Properties")
            except Exception:
                props_originales = None
            try:
                if cabe:
                    medidas.pixeles[j], podados = _pixeles_pagina_qpdf(pikepdf.Page(paginas[j]), medidas.memo,
                                                                       con_anotaciones)
                else:
                    medidas.pixeles[j] = 0
            except limites.SeguridadError:
                medidas.pixeles[j] = _GRAFO_HOSTIL
            except Exception:
                medidas.pixeles[j] = 0
            if cabe and j not in medidas.fuentes:
                try:
                    obj = paginas[j]
                    medidas.fuentes[j] = _fuentes_sin_unicode(
                        obj, podados if podados is not None else _recursos_heredados(obj), medidas.memo)
                except Exception:
                    medidas.fuentes[j] = (frozenset(), 0)
            if j not in medidas.capas:
                medidas.capas[j] = _analizar_capas(pdf, paginas[j], props_originales, podados, evaluadores)
    except Exception:
        pass
    finally:
        pdf.close()


# Colecciones de caracteres Adobe cuyos CID pdfium sabe pasar a Unicode sin ToUnicode.
_ORDENES_CID_CONOCIDOS = frozenset({"Japan1", "GB1", "CNS1", "Korea1", "KR"})
_MAX_FUENTES_REVISADAS = 400


_MAX_TOUNICODE_LEIDO = 1 << 16


def _tounicode_con_mapeos(tu) -> bool:
    """¿El ``/ToUnicode`` trae al menos un mapeo (``bfchar``/``bfrange``)? Uno vacío o que no es un CMap deja a pdfium
    leyendo los códigos como Unicode (GID desplazado: letras plausibles, falsas). Lectura acotada (sin bombas de
    descompresión); si no se puede leer con seguridad, se da por bueno."""
    import zlib

    import pikepdf
    try:
        filtro = tu.get("/Filter")
        if isinstance(filtro, pikepdf.Array) and len(filtro) == 1:
            filtro = filtro[0]
        crudo = bytes(tu.read_raw_bytes())
        if filtro is None:
            datos = crudo[:_MAX_TOUNICODE_LEIDO]
        elif str(filtro) in ("/FlateDecode", "/Fl") and tu.get("/DecodeParms") is None:
            datos = zlib.decompressobj().decompress(crudo, _MAX_TOUNICODE_LEIDO)
        else:
            return True
        return b"beginbfchar" in datos or b"beginbfrange" in datos
    except Exception:
        return True


def _clase_fuente(fuente) -> tuple[bool, str]:
    """``(fiable, nombre base)`` de un diccionario de fuente: ¿sus códigos llegan a Unicode sin ambigüedad?

    No fiable: Type0 con codificación Identity (o CMap incrustado) y sin ``/ToUnicode``, y Type3 sin
    ``/ToUnicode``: sus códigos son índices de glifo o de un subconjunto, y pdfium entrega basura
    plausible (letras desplazadas) que ninguna comprobación de caracteres rotos detecta.
    """
    import pikepdf
    nombre = str(fuente.get("/BaseFont", "") or "")
    nombre = nombre[1:] if nombre.startswith("/") else nombre
    if len(nombre) > 7 and nombre[6] == "+" and nombre[:6].isalpha() and nombre[:6].isupper():
        nombre = nombre[7:]
    tu = fuente.get("/ToUnicode")
    if tu is not None:
        return _tounicode_con_mapeos(tu), nombre
    subtipo = str(fuente.get("/Subtype", ""))
    if subtipo == "/Type3":
        return False, nombre
    if subtipo != "/Type0":
        return True, nombre
    codificacion = fuente.get("/Encoding")
    if isinstance(codificacion, pikepdf.Name) and str(codificacion) not in ("/Identity-H", "/Identity-V"):
        return True, nombre                          # CMap predefinido (UniJIS-..., GBK-EUC-H, ...)
    try:
        orden = str(fuente["/DescendantFonts"][0]["/CIDSystemInfo"]["/Ordering"])
        if orden in _ORDENES_CID_CONOCIDOS:
            return True, nombre
    except Exception:
        pass
    return False, nombre


# Nombre imposible en un PDF: marca la página cuyas fuentes no se pudieron revisar todas (más de
# _MAX_FUENTES_REVISADAS); su capa nativa no se certifica y la página va a OCR (ver _capa_sin_unicode).
FUENTES_DESBORDADAS = "\x00desborde"


def _fuentes_sin_unicode(pagina_obj, recursos, memo: dict | None = None) -> tuple[frozenset, int]:
    """Fuentes de texto de una página (y de sus formularios, 2 niveles): ``(sin Unicode fiable, n fiables)``.

    Acotado: a lo sumo ``_MAX_FUENTES_REVISADAS`` fuentes y ``_MAX_FORMAS_PODA`` formularios (antes el tope solo se
    miraba entre diccionarios: uno de 200 000 fuentes se clasificaba entero). Si hay más, ``(FUENTES_DESBORDADAS,
    0)``: la página va a OCR. La clase de cada fuente indirecta se recuerda en ``memo`` (la comparten las páginas).
    """
    malas: set[str] = set()
    buenas = 0
    vistos: set = set()
    pendientes = [(recursos, 0)] if recursos is not None else []
    revisadas = formas = 0
    clases = memo.setdefault("clase_fuente", {}) if memo is not None else {}
    desborde = (frozenset({FUENTES_DESBORDADAS}), 0)
    while pendientes:
        rec, nivel = pendientes.pop()
        try:
            fuentes = rec.get("/Font")
            if fuentes is not None:
                # len() antes que items(): no se materializa un diccionario gigante (el de la página ya viene
                # podado; uno de un formulario anidado puede no estarlo)
                if len(fuentes) > _MAX_NOMBRES_PODA:
                    return desborde
                for _nombre, f in list(fuentes.items()):
                    clave = f.objgen if getattr(f, "is_indirect", False) else None
                    if clave is not None:
                        if clave in vistos:
                            continue
                        vistos.add(clave)
                    revisadas += 1
                    if revisadas > _MAX_FUENTES_REVISADAS:
                        return desborde
                    if clave is not None and clave in clases:
                        fiable, nombre = clases[clave]
                    else:
                        fiable, nombre = _clase_fuente(f)
                        if clave is not None:
                            clases[clave] = (fiable, nombre)
                    if fiable:
                        buenas += 1
                    else:
                        malas.add(nombre)
            if nivel < 2:
                xobj = rec.get("/XObject")
                if xobj is not None:
                    if len(xobj) > _MAX_NOMBRES_PODA:
                        return desborde
                    for _nombre, x in list(xobj.items()):
                        if str(x.get("/Subtype", "")) == "/Form" and x.get("/Resources") is not None:
                            if getattr(x, "is_indirect", False):
                                if x.objgen in vistos:
                                    continue
                                vistos.add(x.objgen)
                            formas += 1
                            if formas > _MAX_FORMAS_PODA:
                                return desborde
                            pendientes.append((x.get("/Resources"), nivel + 1))
        except Exception:
            continue
    return frozenset(malas), buenas


# Fracción de caracteres muestreados en fuentes sin Unicode fiable a partir de la cual la capa nativa no se usa.
FRACCION_FUENTE_SIN_UNICODE = 0.30
_MUESTRA_FUENTES = 240
VAR_CAPA_SIN_UNICODE = "LEGERE_CAPA_SIN_UNICODE"     # =1 conserva la capa nativa aunque sus fuentes no tengan Unicode


_MAX_ANOTACIONES_CAPAS = 10_000


def _analizar_capas(pdf, pagina_obj, props_originales, podados, evaluadores: list):
    """Veredicto de contenido opcional de una página medida con QPDF (ver ``ingesta.capas``)."""
    import pikepdf

    from . import capas
    try:
        if not evaluadores:
            evaluadores.append(capas.EvaluadorCapas(pdf.Root))
        recursos = podados if podados is not None else _recursos_heredados(pagina_obj)
        veredicto = capas.analizar_pagina(props_originales, recursos, evaluadores[0])
        # el render también evalúa el /OC de las anotaciones: solo interesa si alguno es explosivo
        anotaciones = pagina_obj.get("/Annots")
        if isinstance(anotaciones, pikepdf.Array):
            for k in range(min(len(anotaciones), _MAX_ANOTACIONES_CAPAS)):
                anotacion = anotaciones[k]
                if isinstance(anotacion, pikepdf.Dictionary) and anotacion.get("/OC") is not None:
                    evaluadores[0].visible(anotacion.get("/OC"))
        return veredicto
    except capas.VeExplosiva:
        return capas.EXPLOSIVO
    except Exception:
        return capas.INDETERMINADO


_SIN_MEDIR = object()


def _filtro_capas(ruta: str | Path, indice: int, password: str | None, pagina_pdf):
    """Filtro de texto en capas apagadas para la página abierta, o None si no tiene ninguna.

    Lanza ``capas.CapaIndeterminada`` si no se puede decidir (la página debe leerse por OCR). Requiere
    ``_BLOQUEO_PDFIUM`` tomado.
    """
    from . import capas
    veredicto = _medidas_documento(ruta, indice, password).capas.get(indice, _SIN_MEDIR)
    if veredicto is None:
        return None
    if veredicto in (capas.INDETERMINADO, capas.EXPLOSIVO):
        raise capas.CapaIndeterminada("contenido opcional no analizable")
    return capas.FiltroCapas(pagina_pdf, None if veredicto is _SIN_MEDIR else veredicto)


def _capa_sin_unicode(ruta: str | Path, indice: int, password: str | None, pagina_pdf) -> bool:
    """¿El texto nativo sale de fuentes sin mapeo fiable a Unicode (texto «cifrado» por desplazamiento de glifos)?

    Estas páginas se leen por OCR: lo que pdfium entrega es plausible pero falso (``Condition`` pasa a ``&RQGLWLRQ``).
    """
    if os.environ.get(VAR_CAPA_SIN_UNICODE, "").strip() == "1":
        return False
    malas, buenas = _medidas_documento(ruta, indice, password).fuentes.get(indice, (frozenset(), 0))
    if not malas:
        return False
    if FUENTES_DESBORDADAS in malas:
        _log.warning("página %d: más de %d fuentes o formularios; la capa nativa no se certifica y la página "
                     "va a OCR (posible PDF hostil)", indice, _MAX_FUENTES_REVISADAS)
        return True
    if buenas == 0:
        return True
    try:
        textpage = pagina_pdf.get_textpage()
    except Exception:
        return False
    try:
        n = textpage.count_chars()
        if n <= 0:
            return False
        paso = max(1, n // _MUESTRA_FUENTES)
        total = malos = 0
        buf = ctypes.create_string_buffer(128)
        banderas = ctypes.c_int()
        for i in range(0, n, paso):
            if chr(pdfium_c.FPDFText_GetUnicode(textpage, i)).isspace():
                continue
            largo = pdfium_c.FPDFText_GetFontInfo(textpage, i, buf, 128, ctypes.byref(banderas))
            if largo <= 0:
                continue
            nombre = buf.value.decode("latin-1")
            if len(nombre) > 7 and nombre[6] == "+":
                nombre = nombre[7:]
            total += 1
            malos += nombre in malas
        return total > 0 and malos / total >= FRACCION_FUENTE_SIN_UNICODE
    except Exception:
        return False
    finally:
        textpage.close()


# Topes de la poda de recursos de QPDF (``remove_unreferenced_resources``). QPDF copia los diccionarios /Font y
# /XObject de la página enteros y analiza el contenido de TODAS las formas alcanzables desde /XObject, las use o no
# la página, sin presupuesto: con un diccionario compartido gigante o una forma no usada con una bomba Flate, cada
# página costaba sin tope (medido: 1.8 s/pág con 200 000 fuentes; 40 s/pág con una forma no usada de 200 MB en un
# PDF de 410 KB). Si lo que QPDF recorrería no cabe, se poda por nombres (``_recursos_por_nombres``).
# Máximos medidos en ~2 000 páginas reales.
_MAX_ENTRADAS_PODA = 4096            # entradas de todas las categorías de /Resources (página y formas alcanzables)
_MAX_FORMAS_PODA = 1024              # formas alcanzables desde /XObject
_MAX_BYTES_PODA = 16 * 1024 * 1024   # bytes descomprimidos de esas formas
# Nombres distintos en el contenido de la página que la poda propia busca en los diccionarios.
_MAX_NOMBRES_PODA = 16384
_RE_NOMBRE_PDF = re.compile(rb"/([^\x00\t\n\x0c\r ()<>\[\]{}/%]*)")


# Costo de cada entrada de /Font o /XObject que QPDF copia, en bytes equivalentes de contenido de forma.
_COSTO_ENTRADA_PODA = 64


# Anotaciones: pdfium crea y dibuja CADA referencia de /Annots, y la medición las recorría todas en cada
# página. Un /Annots compartido de 300 000 referencias a la misma anotación (2.1 MB): 16 s de render por
# página y 88.6 s con 6.9 GB solo para medir la primera ventana de QPDF. Cada referencia cuesta una
# invocación contra el MISMO presupuesto del documento que la poda (razón × bytes del archivo, piso: una
# página); más de ``_MAX_ANOTACIONES_PAGINA`` en una página o el presupuesto agotado: las anotaciones de esa
# página se ignoran (ni se miden ni se dibujan; el texto nativo no las usa) y se avisa una vez por documento.
_MAX_ANOTACIONES_PAGINA = 2048


def _anotaciones_acotadas(pagina_obj, medidas: _MedidasQpdf) -> bool:
    """True si las anotaciones de la página caben (y se cobran); False = ignorarlas. ``len()`` sin recorrerlas."""
    from pikepdf import Array

    from .presupuesto import COSTO_INVOCACION
    anotaciones = pagina_obj.get("/Annots")
    n = len(anotaciones) if isinstance(anotaciones, Array) else 0
    if not n:
        return True
    memo = medidas.memo
    tope_doc = memo.get("tope_poda_doc", 0)
    gastado = memo.get("anotaciones_gastadas", 0) + n * COSTO_INVOCACION
    if n <= _MAX_ANOTACIONES_PAGINA and not (tope_doc and gastado > tope_doc):
        memo["anotaciones_gastadas"] = gastado
        return True
    if not memo.get("aviso_anotaciones"):
        memo["aviso_anotaciones"] = True
        _log.warning("anotaciones desmesuradas (%d en una página; tope %d por página y el presupuesto del "
                     "documento): se ignoran en las páginas que no caben", n, _MAX_ANOTACIONES_PAGINA)
    return False


def dibujar_anotaciones(ruta: str | Path, indice: int, password: str | None = None) -> bool:
    """False si la ingesta ignora las anotaciones de esa página (``_anotaciones_acotadas``): no dibujarlas."""
    with _BLOQUEO_PDFIUM:
        return indice not in _medidas_documento(ruta, indice, password).sin_anotaciones


def _poda_acotada(recursos, memo: dict | None) -> tuple[bool, int]:
    """``(cabe, costo)``: ¿lo que recorrería la poda de QPDF desde ``recursos`` cabe en los topes de UNA página?

    ``costo`` (bytes de las formas + ``_COSTO_ENTRADA_PODA`` por entrada) es lo que QPDF vuelve a analizar en CADA
    página que se poda así; ``_pixeles_pagina_qpdf`` lo suma contra el presupuesto del documento. El resultado depende
    solo del grafo de recursos (no de la página): se recuerda por diccionario indirecto, así un ``/Resources``
    compartido se mide una vez por documento. Los bytes de cada forma, igual (por objeto).
    """
    from pikepdf import Dictionary, Name, Stream
    from .presupuesto import Medidor
    memo = {} if memo is None else memo
    por_recursos = memo.setdefault("poda", {})
    bytes_forma = memo.setdefault("bytes_forma", {})
    clave = recursos.objgen if isinstance(recursos, Dictionary) and recursos.objgen != (0, 0) else None
    if clave is not None and clave in por_recursos:
        return por_recursos[clave]
    entradas = formas = total = 0
    decodificador = Medidor(_MAX_BYTES_PODA)
    vistos: set = set()
    pila = [recursos]
    cabe = True
    while pila and cabe:
        rec = pila.pop()
        if not isinstance(rec, Dictionary):
            continue
        # todas las categorías, no solo /Font y /XObject: _copia_recursos copia cada una y _pixeles_grafo recorre
        # /Pattern y /ExtGState enteros (re-ataque: /Pattern compartido de 99 000 entradas, 0.73 s/pág)
        for _categoria, grupo in rec.items():
            if isinstance(grupo, Dictionary):
                entradas += len(grupo)
        if entradas > _MAX_ENTRADAS_PODA:
            cabe = False
            break
        xobj = rec.get("/XObject")
        for x in (xobj.values() if isinstance(xobj, Dictionary) else ()):
            if not isinstance(x, Stream) or x.get("/Subtype") != Name.Form:
                continue
            objgen = x.objgen
            if objgen != (0, 0):
                if objgen in vistos:
                    continue
                vistos.add(objgen)
            formas += 1
            if objgen != (0, 0) and objgen in bytes_forma:
                n = bytes_forma[objgen]
            else:
                try:
                    n = len(decodificador.decodificar(x))
                except Exception:              # Excede, NoMedible o ilegible: no se deja a QPDF
                    n = _MAX_BYTES_PODA + 1
                if objgen != (0, 0):
                    bytes_forma[objgen] = n
            total += n
            if formas > _MAX_FORMAS_PODA or total > _MAX_BYTES_PODA:
                cabe = False
                break
            pila.append(x.get("/Resources"))
    resultado = (cabe, total + _COSTO_ENTRADA_PODA * entradas)
    if clave is not None:
        por_recursos[clave] = resultado
    return resultado


def _recursos_por_nombres(pagina_obj, recursos):
    """Poda propia, para cuando la de QPDF no cabe: cada categoría se queda solo con los nombres que aparecen en
    el contenido de la página (cualquier ``/Nombre``: un superconjunto de los que usa). Cuesta lo que el contenido
    (ya medido por el presupuesto) y no lo que el diccionario. ``None`` si no se puede leer el contenido o trae más
    de ``_MAX_NOMBRES_PODA`` nombres: entonces se recorren los recursos sin podar, con el tope de objetos."""
    from pikepdf import Array, Dictionary, Stream
    from .. import limites
    from .presupuesto import Medidor, _nombre
    if not isinstance(recursos, Dictionary):
        return recursos
    contenido = pagina_obj.get("/Contents")
    flujos = ([contenido] if isinstance(contenido, Stream)
              else [c for c in contenido if isinstance(c, Stream)] if isinstance(contenido, Array) else [])
    decodificador = Medidor(limites.max_contenido_pagina() or _MAX_BYTES_PODA)
    nombres: set[str] = set()
    try:
        for flujo in flujos:
            for m in _RE_NOMBRE_PDF.finditer(decodificador.decodificar(flujo)):
                nombres.add(_nombre(m.group(1)))
                if len(nombres) > _MAX_NOMBRES_PODA:
                    return None
    except Exception:
        return None
    podados = Dictionary()
    for categoria, valor in recursos.items():
        if isinstance(valor, Dictionary):       # toda categoría se usa por nombre en el contenido (Tf, Do, gs, scn...)
            sub = Dictionary()
            for nombre in nombres:
                try:
                    v = valor.get(nombre)
                except Exception:
                    v = None
                if v is not None:
                    sub[nombre] = v
            podados[categoria] = sub
        else:
            podados[categoria] = valor
    return podados


def _pixeles_pagina_qpdf(pagina, memo: dict | None = None,
                        con_anotaciones: bool = True) -> tuple[int, object]:
    """``(px fuera de pdfium, recursos podados para las fuentes o None)``."""
    recursos = _recursos_heredados(pagina.obj)
    cabe, costo = _poda_acotada(recursos, memo)
    agotado = False
    if cabe and memo is not None:
        # Los topes de arriba son POR PÁGINA y QPDF repite el análisis en cada una: 1000 formas no usadas de 16 KB
        # (16.1 MB, bajo el tope) en un PDF de 241 KB costaban 2.76 s/pág, horas con 5000 páginas. El acumulado
        # del documento tiene el mismo tope que el contenido (razón × bytes del archivo, nunca menos que una página).
        tope_doc = memo.get("tope_poda_doc", 0)
        gastado = memo.get("poda_gastada", 0) + costo
        if tope_doc and gastado > tope_doc:
            cabe, agotado = False, True
        else:
            memo["poda_gastada"] = gastado
    if cabe:
        # copia: la poda modifica en su sitio el diccionario que no es compartido
        originales = _copia_recursos(recursos)
        pagina.remove_unreferenced_resources()
        return _pixeles_grafo(pagina.obj, originales, con_anotaciones=con_anotaciones), None
    if memo is None or not memo.get("aviso_poda"):      # un aviso por documento, no por página
        if agotado:
            _log.warning("la poda de recursos de QPDF agotó el presupuesto del documento (%d MiB analizados de "
                         "nuevo en cada página): el resto se poda por nombres del contenido",
                         memo.get("tope_poda_doc", 0) >> 20)
        else:
            _log.warning("recursos de página desmesurados (más de %d entradas, %d formas o %d MiB en formas): se "
                         "podan por nombres del contenido", _MAX_ENTRADAS_PODA, _MAX_FORMAS_PODA,
                         _MAX_BYTES_PODA >> 20)
        if memo is not None:
            memo["aviso_poda"] = True
    podados = _recursos_por_nombres(pagina.obj, recursos)
    clave = None
    if podados is None:
        podados = recursos
        # Recorrido del /Resources ENTERO: su veredicto «grafo hostil» no depende de la página (R3). Con poda por
        # nombres sí (los nombres son del contenido de cada página): eso no se memoriza.
        clave = _clave_grafo(pagina.obj, recursos)
        if clave is not None and memo is not None and clave in memo.get("grafo_hostil", ()):
            from .. import limites
            raise limites.SeguridadError(f"la página usa más de {_MAX_OBJETOS_RECURSOS} objetos de recursos "
                                         f"(el mismo /Resources que otra página ya medida); posible PDF hostil")
    # sin la poda de QPDF nada se modificó: los recursos originales sirven tal cual a los Type3 sin /Resources
    try:
        return _pixeles_grafo(pagina.obj, recursos, podados, con_anotaciones), podados
    except Exception as exc:
        if clave is not None and memo is not None and getattr(exc, "solo_recursos", False):
            memo.setdefault("grafo_hostil", set()).add(clave)
        raise


def _clave_grafo(pagina_obj, recursos):
    """Identidad del /Resources sin podar de una página, compartible entre páginas, o None: el objeto indirecto,
    el nodo del árbol del que se HEREDA un diccionario directo, o las categorías si todas son indirectas."""
    from pikepdf import Dictionary
    if not isinstance(recursos, Dictionary):
        return None
    if recursos.objgen != (0, 0):
        return ("indirecto", recursos.objgen)
    nodo = pagina_obj
    for _ in range(64):
        if nodo is None:
            break
        if nodo.get("/Resources") is not None:
            if nodo is not pagina_obj and nodo.objgen != (0, 0):
                return ("heredado", nodo.objgen)
            break
        nodo = nodo.get("/Parent")
    partes = []
    for categoria, valor in recursos.items():
        if isinstance(valor, Dictionary) and valor.objgen == (0, 0):
            return None                       # una categoría directa en la página: propia de esa página
        partes.append((str(categoria), getattr(valor, "objgen", None)))
    return ("categorias", tuple(sorted(partes, key=str)))


def _recursos_heredados(nodo):
    """``/Resources`` de la página o del primer ancestro que lo tenga (herencia del árbol)."""
    for _ in range(64):
        if nodo is None:
            return None
        recursos = nodo.get("/Resources")
        if recursos is not None:
            return recursos
        nodo = nodo.get("/Parent")
    return None


def _copia_recursos(recursos):
    """Copia de dos niveles (categoría → nombre → objeto) de un ``/Resources``."""
    from pikepdf import Dictionary
    if not isinstance(recursos, Dictionary):
        return None
    return Dictionary({categoria: Dictionary(dict(valor.items())) if isinstance(valor, Dictionary)
                       else valor for categoria, valor in recursos.items()})


def _pixeles_grafo(pagina, originales, recursos=None, con_anotaciones: bool = True) -> int:
    from pikepdf import Array, Dictionary, Name, Stream
    from .. import limites

    def valores(d):
        return list(d.values()) if isinstance(d, Dictionary) else []

    def area(obj) -> int:
        clave = obj.objgen
        if clave != (0, 0):
            if clave in contadas:
                return 0
            contadas.add(clave)
        try:
            return max(0, int(obj.get("/Width", 0))) * max(0, int(obj.get("/Height", 0)))
        except Exception:
            return 0

    def apilar(contenedor, recursos, contar: bool, clave=None) -> None:
        if not isinstance(recursos, Dictionary):
            return
        if clave is None:
            clave = contenedor.objgen if contenedor.objgen != (0, 0) else recursos.objgen
        if clave != (0, 0):
            if (clave, contar) in visitados:
                return
            visitados.add((clave, contar))
        pila.append((recursos, contar))

    total, examinados = 0, 0
    contadas: set = set()
    visitados: set = set()
    pila: list = []
    # contar=False: pdfium ya cuenta esas imágenes (página y sus Form XObjects);
    # solo faltan sus máscaras. Lo demás pdfium no lo lista y se cuenta entero.
    apilar(pagina, recursos if recursos is not None else pagina.get("/Resources"), False)
    # Dos fases: primero el grafo de los recursos solos y después el de las anotaciones. Las anotaciones solo
    # SUMAN objetos (los visitados se distinguen por ``contar``), así que un veredicto hostil de la primera fase
    # vale para cualquier página con el mismo /Resources (``solo_recursos``: R3, se memoriza por documento).
    fases = [None, pagina.get("/Annots") if con_anotaciones else None]
    while fases:
        anotaciones = fases.pop(0)
        for anotacion in (list(anotaciones) if isinstance(anotaciones, Array) else []):
            apariencia = anotacion.get("/AP") if isinstance(anotacion, Dictionary) else None
            normal = apariencia.get("/N") if isinstance(apariencia, Dictionary) else None
            for flujo in ([normal] if isinstance(normal, Stream) else valores(normal)):
                if isinstance(flujo, Stream):
                    apilar(flujo, flujo.get("/Resources"), True)
        total, examinados = _recorrer_grafo(pila, valores, area, apilar, originales, total, examinados,
                                            len(fases) == 1)
    return total


def _recorrer_grafo(pila, valores, area, apilar, originales, total: int, examinados: int, solo_recursos: bool):
    from pikepdf import Dictionary, Name, Stream
    from .. import limites
    while pila:
        recursos, contar = pila.pop()
        for x in valores(recursos.get("/XObject")):
            examinados += 1
            if not isinstance(x, Stream):
                continue
            if x.get("/Subtype") == Name.Image:
                if contar:
                    total += area(x)
                for mascara in (x.get("/SMask"), x.get("/Mask")):
                    if isinstance(mascara, Stream):
                        total += area(mascara)
            elif x.get("/Subtype") == Name.Form:
                apilar(x, x.get("/Resources"), contar)
        for patron in valores(recursos.get("/Pattern")):
            examinados += 1
            if isinstance(patron, Stream):          # de mosaico (los de sombreado no llevan imágenes)
                apilar(patron, patron.get("/Resources"), True)
        for fuente in valores(recursos.get("/Font")):
            examinados += 1
            if isinstance(fuente, Dictionary) and fuente.get("/Subtype") == Name.Type3:
                # sin recursos propios, los glifos usan los de la página (sin podar)
                propios = fuente.get("/Resources")
                if propios is not None:
                    apilar(fuente, propios, True)
                else:
                    apilar(fuente, originales, True, clave="originales")
        for estado in valores(recursos.get("/ExtGState")):
            examinados += 1
            mascara = estado.get("/SMask") if isinstance(estado, Dictionary) else None
            grupo = mascara.get("/G") if isinstance(mascara, Dictionary) else None
            if isinstance(grupo, Stream):
                apilar(grupo, grupo.get("/Resources"), True)
        if examinados > _MAX_OBJETOS_RECURSOS:
            exc = limites.SeguridadError(
                f"la página usa más de {_MAX_OBJETOS_RECURSOS} objetos de recursos; "
                f"posible PDF hostil")
            exc.solo_recursos = solo_recursos
            raise exc
    return total, examinados


def _renderizar(pagina_pdf: pdfium.PdfPage, zoom: float,
                origen: str = "página PDF",
                fuente: tuple[str, int, str | None] | None = None) -> np.ndarray:
    """Renderiza la página a BGR uint8 contiguo. Requiere ``_BLOQUEO_PDFIUM`` tomado.

    Antes de que pdfium asigne el bitmap, su tamaño (MediaBox × zoom) se pasa
    por ``limites.verificar_pixeles``: una página de MediaBox enorme a DPI fijo
    se rechaza con ``SeguridadError`` sin materializar nada.
    """
    from .. import limites  # import perezoso: limites depende de IngestaError
    ancho_pt, alto_pt = pagina_pdf.get_size()
    ancho, alto = _pixeles_bitmap(ancho_pt, alto_pt, zoom)
    limites.verificar_pixeles(ancho, alto, origen=f"{origen} (render a zoom {zoom:.3g})")
    pixeles_imagenes = _pixeles_imagenes(pagina_pdf, fuente)
    limites.verificar_pixeles_pagina(pixeles_imagenes, origen=origen)
    # el bitmap (hasta 4 B/px), su copia BGR y las imágenes que pdfium decodifica para dibujarlo
    limites.verificar_memoria(7 * ancho * alto + 3 * pixeles_imagenes, origen=origen)
    bitmap = pagina_pdf.render(scale=zoom,
                               draw_annots=fuente is None or dibujar_anotaciones(*fuente))
    try:
        arr = bitmap.to_numpy()
        modo = bitmap.mode
        if modo == "BGR":
            # to_numpy puede ser vista del buffer C del bitmap (que se destruye
            # al cerrar) y con stride no contiguo: copiar si no posee sus datos.
            return arr if arr.flags["OWNDATA"] else arr.copy()
        codigo = _CONVERSION_A_BGR.get(modo)
        if codigo is None:
            raise IngestaError(f"modo de bitmap no soportado al renderizar: {modo}")
        return cv2.cvtColor(np.ascontiguousarray(arr), codigo)
    finally:
        bitmap.close()


def unir_pares_guion(lineas: list[LineaNativa]) -> list[LineaNativa]:
    """Reúne, por IDENTIDAD (``PalabraNativa.par``), las dos mitades de cada palabra que pdfium había unido por guion.

    «xxx-» (fin de un renglón) + «yyy» (inicio de otro, aunque en el orden de lectura no sea el siguiente: celdas de
    tabla, URL largas, columnas) vuelven a ser «xxxyyy» en la línea de la primera mitad, con la caja de esa mitad; la
    línea que queda sin palabras se descarta y la que conserva alguna recalcula su caja. Un par al que le falta una
    mitad, o cuyo texto no se localiza en la línea, se deja como está.
    """
    ini: dict[int, tuple[int, int]] = {}
    cont: dict[int, tuple[int, int]] = {}
    for i, ln in enumerate(lineas):
        for j, p in enumerate(ln.palabras):
            if p.par > 0:
                ini[p.par] = (i, j)
            elif p.par < 0:
                cont[-p.par] = (i, j)
    pares = [k for k in ini if k in cont]
    if not pares:
        return lineas
    textos = [ln.texto for ln in lineas]
    palabras = [list(ln.palabras) for ln in lineas]
    quitar: set[tuple[int, int]] = set()
    for k in pares:
        (i, j), (i2, j2) = ini[k], cont[k]
        w1, w2 = palabras[i][j], palabras[i2][j2]
        if not w1.texto.endswith("-") or len(w1.texto) < 2:
            continue
        a = textos[i].rfind(w1.texto)
        b = textos[i2].find(w2.texto)
        if a < 0 or b < 0:
            continue
        unida = w1.texto[:-1] + w2.texto
        palabras[i][j] = PalabraNativa(texto=unida, caja_pt=w1.caja_pt)
        if i == i2:
            textos[i] = textos[i][:a] + unida + textos[i][a + len(w1.texto):]
            b = textos[i].find(w2.texto, a + len(unida))
            if b < 0:
                continue
        else:
            textos[i] = textos[i][:a] + unida + textos[i][a + len(w1.texto):]
        textos[i2] = (textos[i2][:b] + textos[i2][b + len(w2.texto):])
        quitar.add((i2, j2))
    salida: list[LineaNativa] = []
    for i, ln in enumerate(lineas):
        restantes = tuple(p for j, p in enumerate(palabras[i]) if (i, j) not in quitar)
        if len(restantes) == len(ln.palabras) and all(a is b for a, b in zip(restantes, ln.palabras)):
            salida.append(ln)
            continue
        if not restantes and not textos[i].strip():
            continue
        if restantes:
            caja = (min(p.caja_pt[0] for p in restantes), min(p.caja_pt[1] for p in restantes),
                    max(p.caja_pt[2] for p in restantes), max(p.caja_pt[3] for p in restantes))
        else:
            caja = ln.caja_pt
        salida.append(LineaNativa(texto=" ".join(textos[i].split()), caja_pt=caja, palabras=restantes))
    return salida
