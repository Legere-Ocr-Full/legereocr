"""Alias de campo en inglés de los tipos públicos (GENERADO por scripts/generar_ingles_tipos.py).

Mixins SIN anotaciones de campo (una anotación los volvería campos del dataclass): solo ``property``
con getter y setter que delegan en el campo español. ``fields()``, ``asdict()``, la igualdad,
pickle y ``copy`` no cambian. NO editar a mano: la fuente es ``legereocr/_ingles.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from legereocr.lote import ResultadoLote  # noqa: F401
    from legereocr.tablas import Celda, Figura, Tabla  # noqa: F401
    from legereocr.tipos import (Bloque, Campo, Documento, Linea, Pagina, Palabra,  # noqa: F401
                                 Transformacion)

__all__ = ["_PalabraEn", "_LineaEn", "_BloqueEn", "_CampoEn", "_FormulaEn", "_TransformacionEn", "_PaginaEn", "_DocumentoEn", "_ResultadoLoteEn", "_CeldaEn", "_FiguraEn", "_TablaEn"]


class _PalabraEn:
    """Nombres en inglés de ``Palabra``."""

    __slots__ = ()

    @property
    def text(self) -> str:
        return self.texto

    @text.setter
    def text(self, valor: str) -> None:
        self.texto = valor

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.caja

    @box.setter
    def box(self, valor: tuple[float, float, float, float]) -> None:
        self.caja = valor

    @property
    def confidence(self) -> float:
        return self.confianza

    @confidence.setter
    def confidence(self, valor: float) -> None:
        self.confianza = valor


class _LineaEn:
    """Nombres en inglés de ``Linea``."""

    __slots__ = ()

    @property
    def text(self) -> str:
        return self.texto

    @text.setter
    def text(self, valor: str) -> None:
        self.texto = valor

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.caja

    @box.setter
    def box(self, valor: tuple[float, float, float, float]) -> None:
        self.caja = valor

    @property
    def confidence(self) -> float:
        return self.confianza

    @confidence.setter
    def confidence(self, valor: float) -> None:
        self.confianza = valor

    @property
    def words(self) -> list[Palabra]:
        return self.palabras

    @words.setter
    def words(self, valor: list[Palabra]) -> None:
        self.palabras = valor

    @property
    def reading_order(self) -> int:
        return self.orden

    @reading_order.setter
    def reading_order(self, valor: int) -> None:
        self.orden = valor


class _BloqueEn:
    """Nombres en inglés de ``Bloque``."""

    __slots__ = ()

    @property
    def kind(self) -> str:
        return self.tipo

    @kind.setter
    def kind(self, valor: str) -> None:
        self.tipo = valor

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.caja

    @box.setter
    def box(self, valor: tuple[float, float, float, float]) -> None:
        self.caja = valor

    @property
    def lines(self) -> list[Linea]:
        return self.lineas

    @lines.setter
    def lines(self, valor: list[Linea]) -> None:
        self.lineas = valor

    def text(self) -> str:
        """Equivale a ``texto()``."""
        return self.texto()


class _CampoEn:
    """Nombres en inglés de ``Campo``."""

    __slots__ = ()

    @property
    def label(self) -> str:
        return self.etiqueta

    @label.setter
    def label(self, valor: str) -> None:
        self.etiqueta = valor

    @property
    def value(self) -> str:
        return self.valor

    @value.setter
    def value(self, valor: str) -> None:
        self.valor = valor

    @property
    def label_box(self) -> tuple[float, float, float, float]:
        return self.caja_etiqueta

    @label_box.setter
    def label_box(self, valor: tuple[float, float, float, float]) -> None:
        self.caja_etiqueta = valor

    @property
    def value_box(self) -> tuple[float, float, float, float]:
        return self.caja_valor

    @value_box.setter
    def value_box(self, valor: tuple[float, float, float, float]) -> None:
        self.caja_valor = valor

    @property
    def confidence(self) -> float:
        return self.confianza

    @confidence.setter
    def confidence(self, valor: float) -> None:
        self.confianza = valor

    @property
    def kind(self) -> str | None:
        return self.tipo

    @kind.setter
    def kind(self, valor: str | None) -> None:
        self.tipo = valor

    @property
    def valid(self) -> bool | None:
        return self.valido

    @valid.setter
    def valid(self, valor: bool | None) -> None:
        self.valido = valor

    @property
    def corrected(self) -> bool:
        return self.corregido

    @corrected.setter
    def corrected(self, valor: bool) -> None:
        self.corregido = valor

    @property
    def original_value(self) -> str | None:
        return self.valor_original

    @original_value.setter
    def original_value(self, valor: str | None) -> None:
        self.valor_original = valor


class _FormulaEn:
    """Nombres en inglés de ``Formula``."""

    __slots__ = ()

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.caja

    @box.setter
    def box(self, valor: tuple[float, float, float, float]) -> None:
        self.caja = valor

    @property
    def confidence(self) -> float:
        return self.confianza

    @confidence.setter
    def confidence(self, valor: float) -> None:
        self.confianza = valor

    @property
    def origin(self) -> str:
        return self.origen

    @origin.setter
    def origin(self, valor: str) -> None:
        self.origen = valor


class _TransformacionEn:
    """Nombres en inglés de ``Transformacion``."""

    __slots__ = ()

    @property
    def rotation(self) -> int:
        return self.rotacion

    @rotation.setter
    def rotation(self, valor: int) -> None:
        self.rotacion = valor

    @property
    def deskew_degrees(self) -> float:
        return self.deskew_grados

    @deskew_degrees.setter
    def deskew_degrees(self, valor: float) -> None:
        self.deskew_grados = valor

    @property
    def scale(self) -> float:
        return self.escala

    @scale.setter
    def scale(self, valor: float) -> None:
        self.escala = valor


class _PaginaEn:
    """Nombres en inglés de ``Pagina``."""

    __slots__ = ()

    @property
    def index(self) -> int:
        return self.indice

    @index.setter
    def index(self, valor: int) -> None:
        self.indice = valor

    @property
    def width(self) -> int:
        return self.ancho

    @width.setter
    def width(self, valor: int) -> None:
        self.ancho = valor

    @property
    def height(self) -> int:
        return self.alto

    @height.setter
    def height(self, valor: int) -> None:
        self.alto = valor

    @property
    def lines(self) -> list[Linea]:
        return self.lineas

    @lines.setter
    def lines(self, valor: list[Linea]) -> None:
        self.lineas = valor

    @property
    def transform(self) -> Transformacion:
        return self.transformacion

    @transform.setter
    def transform(self, valor: Transformacion) -> None:
        self.transformacion = valor

    @property
    def text_origin(self) -> str:
        return self.origen_texto

    @text_origin.setter
    def text_origin(self, valor: str) -> None:
        self.origen_texto = valor

    @property
    def diagnostics(self) -> dict:
        return self.diagnostico

    @diagnostics.setter
    def diagnostics(self, valor: dict) -> None:
        self.diagnostico = valor

    @property
    def elapsed_ms(self) -> float:
        return self.tiempo_ms

    @elapsed_ms.setter
    def elapsed_ms(self, valor: float) -> None:
        self.tiempo_ms = valor

    @property
    def blocks(self) -> list[Bloque]:
        return self.bloques

    @blocks.setter
    def blocks(self, valor: list[Bloque]) -> None:
        self.bloques = valor

    @property
    def fields(self) -> list[Campo]:
        return self.campos

    @fields.setter
    def fields(self, valor: list[Campo]) -> None:
        self.campos = valor

    @property
    def quality(self) -> dict:
        return self.calidad

    @quality.setter
    def quality(self, valor: dict) -> None:
        self.calidad = valor

    @property
    def detected_lang(self) -> str | None:
        return self.idioma_detectado

    @detected_lang.setter
    def detected_lang(self, valor: str | None) -> None:
        self.idioma_detectado = valor

    @property
    def tables(self) -> list[Tabla]:
        return self.tablas  # type: ignore[attr-defined]

    @tables.setter
    def tables(self, valor: list[Tabla]) -> None:
        self.tablas = valor  # type: ignore[attr-defined]

    @property
    def figures(self) -> list[Figura]:
        return self.figuras  # type: ignore[attr-defined]

    @figures.setter
    def figures(self, valor: list[Figura]) -> None:
        self.figuras = valor  # type: ignore[attr-defined]

    @property
    def regions(self) -> list:
        return self.regiones  # type: ignore[attr-defined]

    @regions.setter
    def regions(self, valor: list) -> None:
        self.regiones = valor  # type: ignore[attr-defined]

    @property
    def charts(self) -> list:
        return self.graficos  # type: ignore[attr-defined]

    @charts.setter
    def charts(self, valor: list) -> None:
        self.graficos = valor  # type: ignore[attr-defined]


class _DocumentoEn:
    """Nombres en inglés de ``Documento``."""

    __slots__ = ()

    @property
    def pages(self) -> list[Pagina]:
        return self.paginas

    @pages.setter
    def pages(self, valor: list[Pagina]) -> None:
        self.paginas = valor

    @property
    def path(self) -> str:
        return self.ruta

    @path.setter
    def path(self, valor: str) -> None:
        self.ruta = valor

    @property
    def pipeline_version(self) -> str:
        return self.version_pipeline

    @pipeline_version.setter
    def pipeline_version(self, valor: str) -> None:
        self.version_pipeline = valor

    @property
    def diagnostics(self) -> dict:
        return self.diagnostico

    @diagnostics.setter
    def diagnostics(self, valor: dict) -> None:
        self.diagnostico = valor


class _ResultadoLoteEn:
    """Nombres en inglés de ``ResultadoLote``."""

    __slots__ = ()

    @property
    def path(self) -> str:
        return self.ruta

    @path.setter
    def path(self, valor: str) -> None:
        self.ruta = valor

    @property
    def document(self) -> Documento | None:
        return self.documento

    @document.setter
    def document(self, valor: Documento | None) -> None:
        self.documento = valor


class _CeldaEn:
    """Nombres en inglés de ``Celda``."""

    __slots__ = ()

    @property
    def row(self) -> int:
        return self.fila

    @row.setter
    def row(self, valor: int) -> None:
        self.fila = valor

    @property
    def column(self) -> int:
        return self.columna

    @column.setter
    def column(self, valor: int) -> None:
        self.columna = valor

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.caja

    @box.setter
    def box(self, valor: tuple[float, float, float, float]) -> None:
        self.caja = valor

    @property
    def text(self) -> str:
        return self.texto

    @text.setter
    def text(self, valor: str) -> None:
        self.texto = valor

    @property
    def confidence(self) -> float:
        return self.confianza

    @confidence.setter
    def confidence(self, valor: float) -> None:
        self.confianza = valor

    @property
    def structure_confidence(self) -> float:
        return self.conf_estructura

    @structure_confidence.setter
    def structure_confidence(self, valor: float) -> None:
        self.conf_estructura = valor

    @property
    def ocr_confidence(self) -> float | None:
        return self.conf_ocr

    @ocr_confidence.setter
    def ocr_confidence(self, valor: float | None) -> None:
        self.conf_ocr = valor

    @property
    def is_header(self) -> bool:
        return self.es_encabezado

    @is_header.setter
    def is_header(self, valor: bool) -> None:
        self.es_encabezado = valor


class _FiguraEn:
    """Nombres en inglés de ``Figura``."""

    __slots__ = ()

    @property
    def category(self) -> str:
        return self.clase

    @category.setter
    def category(self, valor: str) -> None:
        self.clase = valor

    @property
    def confidence(self) -> float:
        return self.confianza

    @confidence.setter
    def confidence(self, valor: float) -> None:
        self.confianza = valor

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.caja

    @box.setter
    def box(self, valor: tuple[float, float, float, float]) -> None:
        self.caja = valor


class _TablaEn:
    """Nombres en inglés de ``Tabla``."""

    __slots__ = ()

    @property
    def region_confidence(self) -> float:
        return self.confianza_region

    @region_confidence.setter
    def region_confidence(self, valor: float) -> None:
        self.confianza_region = valor

    @property
    def n_rows(self) -> int:
        return self.n_filas

    @n_rows.setter
    def n_rows(self, valor: int) -> None:
        self.n_filas = valor

    @property
    def n_columns(self) -> int:
        return self.n_columnas

    @n_columns.setter
    def n_columns(self, valor: int) -> None:
        self.n_columnas = valor

    @property
    def cells(self) -> list[Celda]:
        return self.celdas

    @cells.setter
    def cells(self, valor: list[Celda]) -> None:
        self.celdas = valor

    @property
    def headers(self) -> list[str]:
        return self.encabezados

    @headers.setter
    def headers(self, valor: list[str]) -> None:
        self.encabezados = valor

    @property
    def records(self) -> list[dict]:
        return self.registros

    @records.setter
    def records(self, valor: list[dict]) -> None:
        self.registros = valor

    @property
    def uncertain(self) -> bool:
        return self.dudosa

    @uncertain.setter
    def uncertain(self, valor: bool) -> None:
        self.dudosa = valor

    @property
    def uncertain_reason(self) -> str:
        return self.motivo_dudosa

    @uncertain_reason.setter
    def uncertain_reason(self, valor: str) -> None:
        self.motivo_dudosa = valor

    @property
    def verification(self) -> dict:
        return self.verificacion

    @verification.setter
    def verification(self, valor: dict) -> None:
        self.verificacion = valor
