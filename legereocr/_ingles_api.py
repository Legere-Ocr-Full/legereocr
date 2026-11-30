"""Nombres en inglés de ``Legere`` (mixin explícito, a la vista de los IDE y de los analizadores estáticos).

Cada método inglés tiene su firma completa con parámetros en inglés y delega en el método español, que no se
toca y sigue valiendo para siempre. Tabla de verdad: ``legereocr/_ingles.py`` (documentada en
``docs/API-EN.md``); un test de completitud exige que todo método o parámetro nuevo de ``Legere`` tenga aquí su
nombre.

El constructor conserva su nombre: acepta, además de los parámetros españoles (posicionales, como siempre),
sus nombres ingleses por palabra clave; pasar los DOS nombres del mismo parámetro lanza ``TypeError``.
``word`` y ``excel`` son solo españoles; sus nombres ingleses son ``docx`` y ``xlsx``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from legereocr._ingles import modo_es, nombre_perfil_es, traducir_overrides

if TYPE_CHECKING:
    import numpy as np

    from legereocr.lote import ResultadoLote
    from legereocr.perfiles import Perfil
    from legereocr.tipos import Documento, Pagina


class _Sin:
    """Centinela: «el llamador no pasó este argumento» (distingue un valor explícito del defecto)."""

    __slots__ = ("_repr",)

    def __init__(self, texto: str) -> None:
        self._repr = texto

    def __repr__(self) -> str:
        return self._repr


if TYPE_CHECKING:
    _alias_lectura = property
else:
    class _alias_lectura:
        """Descriptor SIN datos (solo ``__get__``): una subclase puede asignar ``self.profile = ...`` y la
        asignación en la instancia lo sombrea, como cuando eran atributos libres (antes de la API inglesa)."""

        def __init__(self, fget):
            self.fget = fget
            self.__doc__ = fget.__doc__

        def __set_name__(self, tipo, nombre):
            self.nombre = nombre

        def __get__(self, obj, tipo=None):
            return self if obj is None else self.fget(obj)


_SIN = _Sin("<obligatorio>")
_AUTO = _Sin("'auto'")


def _unir(nombre_es: str, valor_es, nombre_en: str, valor_en, defecto=None, obligatorio: bool = False):
    """Valor del parámetro que llegó con el nombre español o el inglés (``TypeError`` si llegó con ambos)."""
    hay_es = not isinstance(valor_es, _Sin)
    hay_en = not isinstance(valor_en, _Sin) and valor_en is not None
    if hay_es and hay_en and valor_es is not None:
        raise TypeError(f"el parámetro se pasó con los dos nombres, {nombre_es!r} y {nombre_en!r}: use solo uno "
                        f"(the parameter was given twice, as {nombre_es!r} and {nombre_en!r})")
    if hay_en:
        return valor_en
    if hay_es:
        return valor_es
    if obligatorio:
        raise TypeError(f"falta el argumento obligatorio {nombre_es!r} / {nombre_en!r} "
                        f"(missing required argument {nombre_en!r})")
    return defecto


class LegereEn:
    """English names for ``Legere``: every method delegates to its Spanish counterpart (see docs/API-EN.md)."""

    # ------------------------------------------------------------------ construction

    def __init__(self, perfil: str = _AUTO, modelos_dir: str | Path | None = None,  # type: ignore[assignment]
                 dominio: str | None = None, hotwords: list[str] | None = None,
                 vlm: str | bool | None = None, idioma: str | None = None,
                 codigos: bool = False, casillas: bool = False,
                 sellos: bool = False, firmas_visuales: bool = False,
                 rotulos_firma: list[str] | None = None, *,
                 profile: str | None = None, models_dir: str | Path | None = None,
                 domain: str | None = None, lang: str | None = None, barcodes: bool | None = None,
                 checkboxes: bool | None = None, stamps: bool | None = None,
                 visual_signatures: bool | None = None, signature_labels: list[str] | None = None,
                 **overrides):
        """Build the OCR engine. Both languages work: ``Legere(profile="balanced", lang="es")`` is the same as
        ``Legere(perfil="equilibrado", idioma="es")``.

        ``profile``: ``"auto"`` (by hardware), ``"light"``, ``"balanced"`` or ``"accurate"`` (the Spanish names
        ``"minimo"``, ``"equilibrado"`` and ``"maximo"`` also work). ``models_dir``: folder with the ONNX models.
        ``domain``: name of a registered domain package (``None`` = pure engine). ``hotwords``: words to favour in
        beam decoding. ``vlm``: URL of a local VLM service. ``lang``: ISO 639-1 code of the document language.
        ``barcodes``, ``checkboxes``, ``stamps``, ``visual_signatures``, ``signature_labels``: opt-in detectors.
        ``**overrides``: override fields of the resolved profile, with Spanish or English names
        (``det_side_limit``, ``confidence_threshold``, ``upscale``, ``lm_path``...; see docs/API-EN.md).
        Passing both names of the same parameter raises ``TypeError``.
        """
        perfil_e = _unir("perfil", perfil, "profile", profile, defecto="auto")
        super().__init__(
            nombre_perfil_es(perfil_e),
            _unir("modelos_dir", modelos_dir, "models_dir", models_dir),
            _unir("dominio", dominio, "domain", domain),
            hotwords, vlm,
            _unir("idioma", idioma, "lang", lang),
            _unir_bool("codigos", codigos, "barcodes", barcodes),
            _unir_bool("casillas", casillas, "checkboxes", checkboxes),
            _unir_bool("sellos", sellos, "stamps", stamps),
            _unir_bool("firmas_visuales", firmas_visuales, "visual_signatures", visual_signatures),
            _unir("rotulos_firma", rotulos_firma, "signature_labels", signature_labels),
            **traducir_overrides(overrides))

    # ------------------------------------------------------------------ properties

    @_alias_lectura
    def profile(self) -> Perfil:
        """Effective profile (resolved + overrides). Same as ``perfil``."""
        return self.perfil

    @_alias_lectura
    def domain(self) -> str | None:
        """Canonical name of the declared domain package, or ``None``. Same as ``dominio``."""
        return self.dominio

    @_alias_lectura
    def lang(self) -> str | None:
        """Language requested in the constructor (``None`` = default). Same as ``idioma``."""
        return self.idioma

    # ------------------------------------------------------------------ lifecycle

    def close(self) -> None:
        """Release native resources (ONNX sessions and thread pool). Idempotent. Same as ``cerrar``."""
        self.cerrar()

    # ------------------------------------------------------------------ analysis

    def analyze(self, path: str | Path, pages: slice | None = None, password: str | None = None,
                hotwords: list[str] | None = None, relations: bool = True, tables: bool = False,
                formulas: bool = False, regions: bool = False, charts: bool = False) -> Documento:
        """Process the whole document and return the canonical ``Document``. Same as ``analizar``.

        ``pages``: optional 0-based slice. ``password``: opens an encrypted PDF. ``hotwords``: words to favour
        in beam decoding. ``relations``: fill blocks and fields (relational layer). ``tables``: extract tables.
        ``formulas``: recognise formulas to LaTeX. ``regions``: layout regions. ``charts``: read bar and pie charts.
        """
        return self.analizar(path, paginas=pages, password=password, hotwords=hotwords, relaciones=relations,
                             tablas=tables, formulas=formulas, regiones=regions, graficos=charts)

    def analyze_batch(self, paths: Iterable[str | Path], pages: slice | None = None,
                      password: str | None = None, hotwords: list[str] | None = None,
                      relations: bool = True, tables: bool = False) -> list[ResultadoLote]:
        """Analyze SEVERAL files sharing the worker pool; one ``BatchResult`` per file, in order.
        Same as ``analizar_lote``."""
        return self.analizar_lote(paths, paginas=pages, password=password, hotwords=hotwords,
                                  relaciones=relations, tablas=tables)

    def iter_batch(self, paths: Iterable[str | Path], pages: slice | None = None,
                   password: str | None = None, hotwords: list[str] | None = None,
                   relations: bool = True, tables: bool = False) -> Iterator[ResultadoLote]:
        """Streaming version of ``analyze_batch`` (one ``BatchResult`` per file, in order).
        Same as ``iterar_lote``."""
        return self.iterar_lote(paths, paginas=pages, password=password, hotwords=hotwords,
                                relaciones=relations, tablas=tables)

    def iter_pages(self, path: str | Path, pages: slice | None = None, password: str | None = None,
                   hotwords: list[str] | None = None) -> Iterator[Pagina]:
        """Stream pages in order with flat memory. Same as ``iterar``."""
        return self.iterar(path, paginas=pages, password=password, hotwords=hotwords)

    def text(self, path: str | Path, password: str | None = None, hotwords: list[str] | None = None) -> str:
        """Plain text of the document: pages in order, joined by a blank line. Same as ``texto``."""
        return self.texto(path, password=password, hotwords=hotwords)

    # ------------------------------------------------------------------ outputs

    @staticmethod
    def enhance(path: str | Path, output: str | Path | None = None, pages: slice | None = None,
                password: str | None = None) -> list:
        """Image enhancement WITHOUT OCR (fine deskew + diagnosis-driven recipes). Same as ``mejorar``."""
        from legereocr.api import Legere
        return Legere.mejorar(path, salida=output, paginas=pages, password=password)

    def searchable_pdf(self, path: str | Path, output: str | Path, mode: str = "faithful",
                       mrc_lite: bool = False, pdfa: bool = False, password: str | None = None,
                       hotwords: list[str] | None = None, bookmarks: bool | None = None,
                       keep_encryption: bool = True, layout_index: bool | None = None) -> Documento:
        """Analyze ``path`` and write the searchable PDF to ``output`` in one pass. Same as ``pdf_buscable``.

        ``mode``: ``"faithful"`` (original image + invisible text) or ``"presentable"``.
        """
        return self.pdf_buscable(path, output, modo=modo_es(mode), mrc_lite=mrc_lite, pdfa=pdfa,
                                 password=password, hotwords=hotwords, indice=bookmarks,
                                 conservar_cifrado=keep_encryption, indice_layout=layout_index)

    def transcribed_pdf(self, path: str | Path, output: str | Path, password: str | None = None,
                        hotwords: list[str] | None = None, figures: bool = True, bookmarks: bool | None = None,
                        keep_encryption: bool = True) -> Documento:
        """Analyze ``path`` and write the TRANSCRIBED PDF (clean re-typeset text) to ``output``.
        Same as ``pdf_transcrito``."""
        return self.pdf_transcrito(path, output, password=password, hotwords=hotwords, figuras=figures,
                                   indice=bookmarks, conservar_cifrado=keep_encryption)

    def vector_svg(self, path: str | Path, output: str | Path, mode: str = "calco_buscable", pdf: bool = False,
                   password: str | None = None, hotwords: list[str] | None = None, tol: float = 0.1, ibp: int = 6,
                   levels: str = "rejilla", fill: str = "medido", pre=None, calibrate_level: bool = False,
                   noise="off", reduce="off", precision: int = 2) -> Documento:
        """Analyze ``path`` and write a VECTOR output (SVG, or PDF with ``pdf=True``): traced letters, not a pasted
        image. ``mode``: ``"calco"`` (all traced), ``"calco_buscable"`` (traced + invisible OCR text) or ``"mixto"``.
        Same as ``svg``."""
        return self.svg(path, output, modo=mode, pdf=pdf, password=password, hotwords=hotwords, tol=tol, ibp=ibp,
                        niveles=levels, relleno=fill, pre=pre, calibrar_nivel=calibrate_level, ruido=noise,
                        reducir=reduce, precision=precision)

    def vector_pdf(self, path: str | Path, output: str | Path, mode: str = "calco_buscable",
                   password: str | None = None, hotwords: list[str] | None = None, tol: float = 0.1, ibp: int = 6,
                   levels: str = "rejilla", fill: str = "medido", pre=None, calibrate_level: bool = False,
                   noise="off", reduce="off", precision: int = 2) -> Documento:
        """Analyze ``path`` and write a VECTOR PDF (traced letters). Same as ``pdf_vectorial``."""
        return self.pdf_vectorial(path, output, modo=mode, password=password, hotwords=hotwords, tol=tol, ibp=ibp,
                                  niveles=levels, relleno=fill, pre=pre, calibrar_nivel=calibrate_level,
                                  ruido=noise, reducir=reduce, precision=precision)

    def docx(self, path: str | Path, output: str | Path, password: str | None = None,
             hotwords: list[str] | None = None) -> Documento:
        """Analyze ``path`` and write an EDITABLE Word file (.docx) to ``output``. Same as ``word``."""
        return self.word(path, output, password=password, hotwords=hotwords)

    def xlsx(self, path: str | Path, output: str | Path, password: str | None = None,
             hotwords: list[str] | None = None, page: int | None = None) -> Documento:
        """Analyze ``path`` and write a data-ready Excel file (.xlsx) to ``output`` (one sheet per table).
        ``page`` restricts to one page. Same as ``excel``."""
        return self.excel(path, output, password=password, hotwords=hotwords, pagina=page)

    # ------------------------------------------------------------------ translation hook

    def segments(self, path: str | Path, password: str | None = None,
                 hotwords: list[str] | None = None) -> list:
        """Translatable segments of ``path`` (translation hook, no model). Same as ``segmentos``."""
        return self.segmentos(path, password=password, hotwords=hotwords)

    def reinsert(self, path: str | Path, translations: dict[str, str], output: str | Path,
                 format: str | None = None, password: str | None = None,
                 hotwords: list[str] | None = None) -> Documento:
        """Analyze ``path``, put ``translations`` (``{id: text}``) and write the output keeping the layout.
        Same as ``reinsertar``."""
        return self.reinsertar(path, translations, output, formato=format, password=password,
                               hotwords=hotwords)

    def translate(self, path: str | Path, target_lang: str = "en", source_lang: str | None = None,
                  output: str | Path | None = None, format: str | None = None, glossary: dict | None = None,
                  precision: str = "int8", beam: int = 4, password: str | None = None,
                  hotwords: list[str] | None = None,
                  translation_models_dir: str | Path | None = None) -> Documento:
        """OCR + local machine translation (Opus-MT tc-big on ONNX Runtime, es<->en; extra ``traducir``) + reinsertion
        keeping the layout. ``target_lang``/``source_lang``: language codes (``source_lang`` defaults to the other one).
        ``glossary``: ``{source term: target term}``, protected like numbers. ``precision``: ``"int8"`` or ``"fp32"``.
        ``output``: md | json | docx | pdf (by extension or ``format``); without it, only the translated
        ``Document`` is returned. Same as ``traducir``."""
        return self.traducir(path, a=target_lang, de=source_lang, salida=output, formato=format, glosario=glossary,
                             precision=precision, beam=beam, password=password, hotwords=hotwords,
                             modelos_traduccion=translation_models_dir)

    # ------------------------------------------------------------------ batches, comparison, locating

    def split_batch(self, path: str | Path, password: str | None = None, threshold: float | None = None,
                    pages: slice | None = None):
        """Propose where to split a scanned batch into its documents. Same as ``partir_lote``."""
        return self.partir_lote(path, password=password, umbral=threshold, paginas=pages)

    def compare(self, a, b, *, tables: bool = False, password_a: str | None = None,
                password_b: str | None = None):
        """Compare two versions of a document (what changed from ``a`` to ``b``). Same as ``comparar``."""
        return self.comparar(a, b, tablas=tables, password_a=password_a, password_b=password_b)

    @staticmethod
    def locate(document: Documento, value, kind: str | None = None, threshold: float = 0.80):
        """Where ``value`` is in an already analyzed ``Document`` (or that it is not). Same as ``ubicar``."""
        from legereocr.api import Legere
        return Legere.ubicar(document, value, tipo=kind, umbral=threshold)

    @staticmethod
    def locate_batch(document: Documento, extraction: dict, threshold: float = 0.80):
        """``locate`` for every value of an extraction JSON (key -> value, nesting allowed).
        Same as ``ubicar_lote``."""
        from legereocr.api import Legere
        return Legere.ubicar_lote(document, extraction, umbral=threshold)

    def anonymize(self, path: str | Path, output: str | Path | None = None, *, values=(), anchors=(),
                  boxes=(), detectors=(), mode: str = "faithful", mrc_lite: bool = False,
                  pdfa: bool = False, document: Documento | None = None, password: str | None = None,
                  hotwords: list[str] | None = None, reocr: bool = True,
                  require_verification: bool = True, **options):
        """VERIFIABLE anonymization (burned into pixels, no text underneath). Same as ``anonimizar``.

        ``values``/``anchors``/``boxes``/``detectors`` say what to hide; with ``output`` a NEW PDF is written
        and verified. ``options`` pass through to the Spanish method.
        """
        return self.anonimizar(path, output, valores=values, anclajes=anchors, cajas=boxes,
                               detectores=detectors, modo=modo_es(mode), mrc_lite=mrc_lite, pdfa=pdfa,
                               documento=document, password=password, hotwords=hotwords, reocr=reocr,
                               exigir_verificacion=require_verification, **options)

    def manifest(self, source: str | Path, outputs: Iterable[str | Path],
                 destination: str | Path | None = None, parameters: dict | None = None,
                 absolute_paths: bool = False, key: bytes | None = None) -> Path:
        """Write the integrity manifest (sha256 of source, outputs, models and profile). Same as ``manifiesto``."""
        return self.manifiesto(source, outputs, destino=destination, parametros=parameters,
                               rutas_absolutas=absolute_paths, clave=key)

    def read_chart(self, image: "str | Path | np.ndarray", model: bool | None = None):
        """Read ONE bar or pie chart (image path or BGR array) and return its ``Grafico``.
        ``model=True`` uses the hybrid mode (classic reader plus PP-Chart2Table). Same as ``leer_grafico``."""
        return self.leer_grafico(image, modelo=model)


def _unir_bool(nombre_es: str, valor_es, nombre_en: str, valor_en) -> bool:
    """Como ``_unir`` para los interruptores con defecto ``False``."""
    if valor_en is not None and valor_es is not False:
        raise TypeError(f"el parámetro se pasó con los dos nombres, {nombre_es!r} y {nombre_en!r}: use solo uno "
                        f"(the parameter was given twice, as {nombre_es!r} and {nombre_en!r})")
    return valor_es if valor_en is None else valor_en
