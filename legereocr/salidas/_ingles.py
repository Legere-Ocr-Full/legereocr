"""Nombres en inglés de las funciones de ``legereocr.salidas`` (docs/API-EN.md).

Las de un solo parámetro ``doc`` son alias del MISMO objeto función; las demás son envoltorios con los
parámetros en inglés que delegan en la función española (que sigue valiendo, sin avisos).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from legereocr._ingles import modo_es
from legereocr.salidas.estructura import estructura
from legereocr.salidas.excel import escribir_libro, tablas_a_excel
from legereocr.salidas.layout_texto import layout_texto
from legereocr.salidas.pdf_buscable import pdf_buscable
from legereocr.salidas.pdf_transcrito import pdf_transcrito
from legereocr.salidas.pdf_vectorial import pdf_vectorial
from legereocr.salidas.traduccion import reinsertar, segmentos_traducibles, verificar_traduccion
from legereocr.salidas.word import documento_a_word

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np

    from legereocr.tipos import Documento

# Mismo objeto función (solo reciben ``doc``).
structure = estructura
layout_text = layout_texto
translatable_segments = segmentos_traducibles


def searchable_pdf(doc: Documento, source_pdf: str | Path, output: str | Path, mode: str = "faithful",
                   images: dict[int, np.ndarray] | None = None, mrc_lite: bool = False, pdfa: bool = False, *,
                   index: bool | None = None, lang: str | None = None, domain: str | None = None,
                   password: str | None = None, keep_encryption: bool = True) -> None:
    """Write the searchable PDF of ``doc`` over ``source_pdf``. Same as ``pdf_buscable``."""
    return pdf_buscable(doc, source_pdf, output, modo_es(mode), images, mrc_lite, pdfa, indice=index,
                        idioma=lang, dominio=domain, password=password, conservar_cifrado=keep_encryption)


def transcribed_pdf(doc: Documento, output: str | Path, images: dict[int, object] | None = None, *,
                    index: bool | None = None, lang: str | None = None, domain: str | None = None,
                    encryption=None) -> None:
    """Write the TRANSCRIBED PDF of ``doc``. Same as ``pdf_transcrito``."""
    return pdf_transcrito(doc, output, images, indice=index, idioma=lang, dominio=domain, cifrado=encryption)


def vector_pdf(doc: Documento, output: str | Path, images: dict[int, object] | None = None, *,
               mode: str = "calco_buscable", tol: float = 0.1, ibp: int = 6, levels: str = "rejilla",
               fill: str = "medido", pre=None, calibrate_level: bool = False) -> None:
    """Write the vector PDF of ``doc`` (traced letters). Same as ``pdf_vectorial``."""
    return pdf_vectorial(doc, output, images, modo=mode, tol=tol, ibp=ibp, niveles=levels, relleno=fill, pre=pre,
                         calibrar_nivel=calibrate_level)


def document_to_docx(doc: Documento, output: str | Path, images=None, *, models_dir: str | Path = "modelos",
                     profile=None, keep_original_breaks: bool = False) -> None:
    """Write an editable Word file (.docx) from ``doc``. Same as ``documento_a_word``."""
    return documento_a_word(doc, output, images, modelos_dir=models_dir, perfil=profile,
                            saltos_originales=keep_original_breaks)


def tables_to_excel(document: Documento, output: str | Path) -> int:
    """Write the tables of ``document`` to an .xlsx (one sheet per table). Same as ``tablas_a_excel``."""
    return tablas_a_excel(document, output)


def write_workbook(groups: Iterable[tuple[str, object]], output: str | Path) -> int:
    """Write groups of tables to an .xlsx. Same as ``escribir_libro``."""
    return escribir_libro(groups, output)


def verify_translation(doc: Documento, translations: dict[str, str]) -> list:
    """Warnings about a translation set before reinserting it. Same as ``verificar_traduccion``."""
    return verificar_traduccion(doc, translations)


def reinsert(doc: Documento, translations: dict[str, str]) -> Documento:
    """A copy of ``doc`` with ``translations`` (``{id: text}``) in place. Same as ``reinsertar``."""
    return reinsertar(doc, translations)

