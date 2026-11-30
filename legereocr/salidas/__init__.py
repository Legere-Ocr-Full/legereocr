"""Salidas del documento: layout-texto, PDF buscable, hOCR/ALTO, Markdown y estructura."""

from legereocr.salidas.alto import alto
from legereocr.salidas.estructura import estructura
from legereocr.salidas.excel import escribir_libro, tablas_a_excel
from legereocr.salidas.hocr import hocr
from legereocr.salidas.layout_texto import layout_texto
from legereocr.salidas.markdown import markdown
from legereocr.salidas.pdf_buscable import pdf_buscable
from legereocr.salidas.pdf_transcrito import pdf_transcrito
from legereocr.salidas.pdf_vectorial import pdf_vectorial
from legereocr.salidas.svg import svg
from legereocr.salidas.traduccion import (reinsertar, segmentos_traducibles,
                                         verificar_traduccion)
from legereocr.salidas.word import documento_a_word

# Nombres en inglés (docs/API-EN.md). ``alto``, ``hocr`` y ``markdown`` se llaman igual en los dos idiomas.
from legereocr.salidas._ingles import (document_to_docx, layout_text, reinsert, searchable_pdf, structure,
                                      tables_to_excel, transcribed_pdf, translatable_segments,
                                      vector_pdf, verify_translation, write_workbook)

__all__ = ["alto", "documento_a_word", "escribir_libro", "estructura", "hocr",
           "layout_texto", "markdown", "pdf_buscable", "pdf_transcrito", "pdf_vectorial", "svg",
           "reinsertar", "segmentos_traducibles", "tablas_a_excel",
           "verificar_traduccion",
           "document_to_docx", "layout_text", "reinsert", "searchable_pdf", "structure", "tables_to_excel",
           "transcribed_pdf", "translatable_segments", "vector_pdf", "verify_translation", "write_workbook"]
