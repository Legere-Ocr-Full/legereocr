"""Saneo de texto para salidas XML (hOCR, ALTO, Excel/OOXML, Word).

XML 1.0 solo admite ``#x9 | #xA | #xD | [#x20-#xD7FF] | [#xE000-#xFFFD] |
[#x10000-#x10FFFF]``. Un carácter fuera de ese conjunto no se puede escapar: ni
siquiera ``&#1;`` es legal. Un PDF hostil puede meter U+0001 o U+000B en la capa de
texto nativa (una ``/ToUnicode`` que mapea glifos a controles) y, sin este saneo,
el hOCR/ALTO sale mal formado y ``openpyxl`` aborta el libro entero. Se retiran
(defensa en profundidad: la ingesta no garantiza un texto limpio).

También se retiran los controles bidi de incrustación, anulación y aislamiento
(U+202A-202E, U+2066-2069; ver ``legereocr._bidi``): son XML legal, pero un visor los
obedece y «RLO fdp.exe PDI» se ve «exe.pdf».
"""

from __future__ import annotations

import re
from xml.sax.saxutils import escape

from legereocr._bidi import RANGO_BIDI

__all__ = ["texto_xml", "escapar_xml"]

# Controles C0 salvo \t \n \r, sustitutos sueltos (un str de Python puede traerlos
# y no se codifican en UTF-8), los no-caracteres U+FFFE/U+FFFF y los controles bidi.
_ILEGALES_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff" + RANGO_BIDI + "]")


def texto_xml(texto: str) -> str:
    """``texto`` sin los caracteres que XML 1.0 no admite ni los controles bidi (el resto, intacto)."""
    return _ILEGALES_XML.sub("", str(texto))


def escapar_xml(texto: str, entidades: dict[str, str] | None = None) -> str:
    """``xml.sax.saxutils.escape`` sobre el texto ya saneado con ``texto_xml``."""
    return escape(texto_xml(texto), entidades or {})
