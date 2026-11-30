"""Controles bidireccionales que reordenan lo que se VE (Trojan Source, CVE-2021-42574).

U+202A-202E (LRE, RLE, PDF, LRO, RLO) y U+2066-2069 (LRI, RLI, FSI, PDI) abren o cierran un tramo
cuya dirección manda sobre la de sus letras: «RLO fdp.exe PDI» se muestra «exe.pdf» en cualquier
visor. En las salidas de Legere el orden de lectura lo fija la geometría de la página, no estos
controles, así que se quitan en la ingesta (capa nativa del PDF) y otra vez en cada salida de texto.

No se tocan las MARCAS U+200E (LRM), U+200F (RLM) ni U+061C (ALM): son un carácter fuerte de ancho
cero que no abre tramo; según UAX #9 solo decide la dirección de los neutros y números vecinos y no
invierte una secuencia de letras. El texto árabe, hebreo y persa las usa a diario (cifras y signos
junto a texto RTL). Tampoco ZWJ/ZWNJ (U+200D/U+200C): forman ligaduras en persa y en las escrituras
índicas y secuencias de emoji.
"""

from __future__ import annotations

import re

__all__ = ["CONTROLES_BIDI", "RANGO_BIDI", "quitar_bidi", "contar_bidi"]

# Para componer clases de caracteres de otras expresiones (ingesta, XML).
RANGO_BIDI = "\u202a-\u202e\u2066-\u2069"
CONTROLES_BIDI = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_RE_BIDI = re.compile(f"[{RANGO_BIDI}]")


def quitar_bidi(texto: str) -> str:
    """``texto`` sin los controles de incrustación, anulación y aislamiento (el resto, intacto)."""
    texto = str(texto)
    if not _RE_BIDI.search(texto):
        return texto
    return _RE_BIDI.sub("", texto)


def contar_bidi(texto: str) -> int:
    """Cuántos controles de incrustación, anulación o aislamiento trae ``texto``."""
    return len(_RE_BIDI.findall(texto)) if texto else 0
