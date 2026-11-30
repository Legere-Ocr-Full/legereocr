"""Renglones de separador de un ticket (``-----``, ``=====``, ``*****``, ``.....``) y su traducción a regla.

Un renglón hecho SOLO de estos signos, de 4 o más, es un separador: en Markdown es una regla (``---``, con renglones en
blanco alrededor: pegada a una línea de texto, ``---`` o ``===`` la vuelve título) y en Word es un borde inferior de
párrafo. Lo que lleve una sola letra o cifra NO es separador. ``LEGERE_SEPARADORES=0`` lo apaga.
"""
from __future__ import annotations
from .. import _entorno

import os

_SIGNOS = frozenset("-=_*.~\u2013\u2014\u2212\u00b7\u2022\u2500\u2550")
MINIMO = 4


def activo() -> bool:
    return _entorno.booleano("LEGERE_SEPARADORES", True)


def es_separador(texto: str) -> bool:
    """``True`` si el renglón son solo signos de separador (4 o más, ignorando espacios)."""
    s = "".join(texto.split())
    if len(s) < MINIMO or not all(c in _SIGNOS for c in s):
        return False
    if set(s) == {"*"} and all(len(g) == 4 for g in texto.split()):
        return False   # ``****`` / ``**** ****``: dígitos de tarjeta u otro dato enmascarado (el medio lo tapó la imagen)
    return True


def reglas_en_texto(texto: str) -> str:
    """El texto de un bloque con cada renglón separador cambiado por una regla ``---`` entre renglones en blanco.

    Sin renglones separadores devuelve el MISMO texto (identidad)."""
    if not activo() or "\n" not in texto and not es_separador(texto):
        return texto
    lineas = texto.split("\n")
    if not any(es_separador(ln) for ln in lineas):
        return texto
    salida: list[str] = []
    for ln in lineas:
        if es_separador(ln):
            salida.extend(["", "---", ""])
        else:
            salida.append(ln)
    return _compacta("\n".join(salida), texto)


def _compacta(texto: str, original: str) -> str:
    """Quita los renglones en blanco de más (nunca dos seguidos) y los de los extremos si el original no los traía."""
    import re

    t = re.sub(r"\n{3,}", "\n\n", texto)
    if not original.startswith("\n"):
        t = t.lstrip("\n")
    if not original.endswith("\n"):
        t = t.rstrip("\n")
    return t
