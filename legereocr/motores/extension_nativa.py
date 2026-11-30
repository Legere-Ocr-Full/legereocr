"""Extensión nativa de Tesela (el motor Tesela en Rust): el módulo ``tesela``, con una versión mínima.

El nombre de antes, ``motor_propio``, ya no se importa: ningún módulo con ese nombre expone ``__version__`` (se añadió
con el de ``tesela``), así que nunca
pasaría el chequeo, y cada nombre de más es uno más que se puede plantar en ``sys.path``.
"""
from __future__ import annotations

import importlib
import importlib.util
import re

NOMBRE = "tesela"
# La primera versión que expone ``__version__``; las anteriores fallan en la primera página (``estricto``).
VERSION_MINIMA = (0, 0, 1)


def disponible() -> bool:
    """¿Se encuentra el módulo? (sin importarlo; la versión se comprueba en ``importar``)."""
    return importlib.util.find_spec(NOMBRE) is not None


def version_de(texto: object) -> tuple[int, int, int] | None:
    """``"X.Y.Z[-pre]"`` → ``(X, Y, Z)``; ``None`` si no es una versión."""
    if not isinstance(texto, str):
        return None
    m = re.fullmatch(r"(\d{1,6})\.(\d{1,6})\.(\d{1,6})(?:[-+.][0-9A-Za-z.+-]*)?", texto.strip())
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def importar():
    """Importa ``tesela`` y exige ``__version__`` >= ``VERSION_MINIMA``; ``ImportError`` si falta o es vieja."""
    modulo = importlib.import_module(NOMBRE)
    version = version_de(getattr(modulo, "__version__", None))
    if version is None or version < VERSION_MINIMA:
        minima = ".".join(map(str, VERSION_MINIMA))
        vista = getattr(modulo, "__version__", "sin __version__")
        raise ImportError(f"la extensión 'tesela' es {str(vista)[:40]!r} y Legere pide >= {minima}: recompílela")
    return modulo
