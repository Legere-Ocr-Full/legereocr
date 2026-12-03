"""Protección del documento de ORIGEN: una salida jamás se escribe sobre la entrada.

Tronco común de todos los escritores (``svg``, ``pdf_vectorial``, ``pdf_transcrito``, ``word``, ``excel`` y los
formatos de ``reinsertar``/``traducir``) y de las fachadas de ``Legere``: la comprobación va ANTES de pagar el OCR y,
como defensa en profundidad, antes de escribir el primer byte.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["misma_ruta", "comprobar_no_es_origen"]


def misma_ruta(a: str | Path, b: str | Path) -> bool:
    """True si ambas rutas son el mismo archivo (vínculos duros, otra capitalización); si alguna no existe aún,
    comparación léxica normalizada (sin mayúsculas en Windows)."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def comprobar_no_es_origen(origen, rutas) -> None:
    """``ValueError`` si alguna salida es el documento de ``origen`` (``doc.ruta``), ANTES de escribir nada.

    Cubre los nombres numerados por página (``<salida>_p002``...), que la CLI no puede comparar de antemano."""
    for r in rutas:
        if Path(r).is_dir():
            raise ValueError(f"la ruta de salida '{r}' es una carpeta: indique el nombre del archivo a escribir")
    if not origen:
        return
    for r in rutas:
        if misma_ruta(Path(origen), Path(r)):
            raise ValueError(f"la salida '{r}' es el documento de origen y jamás se sobrescribe; elige otra ruta")


def comprobar_imagenes_de_anonimizado(doc, imagenes) -> None:
    """``ValueError`` si ``doc`` es un documento ANONIMIZADO y llegan ``imagenes``: serían las del original, sin quemar,
    y el Word, el PDF transcrito o el vectorial pegarían sus recortes (renglones dudosos, figuras) con el dato a la vista
    (D-5, reproducido). El documento anonimizado se escribe sin ``imagenes``; los píxeles quemados son la salida de
    ``anonimizar``."""
    diag = getattr(doc, "diagnostico", None)
    if imagenes and isinstance(diag, dict) and diag.get("anonimizado"):
        raise ValueError("documento anonimizado: no se admiten imagenes= (serían las del original, sin quemar); "
                         "escríbalo sin imagenes o use el PDF que produce anonimizar")
