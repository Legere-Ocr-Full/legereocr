"""Validación común del destino de las salidas a archivo (PDF buscable, Word, Excel)."""

from __future__ import annotations

from pathlib import Path


def verificar_destino(destino: Path) -> None:
    """Rechaza con un mensaje claro un destino que es una carpeta (o vacío, que resuelve a ``.``)."""
    if destino.is_dir():
        raise ValueError(f"la ruta de salida '{destino}' es una carpeta: indique el nombre del archivo a escribir")
