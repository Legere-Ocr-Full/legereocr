"""Carpeta de modelos de las pruebas: ``$LEGERE_MODELOS`` o, si no está definida, ``modelos/`` en la raíz del repo."""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def dir_modelos() -> Path:
    return Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
