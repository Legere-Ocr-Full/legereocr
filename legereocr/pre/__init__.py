"""Preprocesado: diagnóstico por imagen y correcciones aplicadas solo cuando el diagnóstico lo pide."""

from . import jpeg
from .diagnostico import diagnosticar
from .geometria import estimar_skew, rellenar_cunas, rotar_sin_recorte
from .recetas import (
    afilar,
    aplanar_fondo,
    clahe,
    corregir,
    gamma_adaptativo,
    quitar_ruido,
    sauvola,
)

__all__ = [
    "jpeg",
    "diagnosticar",
    "corregir",
    "estimar_skew",
    "rellenar_cunas",
    "rotar_sin_recorte",
    "gamma_adaptativo",
    "clahe",
    "aplanar_fondo",
    "quitar_ruido",
    "afilar",
    "sauvola",
]
