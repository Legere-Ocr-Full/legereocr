"""Postproceso: orden de lectura, filtrado por confianza, calidad, calibración y fusión."""

from legereocr.post.calibracion import TEMPERATURA, calibrar
from legereocr.post.confianza import (
    UMBRAL_CONF_BAJA,
    filtrar,
    lineas_confiables,
    resumen_confianza,
)
from legereocr.post.fusion import fusionar
from legereocr.post.orden import ordenar

__all__ = ["TEMPERATURA", "UMBRAL_CONF_BAJA", "calibrar", "filtrar", "fusionar",
           "lineas_confiables", "ordenar", "resumen_confianza"]
