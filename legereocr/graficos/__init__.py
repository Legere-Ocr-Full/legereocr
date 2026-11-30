"""Gráficos -> tabla (ver docs/DISENO.md): lector clásico de barras y sectores, opt-in (``analizar(graficos=True)``).

Sin modelos nuevos: color y geometría con OpenCV/NumPy, marcas de eje y leyenda leídas con el OCR de Legere,
calibración valor <-> píxel por ajuste robusto. ``import legereocr`` NO carga este paquete.

Modo híbrido OPT-IN (``analizar(graficos="hibrido")``, ``LEGERE_GRAFICOS=hibrido``): F2 y, donde no basta (líneas,
fuera de alcance, vacío o dudoso), PP-Chart2Table en ONNX Runtime (``hibrido``, ``chart2table``, ``c2t_modelo``).
"""
from __future__ import annotations

import logging

from .lector import leer_grafico
from .modelo import Grafico, ValorGrafico

__all__ = ["leer_grafico", "extraer_graficos", "Grafico", "ValorGrafico"]

_log = logging.getLogger("legereocr.graficos")
CLASES_GRAFICO = frozenset({"chart"})
CONF_REGION_MIN = 0.35


def extraer_graficos(pagina, imagen_bgr, regiones) -> list[Grafico]:
    """Un ``Grafico`` por cada región de clase ``chart`` de ``regiones`` (layout), leído con las líneas OCR de
    ``pagina``. ``Grafico.caja`` queda en píxeles de la imagen corregida de la página. Las regiones donde no se
    reconoce ni barras ni sectores salen con ``tipo == "desconocido"`` y sin valores."""
    out: list[Grafico] = []
    for r in regiones or []:
        if getattr(r, "clase", "") not in CLASES_GRAFICO or getattr(r, "confianza", 1.0) < CONF_REGION_MIN:
            continue
        x0, y0, x1, y1 = (float(c) for c in r.caja)
        g = leer_grafico(imagen_bgr, pagina.lineas, caja=(x0, y0, x1, y1))
        g.caja = (x0, y0, x1, y1)
        out.append(g)
    return out
