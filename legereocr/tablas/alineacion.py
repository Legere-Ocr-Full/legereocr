"""Rejilla de respaldo por ALINEACIÓN DEL TEXTO (tablas sin reglas verticales).

SLANet cuenta mal las columnas de una tabla sin bordes (medido en
``ejemplos/registro_tabla_escaneado.pdf``: 2 columnas donde el texto alinea 4,
con las celdas revueltas). La verificación geométrica ya lo detecta
(``verificacion.verificar``: «columnas: geometría 4 vs estructura 2»), pero se
quedaba en marcar la tabla ``dudosa``. Este módulo construye una rejilla desde
las mismas cajas de palabra — sin modelo — y solo la ofrece cuando la
alineación es inequívoca:

* las filas modales (las que traen exactamente la moda de grupos separados por
  hueco, ``verificacion.contar_columnas``) son >= ``_FRACCION_FILAS_MODALES`` de
  las filas y al menos ``_MIN_FILAS_MODALES``;
* las extensiones horizontales de cada columna, medidas sobre las filas
  modales, NO se solapan entre columnas vecinas (hay un canal vacío real).

Las columnas son las franjas entre los canales; las filas, las bandas
verticales de cada fila visual (repartidas hasta el punto medio del hueco con
la siguiente). Una fila con menos grupos que la moda (TOTAL, título) cae en
las columnas que sus palabras ocupan. Núcleo agnóstico: solo geometría.
"""

from __future__ import annotations

from collections import Counter

from .cruce import PalabraEnTabla
from .estructura import CeldaEstructura, RejillaTabla
from .verificacion import _alto_mediano, _filas_visuales

_FRACCION_HUECO_COLUMNA = 1.0
_MIN_FILAS_MODALES = 3
_FRACCION_FILAS_MODALES = 0.6
_MIN_COLUMNAS = 2
# Confianza nominal de la rejilla (no hay probabilidad de modelo): deliberadamente
# media, para que el consumidor no la confunda con una salida aprendida.
_CONFIANZA_REJILLA = 0.6


def _grupos_de_fila(fila: list[PalabraEnTabla], hueco_min: float
                    ) -> list[tuple[float, float]]:
    """Extensiones X de los grupos de palabras separados por hueco >= hueco_min."""
    fila = sorted(fila, key=lambda p: p.caja[0])
    grupos = [[fila[0].caja[0], fila[0].caja[2]]]
    for palabra in fila[1:]:
        if palabra.caja[0] - grupos[-1][1] >= hueco_min:
            grupos.append([palabra.caja[0], palabra.caja[2]])
        else:
            grupos[-1][1] = max(grupos[-1][1], palabra.caja[2])
    return [(a, b) for a, b in grupos]


def rejilla_por_alineacion(palabras: list[PalabraEnTabla],
                           region: tuple[float, float, float, float]
                           ) -> RejillaTabla | None:
    """Rejilla desde la alineación del texto, o ``None`` si no es inequívoca.

    Las cajas de las celdas quedan en coordenadas de la PÁGINA (la misma
    región que recibe ``palabras``); el llamador las traslada si necesita
    coordenadas del recorte.
    """
    if len(palabras) < 2 * _MIN_COLUMNAS:
        return None
    alto = _alto_mediano(palabras)
    filas = _filas_visuales(palabras, alto)
    if len(filas) < _MIN_FILAS_MODALES:
        return None
    hueco_min = alto * _FRACCION_HUECO_COLUMNA
    grupos = [_grupos_de_fila(fila, hueco_min) for fila in filas]
    n_cols, n_modal = Counter(len(g) for g in grupos).most_common(1)[0]
    if (n_cols < _MIN_COLUMNAS or n_modal < _MIN_FILAS_MODALES
            or n_modal < _FRACCION_FILAS_MODALES * len(filas)):
        return None
    modales = [g for g in grupos if len(g) == n_cols]
    extensiones = [(min(g[k][0] for g in modales), max(g[k][1] for g in modales))
                   for k in range(n_cols)]
    if any(extensiones[k][1] >= extensiones[k + 1][0] for k in range(n_cols - 1)):
        return None                       # sin canal vacío entre columnas

    x0, y0, x1, y1 = region
    cortes_x = [x0] + [(extensiones[k][1] + extensiones[k + 1][0]) / 2.0
                       for k in range(n_cols - 1)] + [x1]
    bandas = [(min(p.caja[1] for p in fila), max(p.caja[3] for p in fila))
              for fila in filas]
    cortes_y = [y0] + [(bandas[i][1] + bandas[i + 1][0]) / 2.0
                       for i in range(len(bandas) - 1)] + [y1]

    celdas = [
        CeldaEstructura(fila=i, columna=k,
                        caja=(cortes_x[k], cortes_y[i], cortes_x[k + 1], cortes_y[i + 1]),
                        confianza=_CONFIANZA_REJILLA)
        for i in range(len(filas)) for k in range(n_cols)]
    return RejillaTabla(n_filas=len(filas), n_columnas=n_cols, celdas=celdas,
                        confianza=_CONFIANZA_REJILLA)
