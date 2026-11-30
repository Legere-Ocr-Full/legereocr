"""Verificación cruzada de la rejilla SLANet con clustering geométrico independiente.

SLANet alucina estructuras plausibles cuando la imagen lo confunde (tablas sin
bordes, celdas fusionadas, escaneos torcidos). Esta verificación NO usa el
modelo: cuenta filas y columnas SOLO con las cajas de las palabras ya
reconocidas, y si discrepa fuerte del conteo de SLANet la tabla se marca
``dudosa=True`` — el consumidor decide si confía.

* Filas: agrupación 1D de los centros Y de las palabras — una palabra entra a
  la fila si su centro Y solapa la banda de la fila (tolerancia 0.6 × alto
  mediano de palabra). Es el mismo principio del agrupador de líneas del
  pipeline, sobre otra señal.
* Columnas: por cada FILA VISUAL se cuentan los grupos de palabras separados
  por huecos >= 1.0 × alto mediano (el espacio entre palabras de una celda es
  ~0.3-0.5 × alto; el de columnas, mayor), y el conteo de la tabla es la MODA
  sobre las filas. La moda es la clave: una proyección global exigiría el
  valle vacío en TODAS las filas y un solo valor largo lo tapa (medido en el
  benchmark: la proyección veía 3 columnas donde había 5); una fila atípica
  (encabezado fusionado, celda desbordada) no mueve la moda.

Límites honestos (documentados, no escondidos): columnas de huecos muy
angostos (< 1 alto de palabra) se fusionan en el conteo; tablas de una sola
columna de texto largo dan señal débil. La tolerancia es ±1 en cada eje antes
de marcar dudosa.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .cruce import PalabraEnTabla

# Tolerancias del clustering, como fracción del alto mediano de palabra.
_FRACCION_FILA = 0.6
# Hueco mínimo entre grupos de una fila para contarlos como columnas distintas
# (espacio entre palabras de una celda ~0.3-0.5 × alto; entre columnas, más).
_FRACCION_HUECO_COLUMNA = 1.0
# Discrepancia tolerada entre el conteo geométrico y el de SLANet.
_TOLERANCIA_CONTEO = 1
# Fracción de palabras sin celda que por sí sola marca la tabla dudosa.
_FRACCION_SUELTAS = 0.2


@dataclass(frozen=True)
class Verificacion:
    """Resultado del contraste geometría-independiente vs rejilla SLANet."""

    filas_geometria: int
    columnas_geometria: int
    dudosa: bool
    motivo: str = ""


def _alto_mediano(palabras: list[PalabraEnTabla]) -> float:
    altos = sorted(p.caja[3] - p.caja[1] for p in palabras)
    return max(1.0, altos[len(altos) // 2])


def _filas_visuales(palabras: list[PalabraEnTabla],
                    alto_mediano: float) -> list[list[PalabraEnTabla]]:
    """Agrupa las palabras en filas visuales por centro Y (clustering 1D)."""
    ordenadas = sorted(palabras, key=lambda p: (p.caja[1] + p.caja[3]) / 2.0)
    tolerancia = alto_mediano * _FRACCION_FILA
    filas: list[list[PalabraEnTabla]] = []
    cy_anterior: float | None = None
    for palabra in ordenadas:
        cy = (palabra.caja[1] + palabra.caja[3]) / 2.0
        if cy_anterior is None or cy - cy_anterior > tolerancia:
            filas.append([])
        filas[-1].append(palabra)
        cy_anterior = cy
    return filas


def contar_filas(palabras: list[PalabraEnTabla], alto_mediano: float) -> int:
    """Filas visuales: clustering 1D de centros Y."""
    return len(_filas_visuales(palabras, alto_mediano)) if palabras else 0


def contar_columnas(palabras: list[PalabraEnTabla], alto_mediano: float) -> int:
    """Columnas visuales: MODA del nº de grupos separados por hueco, por fila.

    En cada fila visual se cuentan los grupos de palabras separados por huecos
    horizontales >= ``_FRACCION_HUECO_COLUMNA × alto_mediano``; el conteo de la
    tabla es la moda sobre todas las filas (robusta a la fila atípica: un
    encabezado fusionado o una celda desbordada no la mueven — una proyección
    global del eje X sí se rompía con un solo valor largo, medido en el
    benchmark sintético).
    """
    if not palabras:
        return 0
    hueco_min = alto_mediano * _FRACCION_HUECO_COLUMNA
    cuentas: list[int] = []
    for fila in _filas_visuales(palabras, alto_mediano):
        fila.sort(key=lambda p: p.caja[0])
        grupos = 1
        fin = fila[0].caja[2]
        for palabra in fila[1:]:
            if palabra.caja[0] - fin >= hueco_min:
                grupos += 1
            fin = max(fin, palabra.caja[2])
        cuentas.append(grupos)
    return Counter(cuentas).most_common(1)[0][0]


def verificar(palabras: list[PalabraEnTabla], n_sueltas: int,
              filas_slanet: int, columnas_slanet: int) -> Verificacion:
    """Contrasta el conteo geométrico contra la rejilla SLANet.

    ``dudosa`` si: SLANet no produjo rejilla con contenido visible; demasiadas
    palabras quedaron sin celda; o el conteo independiente de filas/columnas
    discrepa en más de ``±1`` del de SLANet.
    """
    if not palabras:
        # Sin palabras no hay señal independiente: no se puede acusar a la
        # rejilla (tabla vacía o región sin texto reconocido).
        return Verificacion(0, 0, dudosa=filas_slanet == 0,
                            motivo="" if filas_slanet else "rejilla vacía")
    alto = _alto_mediano(palabras)
    filas_geo = contar_filas(palabras, alto)
    cols_geo = contar_columnas(palabras, alto)

    motivos: list[str] = []
    if filas_slanet == 0 or columnas_slanet == 0:
        motivos.append("rejilla vacía con texto presente")
    total = len(palabras) + n_sueltas
    if total and n_sueltas / total > _FRACCION_SUELTAS:
        motivos.append(f"{n_sueltas}/{total} palabras sin celda")
    if filas_slanet and abs(filas_geo - filas_slanet) > _TOLERANCIA_CONTEO:
        motivos.append(f"filas: geometría {filas_geo} vs estructura {filas_slanet}")
    if columnas_slanet and abs(cols_geo - columnas_slanet) > _TOLERANCIA_CONTEO:
        motivos.append(f"columnas: geometría {cols_geo} vs estructura {columnas_slanet}")
    return Verificacion(filas_geo, cols_geo,
                        dudosa=bool(motivos), motivo="; ".join(motivos))
