"""Ajuste de una rejilla candidata al OCR de la página (geometría pura, sin dominio).

Cuando los dos motores discrepan (``consenso.combinar``) hay que elegir una de las dos rejillas. Elegir por la
«calidad interna» de cada una (cobertura, llenado) no distingue una rejilla con TODAS las filas metidas en una celda de
una bien partida: ambas cubren y llenan bien. El OCR sí las distingue. Una rejilla ajusta bien si:

* cada línea del OCR cae entera en una celda (una línea cortada por una frontera es una frontera falsa);
* ninguna celda junta líneas de varias alturas que en las demás columnas forman filas (filas fusionadas), ni líneas
  separadas horizontalmente a la misma altura (columnas fusionadas): eso es una rejilla con filas o columnas de menos;
* hay pocas celdas vacías.

``ajuste(celdas, lineas, region)`` devuelve un número en [0, 1] (más alto = mejor); sirve para ``TablaVisual`` y
``Tabla`` por igual (solo usa ``caja``, ``fila``, ``rowspan`` y ``texto``).
"""

from __future__ import annotations

# Fracción mínima de solape vertical (sobre la línea más baja) para decir que dos líneas están a la misma altura.
_SOLAPE_ALTURA = 0.5
# Una línea cabe «entera» en una celda si al menos esta fracción de su área cae en ella.
_ENTERA_MIN = 0.8
# Pesos del puntaje.
_PESO_FILAS_DE_MENOS = 1.0
_PESO_PARTIDAS = 0.6
_PESO_VACIAS = 0.3
_PESO_COLUMNAS_DE_MENOS = 0.3


def _centro(caja: tuple) -> tuple[float, float]:
    return (caja[0] + caja[2]) / 2.0, (caja[1] + caja[3]) / 2.0


def _fraccion_dentro(caja: tuple, celda: tuple) -> float:
    ancho = min(caja[2], celda[2]) - max(caja[0], celda[0])
    alto = min(caja[3], celda[3]) - max(caja[1], celda[1])
    area = max(1e-6, (caja[2] - caja[0]) * (caja[3] - caja[1]))
    return max(0.0, ancho) * max(0.0, alto) / area


def _misma_altura(a: tuple, b: tuple) -> bool:
    solape = min(a[3], b[3]) - max(a[1], b[1])
    return solape >= _SOLAPE_ALTURA * min(a[3] - a[1], b[3] - b[1])


def _grupos_de_altura(cajas: list[tuple]) -> list[list[int]]:
    """Índices de ``cajas`` agrupados por altura (solape vertical con algún miembro), de arriba abajo."""
    orden = sorted(range(len(cajas)), key=lambda i: _centro(cajas[i])[1])
    grupos: list[list[int]] = []
    for i in orden:
        for g in grupos:
            if any(_misma_altura(cajas[i], cajas[j]) for j in g):
                g.append(i)
                break
        else:
            grupos.append([i])
    return grupos


def _texto(celda) -> str:
    t = celda.texto
    return (t() if callable(t) else t) or ""


def fusiones(celdas, cajas: list[tuple]) -> tuple[int, int]:
    """``(filas_de_menos, celdas_con_columnas_fusionadas)`` que el OCR delata en la rejilla ``celdas``."""
    por_celda: dict[int, list[int]] = {}
    for i, caja in enumerate(cajas):
        cx, cy = _centro(caja)
        for k, c in enumerate(celdas):
            if c.caja[0] <= cx <= c.caja[2] and c.caja[1] <= cy <= c.caja[3]:
                por_celda.setdefault(k, []).append(i)
                break
    grupos = {k: [[idx[j] for j in g] for g in _grupos_de_altura([cajas[i] for i in idx])]
              for k, idx in por_celda.items()}
    extra_por_fila: dict[int, int] = {}
    columnas = 0
    for k, gs in grupos.items():
        c = celdas[k]
        extra = 0
        horizontal = any(len(g) >= 2 for g in gs)    # líneas separadas a la misma altura: cada una era una celda
        if len(gs) >= 2:
            if horizontal:
                extra = len(gs) - 1                  # una tabla entera dentro de la celda
            else:
                mias = [cajas[g[0]] for g in gs]
                for k2, gs2 in grupos.items():       # otra celda de la fila lleva líneas a las mismas alturas
                    c2 = celdas[k2]
                    if k2 == k or len(gs2) < 2 or not (
                            c2.fila < c.fila + c.rowspan and c.fila < c2.fila + c2.rowspan):
                        continue
                    alineadas = sum(any(_misma_altura(m, cajas[g[0]]) for g in gs2) for m in mias)
                    extra = max(extra, alineadas - 1) if alineadas >= 2 else extra
        elif horizontal:
            columnas += 1
        if extra:
            extra_por_fila[c.fila] = max(extra_por_fila.get(c.fila, 0), extra)
    return sum(extra_por_fila.values()), columnas


def ajuste(celdas, lineas, region: tuple) -> float:
    """Puntaje de ajuste [0, 1] de la rejilla ``celdas`` al OCR (``lineas``) dentro de ``region``."""
    celdas = list(celdas)
    cajas = _cajas_en(lineas, region)
    if not celdas or not cajas:
        return 0.0
    n_alturas = max(1, len(_grupos_de_altura(cajas)))
    menos, columnas = fusiones(celdas, cajas)
    partidas = sum(1 for caja in cajas
                   if max(_fraccion_dentro(caja, c.caja) for c in celdas) < _ENTERA_MIN)
    vacias = sum(1 for c in celdas if not _texto(c).strip())
    puntaje = (1.0 - _PESO_FILAS_DE_MENOS * min(1.0, menos / n_alturas)
               - _PESO_PARTIDAS * partidas / len(cajas)
               - _PESO_VACIAS * vacias / len(celdas)
               - _PESO_COLUMNAS_DE_MENOS * columnas / len(celdas))
    return max(0.0, min(1.0, puntaje))


def _cajas_en(lineas, region: tuple) -> list[tuple]:
    x0, y0, x1, y1 = region
    cajas = []
    for linea in lineas or []:
        if (linea.texto or "").strip():
            cx, cy = _centro(linea.caja)
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                cajas.append(tuple(float(v) for v in linea.caja))
    return cajas


def texto_en_2d(celdas, lineas, region: tuple) -> bool:
    """¿Alguna celda lleva líneas del OCR repartidas en dos dimensiones (varias a la misma altura, separadas)?

    Una columna de texto (párrafo, lista) no lo hace; las etiquetas de los ejes de un gráfico sí.
    """
    cajas = _cajas_en(lineas, region)
    if not cajas:
        return False
    menos, columnas = fusiones(list(celdas), cajas)
    return menos > 0 or columnas > 0
