"""Conciliación de las cajas de celda con la estructura de SLANeXt (para que ``xl`` no dependa de que cuadren).

Portado y adaptado de PaddleX (Apache-2.0, Copyright (c) 2024 PaddlePaddle Authors):
``paddlex/inference/pipelines/table_recognition/pipeline_v2.py`` (``cells_det_results_reprocessing`` y su
``combine_rectangles``, KMeans sobre centros) y ``table_recognition_post_processing_v2.py``
(``sort_table_cells_boxes``, ``find_row_start_index``, ``match_table_and_ocr``).

Qué hace Paddle: la estructura (tokens HTML) sale entera de SLANeXt; el RT-DETR de celdas solo aporta
geometría para repartir el texto. Si el detector da distinto número de celdas que ``<td>`` del modelo de
estructura: con de MÁS se quedan las de mayor puntaje; con de MENOS se completan con las cajas de texto que
ninguna celda cubre (agrupadas por KMeans); si quedan <= 60 % de las celdas necesarias, se agrupan TODAS las
cajas de texto en N cúmulos.

Diferencias propias (medidas en ``benchmark/tablas/RESULTADOS-EXTERNOS.md``):

* las cajas de texto son las de PALABRA que Legere ya tiene (no las de línea): una línea que cruza celdas no
  hay que partirla ni re-reconocerla, cada palabra cae en su celda;
* el emparejado con los ``td`` usa los conteos por fila de la propia estructura (se ordenan las cajas por su
  borde superior y se parten en trozos del tamaño de cada fila), no bandas con tolerancia fija en píxeles;
* KMeans en numpy puro (k-means++ con semilla fija): sin scikit-learn.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

Caja = tuple[float, float, float, float]

# Umbrales de Paddle (``cells_det_results_reprocessing``).
_IOU_CUBIERTA = 0.6
_FRACCION_MINIMA = 0.6
# Fracción de cajas que pueden cruzar un canal entre columnas (encabezados con colspan) antes de descartarlo.
_TOLERANCIAS_CANAL = (0.0, 0.03, 0.06, 0.12, 0.2)


def kmeans(puntos: np.ndarray, k: int, semilla: int = 0, iteraciones: int = 100) -> np.ndarray:
    """Etiquetas KMeans (k-means++, Lloyd) de ``puntos`` (N x 2). Determinista para una semilla."""
    n = len(puntos)
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng(semilla)
    centros = [puntos[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((puntos[:, None, :] - np.array(centros)[None]) ** 2).sum(-1), axis=1)
        total = d2.sum()
        if total <= 0:
            idx = int(rng.integers(n))
        else:
            idx = int(rng.choice(n, p=d2 / total))
        centros.append(puntos[idx])
    centros = np.array(centros, dtype=float)
    etiquetas = np.zeros(n, dtype=int)
    for _ in range(iteraciones):
        d2 = ((puntos[:, None, :] - centros[None]) ** 2).sum(-1)
        nuevas = d2.argmin(axis=1)
        if np.array_equal(nuevas, etiquetas) and _ > 0:
            break
        etiquetas = nuevas
        for j in range(k):
            m = etiquetas == j
            if m.any():
                centros[j] = puntos[m].mean(axis=0)
    return etiquetas


def combinar_en_n(cajas: list[Caja], n: int) -> list[Caja]:
    """``combine_rectangles`` de Paddle: ``n`` cajas envolventes de los cúmulos KMeans de los centros."""
    if n <= 0:
        return []
    if n >= len(cajas):
        return [tuple(c) for c in cajas]
    arr = np.asarray(cajas, dtype=float)
    centros = np.stack([(arr[:, 0] + arr[:, 2]) / 2, (arr[:, 1] + arr[:, 3]) / 2], axis=1)
    etiquetas = kmeans(centros, n)
    salida: list[Caja] = []
    for j in range(n):
        m = etiquetas == j
        if not m.any():
            continue
        g = arr[m]
        salida.append((float(g[:, 0].min()), float(g[:, 1].min()), float(g[:, 2].max()), float(g[:, 3].max())))
    return salida


def _cubierta(texto: Caja, celda: Caja) -> float:
    """Fracción del área de la caja de TEXTO que cae dentro de la celda (el 'IoU' de Paddle)."""
    iw = min(texto[2], celda[2]) - max(texto[0], celda[0])
    ih = min(texto[3], celda[3]) - max(texto[1], celda[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    area = (texto[2] - texto[0]) * (texto[3] - texto[1])
    return (iw * ih) / area if area > 0 else 0.0


def completar_celdas(celdas: list[Caja], puntajes: list[float] | None, cajas_texto: list[Caja],
                     n: int) -> list[Caja]:
    """Deja exactamente ``n`` cajas de celda a partir del detector y las cajas de texto (Paddle)."""
    celdas = [tuple(c) for c in celdas]
    mas = False
    if len(celdas) == n:
        return celdas
    if len(celdas) > n:
        mas = True
        pts = np.asarray(puntajes if puntajes is not None else [1.0] * len(celdas), dtype=float)
        orden = np.argsort(-pts, kind="stable")[:n]
        celdas = [celdas[i] for i in orden]
    huerfanas: list[Caja] = []
    for t in cajas_texto:
        acumulado = 0.0
        cubierta = False
        for c in celdas:
            f = _cubierta(t, c)
            if f > 0:
                acumulado += f
            if f >= _IOU_CUBIERTA or acumulado >= _IOU_CUBIERTA:
                cubierta = True
                break
        if not cubierta:
            huerfanas.append(tuple(t))
    if not huerfanas:
        final = celdas
    elif mas:
        final = combinar_en_n(celdas + huerfanas, n)
    else:
        final = celdas + combinar_en_n(huerfanas, n - len(celdas))
    if len(final) <= _FRACCION_MINIMA * n and cajas_texto:
        final = combinar_en_n([tuple(t) for t in cajas_texto], n)
    return final


def td_por_fila(rejilla) -> list[int]:
    """Cantidad de celdas que EMITE cada fila lógica (una de rowspan cuenta solo en su fila de origen)."""
    cuentas = [0] * rejilla.n_filas
    for c in rejilla.celdas:
        if 0 <= c.fila < len(cuentas):
            cuentas[c.fila] += 1
    return cuentas


def ordenar_por_filas(cajas: list[Caja], cuentas: list[int]) -> list[Caja]:
    """Ordena las cajas en el orden de emisión de los ``td``: por borde superior, en trozos del tamaño de cada
    fila de la estructura, y dentro de cada trozo por X."""
    por_y = sorted(cajas, key=lambda c: (c[1], c[0]))
    salida: list[Caja] = []
    i = 0
    for n in cuentas:
        trozo = por_y[i:i + n]
        i += n
        salida.extend(sorted(trozo, key=lambda c: c[0]))
    salida.extend(sorted(por_y[i:], key=lambda c: (c[1], c[0])))
    return salida


def reasignar_con_conciliacion(rejilla, cajas_detector: list[Caja], puntajes: list[float] | None,
                               cajas_texto: list[Caja]):
    """Rejilla de SLANeXt con una caja por celda, aunque el detector no cuadre. ``None`` sin base alguna."""
    n = len(rejilla.celdas)
    if n == 0 or (not cajas_detector and not cajas_texto):
        return None
    cajas = completar_celdas(cajas_detector, puntajes, cajas_texto, n)
    if len(cajas) != n:
        return None
    ordenadas = ordenar_por_filas(cajas, td_por_fila(rejilla))
    celdas = sorted(rejilla.celdas, key=lambda c: (c.fila, c.columna))
    nuevas = [replace(c, caja=tuple(ordenadas[i])) for i, c in enumerate(celdas)]
    return type(rejilla)(rejilla.n_filas, rejilla.n_columnas, nuevas, rejilla.confianza, rejilla.tokens)


def _cortes(intervalos: list[tuple[float, float]], k: int, largo: float, tolerancia: float) -> list[float] | None:
    """``k - 1`` cortes en un eje: centros de los ``k - 1`` huecos más anchos del perfil de cobertura.

    Un hueco es un tramo cubierto por pocas cajas (``tolerancia``): unas pocas palabras que cruzan columnas
    (encabezados con colspan) no tapan el canal. ``None`` si no hay tantos huecos como cortes.
    """
    if k <= 1:
        return []
    paso = max(1.0, largo / 2000.0)
    n = int(largo / paso) + 2
    cobertura = np.zeros(n, dtype=int)
    for a, b in intervalos:
        cobertura[max(0, int(a / paso)):min(n, int(b / paso) + 1)] += 1
    libre = cobertura <= tolerancia
    # el borde de la tabla no es un canal: solo los huecos ENTRE contenido
    ocupado = np.flatnonzero(cobertura > tolerancia)
    if len(ocupado) == 0:
        return None
    huecos = []
    i = int(ocupado[0])
    fin = int(ocupado[-1])
    while i <= fin:
        if libre[i]:
            j = i
            while j <= fin and libre[j]:
                j += 1
            huecos.append(((j - i) * paso, (i + j) / 2.0 * paso))
            i = j
        else:
            i += 1
    if len(huecos) < k - 1:
        return None
    mejores = sorted(huecos, key=lambda h: -h[0])[:k - 1]
    return sorted(c for _, c in mejores)


def _cortes_filas(cajas: list[Caja], k: int, alto: float) -> list[float]:
    """``k - 1`` cortes horizontales: se agrupan las cajas en líneas de texto (por centro Y) y se corta en los
    ``k - 1`` saltos más grandes entre líneas; con menos líneas que filas se subdivide la banda más alta."""
    if k <= 1:
        return []
    alturas = sorted(c[3] - c[1] for c in cajas)
    tol = 0.5 * max(1.0, alturas[len(alturas) // 2])
    centros = sorted((c[1] + c[3]) / 2.0 for c in cajas)
    lineas: list[list[float]] = [[centros[0]]]
    for y in centros[1:]:
        if y - lineas[-1][-1] > tol:
            lineas.append([y])
        else:
            lineas[-1].append(y)
    med = [float(np.mean(l)) for l in lineas]
    saltos = [(med[i + 1] - med[i], (med[i] + med[i + 1]) / 2.0) for i in range(len(med) - 1)]
    cortes = sorted(c for _, c in sorted(saltos, key=lambda s: -s[0])[:k - 1])
    while len(cortes) < k - 1:
        bordes = [0.0, *cortes, alto]
        j = int(np.argmax(np.diff(bordes)))
        cortes = sorted([*cortes, (bordes[j] + bordes[j + 1]) / 2.0])
    return cortes


def rejilla_por_geometria(rejilla, cajas_texto: list[Caja], ancho: float, alto: float):
    """Pone a cada celda una caja ajustando la rejilla LÓGICA de la estructura a las cajas de texto.

    Los canales entre columnas y los saltos entre filas se buscan en los huecos del texto (``_cortes``); la caja
    de una celda es la unión de las bandas que cubre su rowspan x colspan. Sirve cuando el detector de celdas
    no aporta (escaneos degradados). ``None`` si el texto no muestra tantos canales como la estructura exige.
    """
    if not rejilla.celdas or not cajas_texto:
        return None
    n = len(cajas_texto)
    cx = None
    for fraccion in _TOLERANCIAS_CANAL:
        cx = _cortes([(c[0], c[2]) for c in cajas_texto], rejilla.n_columnas, ancho,
                     int(np.ceil(fraccion * n)))
        if cx is not None:
            break
    cy = _cortes_filas(cajas_texto, rejilla.n_filas, alto)
    if cx is None:
        return None
    bx = [0.0, *cx, float(ancho)]
    by = [0.0, *cy, float(alto)]
    nuevas = []
    for c in rejilla.celdas:
        f1 = min(c.fila + c.rowspan, rejilla.n_filas)
        c1 = min(c.columna + c.colspan, rejilla.n_columnas)
        nuevas.append(replace(c, caja=(bx[c.columna], by[c.fila], bx[c1], by[f1])))
    return type(rejilla)(rejilla.n_filas, rejilla.n_columnas, nuevas, rejilla.confianza, rejilla.tokens)
