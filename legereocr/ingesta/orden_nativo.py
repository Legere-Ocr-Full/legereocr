"""Orden de lectura y segmentación de la capa de texto nativa por GEOMETRÍA.

El orden en que un PDF emite su texto (el del content stream) no es el orden
visual: los contratos que generan algunos portales traen la capa en una
disposición tabular desordenada (celdas por columnas, etiquetas y valores
barajados). pdfium parte «líneas» por su heurística de saltos y, cuando
varios fragmentos comparten renglón, los pega en una sola línea; el texto
plano y la capa relacional (que espera segmentos como los de un detector)
pierden los pares etiqueta→valor.

Aquí se reconstruye lo que ve un lector, con las cajas MEDIDAS de las palabras:

1. Las palabras de todas las líneas se agrupan en renglones visuales (solape
   vertical de cajas) y se ordenan por x.
2. Cada renglón se parte en SEGMENTOS donde el hueco entre palabras supera
   ``FACTOR_HUECO`` alturas (celda/columna distinta, no espacio de palabra).
3. Los segmentos se ordenan con el mismo XY-cut del OCR (``post.orden``).

Conservador: si alguna línea trae palabras sin caja (el texto no se podría
reconstruir completo) o el resultado es el mismo texto por líneas que ya
había, se devuelve la entrada intacta, de modo que las páginas ordenadas y sin
columnas siguen byte-idénticas al camino clásico.
"""

from __future__ import annotations

from statistics import median

# Hueco entre palabras (en alturas de la palabra más alta de la pareja) a partir
# del cual el renglón se parte en otro segmento. Un espacio normal mide ~0.25-0.4
# alturas, un justificado amplio ~1; celdas y pares etiqueta/valor, >= 2.
FACTOR_HUECO = 1.5
# Solape vertical mínimo (fracción del alto menor) para que una palabra
# pertenezca al renglón en curso.
SOLAPE_RENGLON = 0.5


def _union(cajas) -> tuple[float, float, float, float]:
    return (min(c[0] for c in cajas), min(c[1] for c in cajas),
            max(c[2] for c in cajas), max(c[3] for c in cajas))


def _renglones(palabras: list) -> list[list]:
    """Agrupa palabras en renglones visuales (cada renglón ordenado por x)."""
    orden = sorted(palabras, key=lambda p: (p.caja_pt[1] + p.caja_pt[3], p.caja_pt[0]))
    renglones: list[list] = []
    banda: tuple[float, float] | None = None
    for p in orden:
        _, y0, _, y1 = p.caja_pt
        if renglones and banda is not None:
            solape = min(y1, banda[1]) - max(y0, banda[0])
            if solape >= SOLAPE_RENGLON * min(y1 - y0, banda[1] - banda[0]):
                renglones[-1].append(p)
                banda = (min(banda[0], y0), max(banda[1], y1))
                continue
        renglones.append([p])
        banda = (y0, y1)
    for r in renglones:
        r.sort(key=lambda p: p.caja_pt[0])
    return renglones


def _segmentos(renglon: list) -> list[list]:
    segs: list[list] = [[renglon[0]]]
    for ant, p in zip(renglon, renglon[1:]):
        hueco = p.caja_pt[0] - max(q.caja_pt[2] for q in segs[-1])
        alto = max(ant.caja_pt[3] - ant.caja_pt[1], p.caja_pt[3] - p.caja_pt[1])
        if hueco > FACTOR_HUECO * alto:
            segs.append([p])
        else:
            segs[-1].append(p)
    return segs


# Calle de columnas: hueco horizontal, libre de palabras en TODA la página, de al menos este múltiplo de la altura
# mediana de palabra. Con calles así las columnas se leen una tras otra (el XY-cut sobre renglones alineados cortaba
# por el interlineado y las intercalaba).
FACTOR_CALLE = 2.0
MIN_PALABRAS_COLUMNA = 20
# Cada columna debe llevar al menos esta fracción de las palabras: una columna angosta y corta (rótulos de un formulario,
# margen) no es una columna de lectura, y leerla entera antes que el resto separaría cada rótulo de su valor.
FRACCION_MIN_COLUMNA = 0.2


# Una columna de lectura lleva renglones de varias palabras; las celdas de una tabla o de un formulario, una o dos.
# Leer esas «columnas» enteras separa cada etiqueta de su valor (página real: 25 rótulos y luego sus 22 valores).
PALABRAS_MIN_POR_RENGLON = 4


def _es_prosa(grupo: list) -> bool:
    return median(len(r) for r in _renglones(grupo)) >= PALABRAS_MIN_POR_RENGLON


# Tabla con celdas de varias palabras: sus filas arrancan a la MISMA altura en todas las columnas y cada fila separada
# de la anterior por un hueco mayor que el interlineado. En prosa a columnas los párrafos no coinciden entre columnas.
FACTOR_HUECO_FILA = 0.5
MIN_FILAS_SINCRONIZADAS = 3


def _arranques(grupo: list) -> tuple[list[float], float]:
    """Alturas (borde superior) donde arranca un bloque tras un hueco entre renglones mayor que el normal, y la
    altura mediana de palabra."""
    rens = sorted(((min(p.caja_pt[1] for p in r), max(p.caja_pt[3] for p in r)) for r in _renglones(grupo)))
    alto = median(p.caja_pt[3] - p.caja_pt[1] for p in grupo)
    arranques = []
    fin = rens[0][1] if rens else 0.0
    for top, bajo in rens[1:]:
        if top - fin > FACTOR_HUECO_FILA * alto:
            arranques.append(top)
        fin = max(fin, bajo)
    return arranques, alto


def _filas_sincronizadas(grupos: list[list]) -> bool:
    medidos = [_arranques(g) for g in grupos]
    if any(len(a) < MIN_FILAS_SINCRONIZADAS for a, _ in medidos):
        return False
    tol = 0.5 * max(paso for _, paso in medidos)
    comunes = [y for y in medidos[0][0] if all(any(abs(y - z) <= tol for z in a) for a, _ in medidos[1:])]
    return len(comunes) >= MIN_FILAS_SINCRONIZADAS


def _columnas(palabras: list) -> list[list]:
    """Palabras repartidas por calles verticales que ninguna palabra cruza; ``[palabras]`` si no hay calle clara."""
    if len(palabras) < 2 * MIN_PALABRAS_COLUMNA:
        return [palabras]
    minimo = FACTOR_CALLE * median(p.caja_pt[3] - p.caja_pt[1] for p in palabras)
    orden = sorted(palabras, key=lambda p: p.caja_pt[0])
    grupos = [[orden[0]]]
    derecha = orden[0].caja_pt[2]
    for p in orden[1:]:
        if p.caja_pt[0] - derecha >= minimo:
            grupos.append([p])
        else:
            grupos[-1].append(p)
        derecha = max(derecha, p.caja_pt[2])
    if len(grupos) < 2 or any(len(g) < max(MIN_PALABRAS_COLUMNA, FRACCION_MIN_COLUMNA * len(palabras)) for g in grupos):
        return [palabras]
    if not all(_es_prosa(g) for g in grupos):
        return [palabras]            # celdas de tabla o formulario: cada rótulo con su valor, no una columna tras otra
    if _filas_sincronizadas(grupos):
        return [palabras]            # tabla de celdas con texto: se lee fila a fila, no columna a columna
    return grupos


def ordenar_lineas_nativas(lineas: list, ancho_pt: float, alto_pt: float) -> list:
    """``LineaNativa`` en orden de lectura geométrico (ver docstring del módulo)."""
    if len(lineas) < 2:
        return lineas
    utiles = [ln for ln in lineas if ln.texto.strip()]
    for ln in utiles:
        if not ln.palabras or len(ln.palabras) != len(ln.texto.split()):
            return lineas        # hay texto sin caja: no se puede reconstruir completo
    palabras = [p for ln in utiles for p in ln.palabras]
    if not palabras:
        return lineas

    from .pdf import LineaNativa            # ciclo: pdf.py importa este módulo
    from ..post.orden import ordenar
    from ..tipos import Linea

    columnas = _columnas(palabras)
    nuevas = []
    trozos = []
    for col in columnas:
        ini = len(nuevas)
        for renglon in _renglones(col):
            for seg in _segmentos(renglon):
                nuevas.append(LineaNativa(texto=" ".join(p.texto for p in seg),
                                          caja_pt=_union([p.caja_pt for p in seg]),
                                          palabras=tuple(seg)))
        trozos.append((ini, len(nuevas)))
    if len(columnas) == 1:
        antes = [ln.texto.split() for ln in utiles]
        if [ln.texto.split() for ln in nuevas] == antes:
            return lineas                    # ya venía ordenada y segmentada
    salida = []
    for ini, fin in trozos:
        grupo = nuevas[ini:fin]
        marcas = [Linea(texto=str(i), caja=ln.caja_pt, confianza=1.0, palabras=[]) for i, ln in enumerate(grupo)]
        try:
            en_orden = ordenar(marcas, int(round(ancho_pt)), int(round(alto_pt)))
        except Exception:
            return lineas
        if len(en_orden) != len(grupo):
            return lineas
        salida.extend(grupo[int(m.texto)] for m in en_orden)
    return salida
