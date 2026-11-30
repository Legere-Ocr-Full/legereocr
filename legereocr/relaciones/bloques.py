"""Agrupación de líneas en bloques y tipado heurístico (capa relacional, nivel 1).

Geometría PURA sobre el JSON canónico — sin inferencia nueva, sin palabras de
ningún dominio ni idioma (directiva de propósito general): las únicas señales
léxicas permitidas son SÍMBOLOS y DÍGITOS (viñetas, numeraciones, dos puntos).

Agrupación (``agrupar``): se recorren las líneas en orden de lectura (el
``orden`` que asignó ``post.ordenar``; sin él, el orden de la lista) y una
línea se une al bloque abierto si:

- está en la MISMA fila visual que la línea anterior (centros verticales a
  menos de media altura) — la pareja etiqueta/valor de un formulario, las
  celdas de una fila —, o
- es la fila SIGUIENTE: hueco vertical < ``FACTOR_HUECO`` veces la altura
  mediana local (las líneas del bloque + la candidata) y su rango X solapa el
  del bloque (misma columna; el orden de lectura ya separa las columnas de un
  multicolumna, esto remata los saltos diagonales);

y además su altura es SIMILAR a la del bloque (ratio <= ``RATIO_ALTURA``):
un título 1.5x más alto que el cuerpo abre bloque propio aunque esté pegado.
La excepción es un token de 1-3 caracteres más bajo que un bloque de cuerpo (no
de título) en la misma fila: el dígito suelto de una celda, cuya caja no
refleja el cuerpo de letra.
Una línea que salta hacia ARRIBA (cambio de columna o de región) siempre abre
bloque. Las líneas sin caja real (nativas, degeneradas) no forman bloques.

Tipado (``_tipar``), en este orden de precedencia:

- ``titulo``: 1-2 líneas, altura mediana > ``FACTOR_ALTURA_TITULO`` veces la
  mediana de página, texto corto (<= ``MAX_CHARS_TITULO``) — y aislado por
  construcción (el ratio de altura ya le dio bloque propio).
- ``lista``: >= 2 renglones que arrancan con viñeta o numeración
  (``_RE_ITEM_LISTA``: símbolos, dígitos o letra suelta + puntuación — jamás
  palabras) y al menos la mitad de los renglones del bloque lo hacen.
- ``tabla``: >= 3 filas visuales y la mayoría con >= 3 segmentos — una
  rejilla densa de celdas. Solo el TIPO: la estructura celda a celda es del
  módulo de tablas (nivel 3).
- ``campo_formulario``: >= 2 filas visuales y al menos la mitad parecen
  pares (dos segmentos con primer segmento corto, o un segmento con ``:``
  interior temprano o final).
- ``parrafo``: el resto (texto fluido; ``Bloque.texto()`` des-guiona).
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right, insort
from statistics import median

from legereocr.tipos import Bloque, Linea

# Hueco vertical máximo entre filas de un mismo bloque, en alturas medianas
# locales (~1.6x: el interlineado de un párrafo ronda 1.0-1.4 alturas de caja;
# el aire entre bloques distintos supera con holgura ese rango).
FACTOR_HUECO = 1.6
# Solape mínimo entre filas: negativo (media altura) tolera el jitter vertical
# del detector sin fundir bloques que de verdad se tocan.
_TOLERANCIA_SOLAPE = 0.5
# Tolerancia de "misma fila visual": media altura de la línea más alta del par
# (la misma de post.orden y salidas.layout_texto).
_TOLERANCIA_FILA = 0.5
# Ratio máximo entre la altura de la candidata y la mediana del bloque para
# unirse: 1.45 absorbe el jitter de alturas del OCR (~±20 %) y deja fuera los
# títulos (>= 1.5x el cuerpo en maquetación típica).
RATIO_ALTURA = 1.45
# En la MISMA fila, una línea de hasta estos caracteres y más baja que un bloque
# de cuerpo se une aunque pase el ratio (``_token_corto_bajo``).
MAX_CHARS_TOKEN_CORTO = 3

# --- tipado ---
FACTOR_ALTURA_TITULO = 1.3     # altura del bloque sobre la mediana de página
MAX_LINEAS_TITULO = 2
MAX_CHARS_TITULO = 90
# Regla secundaria de título (medida sobre cajas REALES del detector: el
# unclip de DBNet infla más las líneas de cuerpo —ascendentes+descendentes—
# que un título en VERSALES, y el ratio de cajas queda en ~1.15-1.25 aunque
# la fuente sea 1.6x): bloque de UNA línea corta, en la franja superior de la
# página, CENTRADO horizontalmente y no más bajo que el cuerpo. Geometría
# pura — sin mayúsculas ni palabras.
_FRACCION_Y_TITULO = 0.20      # franja superior de la página
_FRACCION_CENTRADO = 0.12      # |centro bloque - centro página| / ancho
MAX_CHARS_TITULO_CENTRADO = 60
# Viñeta o numeración al arranque del renglón: símbolos de viñeta, dígitos con
# puntuación de ítem ("1.", "12)", "(3)"), o letra/romano suelto con
# puntuación ("a)", "iv."). Solo símbolos y dígitos — sin palabras de dominio.
_RE_ITEM_LISTA = re.compile(
    r"""^\s*(?:
        [•·▪‣◦∙○●□■◆–—*\-]               # viñeta tipográfica o guion
        | \(?\d{1,3}[.)°]                # 1.  12)  (3)  2°
        | \(?[a-zA-Z][.)]                # a)  (b)  iv. (letra suelta)
        )(?:\s+|$)""",
    re.VERBOSE)
_MIN_ITEMS_LISTA = 2
_FRACCION_ITEMS_LISTA = 0.5
# Rejilla de tabla: filas con muchas celdas. >= 3 segmentos por fila en la
# mayoría de >= 3 filas — un formulario de pares típico tiene 2 segmentos.
_MIN_FILAS_TABLA = 3
_MIN_SEGMENTOS_TABLA = 3
_FRACCION_FILAS_TABLA = 0.6
# Par de formulario: primer segmento corto (una etiqueta no es una oración).
_MIN_FILAS_FORMULARIO = 2
_FRACCION_PARES_FORMULARIO = 0.5
MAX_CHARS_ETIQUETA = 48
# Una etiqueta SIN ":" además es de pocas palabras: dos fragmentos de párrafo
# de columnas vecinas (cuando el orden de lectura cayó a fila-mayor) miden
# 5+ tokens cada uno y no deben contar como par — medido en el benchmark
# sintético (43 campos falsos en multicolumna sin este tope; los renglones
# largos con ":" no lo necesitan: el ":" ya es la señal).
MAX_TOKENS_ETIQUETA_SIN_PUNTUACION = 4


def agrupar(lineas: list[Linea], ancho: int, alto: int) -> list[Bloque]:
    """Agrupa ``lineas`` en bloques tipados por geometría pura.

    ``ancho``/``alto`` (px de la página corregida) sitúan la franja superior
    y el centrado del tipado de títulos (con 0 esa señal queda desactivada);
    las líneas sin caja real o sin texto no participan. No muta nada: los
    bloques referencian las ``Linea`` originales.
    """
    utiles = [linea for linea in _en_orden_lectura(lineas)
              if linea.texto.strip() and _caja_real(linea.caja)]
    if not utiles:
        return []

    alto_linea = median(_alto(linea) for linea in utiles)
    grupos = _agrupar_lineas(utiles, alto_linea)
    return [Bloque(tipo=_tipar(grupo, alto_linea, ancho, alto),
                   caja=_envolvente(grupo), lineas=grupo)
            for grupo in grupos]


def filas_visuales(lineas: list[Linea]) -> list[list[Linea]]:
    """Filas visuales de un grupo: por cercanía de centros, segmentos por x0.

    Una línea entra a la fila abierta si su centro no se aleja de la media de
    la fila más de media altura mediana (mismo criterio que ``post.orden``).
    Cada fila sale con sus segmentos ordenados de izquierda a derecha.
    """
    if not lineas:
        return []
    tolerancia = _TOLERANCIA_FILA * median(_alto(linea) for linea in lineas)
    por_centro = sorted(lineas, key=_centro_y)
    filas: list[list[Linea]] = [[por_centro[0]]]
    suma = _centro_y(por_centro[0])
    for linea in por_centro[1:]:
        centro = _centro_y(linea)
        if centro - suma / len(filas[-1]) <= tolerancia:
            filas[-1].append(linea)
            suma += centro
        else:
            filas.append([linea])
            suma = centro
    return [sorted(fila, key=lambda ln: ln.caja[0]) for fila in filas]


# ------------------------------- agrupación -------------------------------


def _en_orden_lectura(lineas: list[Linea]) -> list[Linea]:
    if lineas and all(linea.orden >= 0 for linea in lineas):
        return sorted(lineas, key=lambda linea: linea.orden)
    return list(lineas)


def _agrupar_lineas(lineas: list[Linea], alto_linea: float) -> list[list[Linea]]:
    """Recorrido secuencial en orden de lectura: una pasada, bloques contiguos."""
    grupos: list[list[Linea]] = []
    estado: _EstadoBloque | None = None
    for linea in lineas:
        if estado is not None and _se_une(estado, linea, alto_linea):
            estado.agregar(linea)
        else:
            estado = _EstadoBloque(linea)
            grupos.append(estado.lineas)
    return grupos


class _EstadoBloque:
    """Bloque abierto con los agregados que ``_se_une`` consulta por cada línea.

    Recalcular medianas y envolventes sobre todo el bloque en cada línea costaba
    O(n^2) en un listado de miles de renglones: aquí las alturas se mantienen
    ordenadas, x0/x1 como mínimo/máximo corrientes y los centros ordenados para
    hallar la fila visual de la línea previa por bisección.
    """

    __slots__ = ("lineas", "altos", "x0", "x1", "centros", "y1s")

    def __init__(self, linea: Linea) -> None:
        self.lineas = [linea]
        self.altos = [_alto(linea)]
        self.x0 = linea.caja[0]
        self.x1 = linea.caja[2]
        self.centros = [_centro_y(linea)]
        self.y1s = [linea.caja[3]]

    def agregar(self, linea: Linea) -> None:
        self.lineas.append(linea)
        insort(self.altos, _alto(linea))
        self.x0 = min(self.x0, linea.caja[0])
        self.x1 = max(self.x1, linea.caja[2])
        centro = _centro_y(linea)
        pos = bisect_right(self.centros, centro)
        self.centros.insert(pos, centro)
        self.y1s.insert(pos, linea.caja[3])

    def y1_de_la_fila(self, previa: Linea, tolerancia: float) -> float:
        """Máx. ``y1`` de las líneas con centro a <= ``tolerancia`` del de ``previa``."""
        centro = _centro_y(previa)
        margen = tolerancia + 1e-6 * (abs(centro) + abs(tolerancia) + 1.0)
        desde = bisect_left(self.centros, centro - margen)
        hasta = bisect_right(self.centros, centro + margen)
        mejor = previa.caja[3]
        for k in range(desde, hasta):
            if abs(self.centros[k] - centro) <= tolerancia and self.y1s[k] > mejor:
                mejor = self.y1s[k]
        return mejor


def _mediana(ordenados: list[float]) -> float:
    n = len(ordenados)
    if n % 2:
        return ordenados[n // 2]
    return (ordenados[n // 2 - 1] + ordenados[n // 2]) / 2


def _mediana_con(ordenados: list[float], extra: float) -> float:
    """Mediana de ``ordenados`` + ``[extra]`` sin copiar ni reordenar la lista."""
    pos = bisect_left(ordenados, extra)

    def en(k: int) -> float:
        return ordenados[k] if k < pos else extra if k == pos else ordenados[k - 1]

    n = len(ordenados) + 1
    if n % 2:
        return en(n // 2)
    return (en(n // 2 - 1) + en(n // 2)) / 2


def _se_une(bloque: _EstadoBloque, linea: Linea, alto_linea: float) -> bool:
    previa = bloque.lineas[-1]
    alto_local = _mediana_con(bloque.altos, _alto(linea))
    if alto_local <= 0:
        return False
    alto_par = max(_alto(previa), _alto(linea))
    misma_fila = abs(_centro_y(linea) - _centro_y(previa)) <= _TOLERANCIA_FILA * alto_par
    # altura similar: un título pegado al cuerpo no se traga
    mediana_bloque = _mediana(bloque.altos)
    ratio = max(_alto(linea), mediana_bloque) / max(
        min(_alto(linea), mediana_bloque), 1e-6)
    if ratio > RATIO_ALTURA and not (
            misma_fila and _token_corto_bajo(linea, mediana_bloque)
            and mediana_bloque <= FACTOR_ALTURA_TITULO * alto_linea):
        return False
    # misma fila visual que la línea anterior (etiqueta/valor, celdas)
    if misma_fila:
        return True
    # fila siguiente: hacia abajo, hueco corto y misma columna (solape X)
    y1_fila = bloque.y1_de_la_fila(previa, _TOLERANCIA_FILA * alto_par)
    hueco = linea.caja[1] - y1_fila
    if hueco < -_TOLERANCIA_SOLAPE * alto_local or hueco >= FACTOR_HUECO * alto_local:
        return False
    return min(bloque.x1, linea.caja[2]) - max(bloque.x0, linea.caja[0]) > 0


# --------------------------------- tipado ---------------------------------


def _tipar(grupo: list[Linea], alto_linea: float, ancho_pagina: int,
           alto_pagina: int) -> str:
    filas = filas_visuales(grupo)
    if _es_titulo(grupo, alto_linea, ancho_pagina, alto_pagina):
        return "titulo"
    if _es_lista(filas):
        return "lista"
    if _es_tabla(filas):
        return "tabla"
    if _es_formulario(filas):
        return "campo_formulario"
    return "parrafo"


def _es_titulo(grupo: list[Linea], alto_linea: float, ancho_pagina: int,
               alto_pagina: int) -> bool:
    """Señal primaria: altura > 1.3x la mediana, corto. Secundaria: una línea
    corta, centrada, en la franja superior y al menos tan alta como el cuerpo
    (cazadora de títulos en versales que el unclip del detector achata)."""
    if len(grupo) > MAX_LINEAS_TITULO or alto_linea <= 0:
        return False
    alto_bloque = median(_alto(linea) for linea in grupo)
    if (alto_bloque > FACTOR_ALTURA_TITULO * alto_linea
            and sum(len(linea.texto) for linea in grupo) <= MAX_CHARS_TITULO):
        return True
    if (len(grupo) != 1 or ancho_pagina <= 0 or alto_pagina <= 0
            or alto_bloque < alto_linea
            or len(grupo[0].texto) > MAX_CHARS_TITULO_CENTRADO):
        return False
    x0, y0, x1, _ = grupo[0].caja
    centrado = abs((x0 + x1) / 2 - ancho_pagina / 2) <= _FRACCION_CENTRADO * ancho_pagina
    return centrado and y0 <= _FRACCION_Y_TITULO * alto_pagina


def _es_lista(filas: list[list[Linea]]) -> bool:
    # un ítem puede ocupar varias líneas: cuenta por RENGLÓN visual, y el
    # arranque del renglón es su segmento más a la izquierda
    arranques = [fila[0].texto for fila in filas]
    items = sum(1 for texto in arranques if _RE_ITEM_LISTA.match(texto))
    return (items >= _MIN_ITEMS_LISTA
            and items >= _FRACCION_ITEMS_LISTA * len(arranques))


def _es_tabla(filas: list[list[Linea]]) -> bool:
    if len(filas) < _MIN_FILAS_TABLA:
        return False
    densas = sum(1 for fila in filas if len(fila) >= _MIN_SEGMENTOS_TABLA)
    return densas >= _FRACCION_FILAS_TABLA * len(filas)


def _es_formulario(filas: list[list[Linea]]) -> bool:
    if len(filas) < _MIN_FILAS_FORMULARIO:
        # una sola fila visual también es formulario si es un par INEQUÍVOCO:
        # 2+ segmentos y el primero es una etiqueta corta que termina en ":"
        if len(filas) != 1 or len(filas[0]) < 2:
            return False
        primero = filas[0][0].texto.strip()
        return primero.endswith(":") and len(primero) <= MAX_CHARS_ETIQUETA + 1
    pares = sum(1 for i, fila in enumerate(filas)
                if _fila_de_par(fila, filas[i + 1] if i + 1 < len(filas) else None))
    return pares >= _FRACCION_PARES_FORMULARIO * len(filas)


def _fila_de_par(fila: list[Linea], siguiente: list[Linea] | None) -> bool:
    """¿La fila parece una pareja etiqueta/valor?

    Dos señales sin palabras de dominio: (a) dos o más segmentos con el
    primero corto (rejilla de pares), o (b) un único segmento con ``:``
    temprano o final ("Etiqueta: valor" en una sola caja, o etiqueta
    esperando valor). La señal (b) se DESCARTA si la fila siguiente arranca
    en letra minúscula: eso es texto corrido que continúa ("...lo siguiente:
    una serie de" + "obligaciones que...") y no un par — mismo criterio
    Unicode-general (``isalpha``/``islower``) del des-guionado de
    ``post.fusion``, sin idioma ni vocabulario.
    """
    primero = fila[0].texto.strip()
    if len(fila) >= 2:
        if len(primero) > MAX_CHARS_ETIQUETA:
            return False
        return (primero.endswith(":")
                or len(primero.split()) <= MAX_TOKENS_ETIQUETA_SIN_PUNTUACION)
    if siguiente is not None:
        arranque = siguiente[0].texto.strip()
        if arranque and arranque[0].isalpha() and arranque[0].islower():
            return False
    if primero.endswith(":"):
        return len(primero) <= MAX_CHARS_ETIQUETA + 1
    cabeza, dos_puntos, resto = primero.partition(":")
    return bool(dos_puntos) and bool(resto.strip()) and len(cabeza) <= MAX_CHARS_ETIQUETA


# -------------------------------- utilidades --------------------------------


def _caja_real(caja: tuple[float, float, float, float]) -> bool:
    return caja[2] > caja[0] and caja[3] > caja[1]


def _alto(linea: Linea) -> float:
    return linea.caja[3] - linea.caja[1]


def _centro_y(linea: Linea) -> float:
    return (linea.caja[1] + linea.caja[3]) / 2


def _token_corto_bajo(linea: Linea, mediana_bloque: float) -> bool:
    """¿Línea de pocos caracteres MÁS BAJA que el bloque (un dígito suelto en una celda)?

    La caja de 1-3 glifos la dicta su forma, no el cuerpo de letra: un dígito sin
    ascendentes ni descendentes sale hasta ~0.5x el cuerpo en una página degradada,
    y el ratio de alturas lo sacaba de su fila y partía la tabla en bloques.
    """
    return len(linea.texto.strip()) <= MAX_CHARS_TOKEN_CORTO and _alto(linea) < mediana_bloque


def _envolvente(grupo: list[Linea]) -> tuple[float, float, float, float]:
    return (min(ln.caja[0] for ln in grupo), min(ln.caja[1] for ln in grupo),
            max(ln.caja[2] for ln in grupo), max(ln.caja[3] for ln in grupo))
