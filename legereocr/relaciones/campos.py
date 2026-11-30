"""Detección de parejas etiqueta → valor (capa relacional, nivel 2).

Señales GEOMÉTRICAS y de PUNTUACIÓN solamente — sin listas de palabras
esperadas, sin dominio, sin idioma (directiva de propósito general):

1. Inline: una línea "Etiqueta: valor" con la etiqueta corta antes del primer
   ``:`` seguido de espacio (``_RE_INLINE``). La caja se parte por las cajas
   de palabra reales si las hay; si no, proporcional al texto.
2. Mismo renglón: una etiqueta corta que TERMINA en ``:`` toma como valor los
   segmentos a su derecha en la misma fila visual (tolerancia media línea),
   hasta el siguiente segmento-etiqueta — una fila puede traer varios pares.
3. Valor debajo: una etiqueta con ``:`` sin nada a su derecha toma el primer
   segmento de la fila SIGUIENTE alineado a su borde izquierdo (|Δx0| <= 1
   altura) a hueco corto (< ``FACTOR_HUECO`` alturas), si ese segmento no es
   a su vez etiqueta.
4. Rejilla sin ``:``: en bloques ``campo_formulario`` con columna izquierda
   consistente (el borde izquierdo del bloque recibe el primer segmento de
   2+ filas — ``_columna_izquierda``), los primeros segmentos CORTOS de esa
   columna son etiquetas aunque no traigan ``:``; con 4+ segmentos cortos la
   fila se lee como pares alternados.

Dónde se busca, por tipo de bloque (la precisión manda — meta P >= 0.85):

- ``campo_formulario``: todas las señales.
- ``titulo`` y ``parrafo`` de <= 2 líneas: inline y mismo renglón con ``:``
  (un par suelto puede caer tipado párrafo sin vecinos).
- ``parrafo`` de 3+ líneas, ``lista`` y ``tabla``: NO se buscan campos — el
  texto corrido con dos puntos ("...lo siguiente:") fabricaría pares falsos,
  y las celdas de una tabla son del nivel 3.

``confianza`` del campo: la mínima OCR de las líneas implicadas, multiplicada
por ``SENAL_DEBIL`` cuando la pareja se sostiene SOLO en geometría (valor
debajo, rejilla sin ``:``) — el consumidor distingue así la evidencia fuerte
de la posicional.
"""

from __future__ import annotations

import re

from legereocr.relaciones.bloques import (
    FACTOR_HUECO,
    MAX_CHARS_ETIQUETA,
    MAX_TOKENS_ETIQUETA_SIN_PUNTUACION,
    agrupar,
    filas_visuales,
)
from legereocr.tipos import Bloque, Campo, Linea

# Penalización de las señales puramente posicionales (sin ``:`` en el mismo
# renglón): valor debajo y rejilla alineada.
SENAL_DEBIL = 0.9
# "Etiqueta: valor" en una sola línea: etiqueta corta sin ``:`` interior,
# dos puntos seguidos de espacio, valor no vacío.
_RE_INLINE = re.compile(
    rf"^(?P<etiqueta>[^:]{{1,{MAX_CHARS_ETIQUETA}}}?):\s+(?P<valor>\S.*)$")
# Tolerancias geométricas (en alturas de la línea de referencia)
_TOLERANCIA_X0 = 1.0           # alineación izquierda del valor debajo
_MAX_LINEAS_PARRAFO_SUELTO = 2
_MIN_FILAS_CUADRICULA = 3
_MIN_COLUMNAS_CUADRICULA = 3
# Una "etiqueta" inline de tantas palabras o más cuyo valor sigue en minúscula y cierra
# como oración es una frase partida por un ':' interior, no un campo («Plazo de ejecución
# del contrato: diez (10) meses» sí lo es: su valor no cierra con punto).
_MIN_PALABRAS_FRASE = 4
_CIERRE_FRASE = (".", "!", "?", "…")


def detectar_campos(elementos: list[Bloque] | list[Linea]) -> list[Campo]:
    """Parejas etiqueta → valor de los bloques (o líneas sueltas) recibidos.

    Acepta los ``Bloque`` de ``relaciones.bloques.agrupar`` o directamente
    ``Linea`` (se agrupan y tipan primero — mismo resultado). Devuelve los
    campos en orden de lectura; no muta nada.
    """
    bloques = _como_bloques(elementos)
    campos: list[Campo] = []
    for bloque in bloques:
        if bloque.tipo in ("lista", "tabla"):
            continue
        if (bloque.tipo == "parrafo"
                and len(bloque.lineas) > _MAX_LINEAS_PARRAFO_SUELTO):
            continue
        solo_dos_puntos = bloque.tipo != "campo_formulario"
        campos.extend(_campos_de_bloque(bloque, solo_dos_puntos))
    return campos


def _como_bloques(elementos: list) -> list[Bloque]:
    if not elementos:
        return []
    if all(isinstance(e, Bloque) for e in elementos):
        return list(elementos)
    if all(isinstance(e, Linea) for e in elementos):
        return agrupar(list(elementos), 0, 0)
    raise TypeError("detectar_campos espera una lista de Bloque o de Linea")


# ------------------------------ por bloque ------------------------------


def _campos_de_bloque(bloque: Bloque, solo_dos_puntos: bool) -> list[Campo]:
    """Recorre las filas visuales del bloque resolviendo las cuatro señales.

    ``solo_dos_puntos``: fuera de los bloques formulario solo valen las
    señales con ``:`` (inline y mismo renglón) — nada de rejilla ni de valor
    debajo, que necesitan el contexto columnar del formulario.
    """
    filas = filas_visuales(bloque.lineas)
    columna = None if solo_dos_puntos else _columna_izquierda(filas)
    en_cuadricula = _filas_de_cuadricula(filas)
    campos: list[Campo] = []
    # etiquetas con ':' sin valor a la derecha, esperando la fila siguiente:
    # [(linea_etiqueta, texto_etiqueta)]
    pendientes: list[tuple[Linea, str]] = []
    for i, fila in enumerate(filas):
        consumidos: set[int] = set()
        if pendientes and not solo_dos_puntos:
            campos.extend(_resolver_debajo(pendientes, fila, consumidos))
        pendientes = []
        segmentos = [seg for seg in fila if id(seg) not in consumidos]
        # las celdas de una cuadrícula no son etiqueta/valor sin ':'
        campos.extend(_campos_de_fila(
            segmentos, None if i in en_cuadricula else columna, pendientes))
    return campos


def _filas_de_cuadricula(filas: list[list[Linea]]) -> set[int]:
    """Índices de las filas que son celdas de una cuadrícula (tabla sin reglas).

    Una cuadrícula son ``_MIN_FILAS_CUADRICULA`` o más filas CONSECUTIVAS con
    ``_MIN_COLUMNAS_CUADRICULA`` o más segmentos cuyos bordes izquierdos
    coinciden columna a columna (tolerancia una altura): el OCR de una tabla
    tras la fusión con el formulario vecino. Se les suman las filas contiguas
    (título, TOTAL) cuyos segmentos caen todos sobre columnas de la
    cuadrícula. Las señales con ``:`` siguen valiendo en esas filas; solo se
    apaga la rejilla sin ``:``, que fabricaba un par por cada fila de celdas.
    """
    n = len(filas)
    cuadricula: set[int] = set()
    i = 0
    while i < n:
        j = i
        while j + 1 < n and _alinea_con(filas[i], filas[j + 1]):
            j += 1
        if (len(filas[i]) >= _MIN_COLUMNAS_CUADRICULA
                and j - i + 1 >= _MIN_FILAS_CUADRICULA):
            cuadricula.update(range(i, j + 1))
            columnas = [seg.caja[0] for fila in filas[i:j + 1] for seg in fila]
            alto = max(seg.caja[3] - seg.caja[1] for fila in filas[i:j + 1] for seg in fila)
            n_cols = max(len(fila) for fila in filas[i:j + 1])
            for vecina in range(i - 1, -1, -1):
                if not _es_vecina(filas[vecina], columnas, alto, n_cols):
                    break
                cuadricula.add(vecina)
            for vecina in range(j + 1, n):
                if not _es_vecina(filas[vecina], columnas, alto, n_cols):
                    break
                cuadricula.add(vecina)
            i = j + 1
        else:
            i += 1
    return cuadricula


def _alinea_con(base: list[Linea], fila: list[Linea]) -> bool:
    """¿Los bordes izquierdos de la fila caen, en orden, sobre columnas de ``base``?

    La fila puede traer menos segmentos que ``base`` (mínimo 2): una celda vacía, o
    leída bajo el umbral y fuera de las confiables, no rompe la cuadrícula — antes
    rompía la racha y cada fila de la tabla salía como par etiqueta/valor.
    """
    if len(base) < _MIN_COLUMNAS_CUADRICULA or not 2 <= len(fila) <= len(base):
        return False
    alto = max(seg.caja[3] - seg.caja[1] for seg in base + fila)
    k = 0
    for seg in fila:
        while k < len(base) and abs(base[k].caja[0] - seg.caja[0]) > _TOLERANCIA_X0 * alto:
            k += 1
        if k == len(base):
            return False
        k += 1
    return True


def _es_vecina(fila: list[Linea], columnas: list[float], alto: float,
               n_cols: int) -> bool:
    """Fila contigua a la cuadrícula: sobre sus columnas o con tantas celdas como
    ella (el encabezado de una columna numérica va alineado a la derecha y su
    borde izquierdo no coincide con el de las cifras)."""
    return _sobre_columnas(fila, columnas, alto) or (
        n_cols >= _MIN_COLUMNAS_CUADRICULA and len(fila) == n_cols)


def _sobre_columnas(fila: list[Linea], columnas: list[float], alto: float) -> bool:
    return len(fila) >= 2 and all(
        any(abs(seg.caja[0] - x) <= _TOLERANCIA_X0 * alto for x in columnas)
        for seg in fila)


def _campos_de_fila(fila: list[Linea],
                    columna: tuple[float, float] | None,
                    pendientes: list[tuple[Linea, str]]) -> list[Campo]:
    campos: list[Campo] = []
    j = 0
    while j < len(fila):
        seg = fila[j]
        inline = _par_inline(seg)
        if inline is not None:
            campos.append(inline)
            j += 1
            continue
        etiqueta = _texto_etiqueta_colon(seg.texto)
        if etiqueta is not None:
            valores, j = _valores_a_la_derecha(fila, j + 1)
            if valores:
                campos.append(_campo(etiqueta, seg, valores, fuerte=True))
            else:
                pendientes.append((seg, etiqueta))
            continue
        if columna is not None and _es_celda_etiqueta(fila, j, columna):
            valores, fin = _valores_a_la_derecha(fila, j + 1, maximo=1)
            if valores:
                campos.append(_campo(seg.texto.strip(), seg, valores,
                                     fuerte=False))
                j = fin
                continue
        j += 1
    return campos


def _valores_a_la_derecha(fila: list[Linea], desde: int,
                          maximo: int | None = None) -> tuple[list[Linea], int]:
    """Segmentos de valor desde ``desde`` hasta el siguiente segmento-etiqueta."""
    valores: list[Linea] = []
    j = desde
    while j < len(fila) and not _arranca_etiqueta(fila[j].texto):
        valores.append(fila[j])
        j += 1
        if maximo is not None and len(valores) >= maximo:
            break
    return valores, j


def _resolver_debajo(pendientes: list[tuple[Linea, str]], fila: list[Linea],
                     consumidos: set[int]) -> list[Campo]:
    """Etiqueta de la fila anterior + primer segmento alineado de esta fila."""
    campos: list[Campo] = []
    for linea_etiqueta, etiqueta in pendientes:
        alto = linea_etiqueta.caja[3] - linea_etiqueta.caja[1]
        if alto <= 0:
            continue
        hueco_max = FACTOR_HUECO * alto
        for seg in fila:
            if id(seg) in consumidos or _arranca_etiqueta(seg.texto):
                continue
            if abs(seg.caja[0] - linea_etiqueta.caja[0]) > _TOLERANCIA_X0 * alto:
                continue
            if seg.caja[1] - linea_etiqueta.caja[3] >= hueco_max:
                continue
            campos.append(_campo(etiqueta, linea_etiqueta, [seg], fuerte=False))
            consumidos.add(id(seg))
            break
    return campos


def _columna_izquierda(filas: list[list[Linea]]) -> tuple[float, float] | None:
    """Rango x0 de la columna IZQUIERDA consistente del bloque, o ``None``.

    La columna de etiquetas es la del borde izquierdo del bloque:
    el rango ``[x_min, x_min + 2 alturas]`` debe recibir el primer segmento
    de AL MENOS 2 filas, una de ellas multi-segmento (sin pares no hay
    rejilla que leer). No se pide mayoría: en formularios reales los valores
    largos envuelven y sus fragmentos de continuación arrancan en la columna
    del VALOR — con una regla de mayoría, los bloques dominados por texto
    envuelto elegían esa columna como "etiquetas" y fabricaban pares desde
    el envoltorio mientras mataban las etiquetas reales (medido en el acta
    real). Una "etiqueta" de primera posición fuera del rango devuelto es un
    fragmento envuelto, no una etiqueta.
    """
    if len(filas) < 2:
        return None
    primeros = [fila[0] for fila in filas]
    alto = max(seg.caja[3] - seg.caja[1] for seg in primeros)
    tolerancia = 2 * _TOLERANCIA_X0 * alto
    x_min = min(seg.caja[0] for seg in primeros)
    limites = (x_min, x_min + tolerancia)
    en_columna = sum(1 for seg in primeros if seg.caja[0] <= limites[1])
    multi_en_columna = any(len(fila) >= 2 and fila[0].caja[0] <= limites[1]
                           for fila in filas)
    if en_columna >= 2 and multi_en_columna:
        return limites
    return None


def _es_celda_etiqueta(fila: list[Linea], j: int,
                       columna: tuple[float, float]) -> bool:
    """Celda-etiqueta sin ``:`` en rejilla: posición par del recorrido (0, 2,
    ...), texto corto (pocos caracteres, pocas palabras y >= 2 alfanuméricos
    — una mota o una 'X' de casilla no es etiqueta) y algo a su derecha. En
    la posición 0 además debe vivir EN la columna izquierda del bloque: un
    primer segmento corrido a la derecha es el envoltorio de un valor largo
    (medido en el acta real: fabricaba pares desde el texto envuelto)."""
    seg = fila[j]
    texto = seg.texto.strip()
    if not (j % 2 == 0 and j + 1 < len(fila)
            and 0 < len(texto) <= MAX_CHARS_ETIQUETA
            and len(texto.split()) <= MAX_TOKENS_ETIQUETA_SIN_PUNTUACION
            and sum(c.isalnum() for c in texto) >= 2):
        return False
    if j == 0:
        alto = seg.caja[3] - seg.caja[1]
        return columna[0] - alto <= seg.caja[0] <= columna[1] + alto
    return True


# ------------------------------ señales léxicas ------------------------------


def _coincide_inline(texto: str) -> re.Match | None:
    """``_RE_INLINE`` sin las frases: muchas palabras + valor en minúscula que cierra con punto."""
    coincide = _RE_INLINE.match(texto.strip())
    if coincide is None:
        return None
    valor = coincide.group("valor")
    if (len(coincide.group("etiqueta").split()) >= _MIN_PALABRAS_FRASE
            and valor[0].islower() and valor.rstrip().endswith(_CIERRE_FRASE)):
        return None
    return coincide


def _par_inline(seg: Linea) -> Campo | None:
    coincide = _coincide_inline(seg.texto)
    if coincide is None:
        return None
    etiqueta = coincide.group("etiqueta").strip()
    valor = coincide.group("valor").strip()
    if not etiqueta or not any(c.isalnum() for c in etiqueta):
        return None
    caja_e, caja_v = _partir_caja(seg, etiqueta)
    return Campo(etiqueta=etiqueta, valor=valor, caja_etiqueta=caja_e,
                 caja_valor=caja_v, confianza=round(float(seg.confianza), 4))


def _texto_etiqueta_colon(texto: str) -> str | None:
    """Texto de etiqueta si la línea entera es "algo corto:"; None si no."""
    limpio = texto.strip()
    if not limpio.endswith(":") or len(limpio) > MAX_CHARS_ETIQUETA + 1:
        return None
    etiqueta = limpio[:-1].strip()
    if not etiqueta or not any(c.isalnum() for c in etiqueta):
        return None
    return etiqueta


def _arranca_etiqueta(texto: str) -> bool:
    return (_texto_etiqueta_colon(texto) is not None
            or _coincide_inline(texto) is not None)


# ------------------------------ construcción ------------------------------


def _campo(etiqueta: str, linea_etiqueta: Linea, valores: list[Linea],
           fuerte: bool) -> Campo:
    confianza = min([linea_etiqueta.confianza] + [v.confianza for v in valores])
    if not fuerte:
        confianza *= SENAL_DEBIL
    return Campo(
        etiqueta=etiqueta,
        valor=" ".join(v.texto.strip() for v in valores),
        caja_etiqueta=linea_etiqueta.caja,
        caja_valor=_envolvente(valores),
        confianza=round(float(confianza), 4))


def _envolvente(lineas: list[Linea]) -> tuple[float, float, float, float]:
    return (min(ln.caja[0] for ln in lineas), min(ln.caja[1] for ln in lineas),
            max(ln.caja[2] for ln in lineas), max(ln.caja[3] for ln in lineas))


def _partir_caja(seg: Linea, etiqueta: str) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Cajas de etiqueta y valor de un par inline.

    Con cajas de palabra REALES y coherentes con el texto (``palabras ==
    texto.split()``, invariante del pipeline) se parte por palabras: la
    etiqueta son las primeras ``n`` (las de "Etiqueta:"). Si no, proporcional
    a los caracteres sobre la caja de la línea.
    """
    texto = seg.texto.strip()
    tokens = texto.split()
    n = len(f"{etiqueta}:".split())
    palabras = [p for p in seg.palabras if p.texto]
    if (len(palabras) == len(tokens) and 0 < n < len(palabras)
            and all(p.caja[2] > p.caja[0] for p in palabras)
            and [p.texto for p in palabras] == tokens):
        caja_e = _envolvente_palabras(palabras[:n])
        caja_v = _envolvente_palabras(palabras[n:])
        return caja_e, caja_v
    x0, y0, x1, y1 = seg.caja
    fraccion = min(max((len(etiqueta) + 1) / max(len(texto), 1), 0.05), 0.95)
    corte = x0 + (x1 - x0) * fraccion
    return (x0, y0, corte, y1), (corte, y0, x1, y1)


def _envolvente_palabras(palabras) -> tuple[float, float, float, float]:
    return (min(p.caja[0] for p in palabras), min(p.caja[1] for p in palabras),
            max(p.caja[2] for p in palabras), max(p.caja[3] for p in palabras))
