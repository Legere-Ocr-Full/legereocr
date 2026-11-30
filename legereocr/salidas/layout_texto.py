"""Proyección del documento a una cuadrícula de caracteres que preserva el layout espacial.

La salida estrella para LLMs: el texto plano resultante replica con
espacios y saltos de línea la geometría de la página, de modo que columnas,
tablas y sangrías del original vuelven a ser visibles sin coordenadas explícitas.

Reglas de proyección (contrato del plan de implementación):

- Ancho de celda = mediana global de ``ancho_caja / len(texto)`` por línea.
- Alto de fila   = mediana de la altura de línea * 1.15.
- Las filas se forman AGRUPANDO líneas por cercanía de su ``y_centro``: una
  línea se une a la fila en curso si dista de su centro medio a lo sumo
  ``alto_fila / 2`` (validado con actas reales: cuantizar contra una rejilla
  absoluta —``round(y/alto_fila)``— partía parejas etiqueta/valor con centros
  a media línea de distancia y fundía filas visuales distintas que caían al
  mismo múltiplo). La columna inicial es ``round(x0 / ancho_celda)``. Cuando
  la línea tiene palabras con cajas reales, cada palabra se coloca en su
  propia columna (replica el espaciado interno de tablas); si no, se coloca
  el texto de la línea entero.
- Colisiones en una fila: el segmento de la derecha se desplaza hasta dejar
  al menos ``SEPARACION_COLISION`` espacios respecto del anterior.
- Cuadrícula limitada a ``MAX_COLUMNAS``: si la página la excede, las columnas
  se comprimen proporcionalmente (se agranda la celda).
- Un hueco vertical entre filas mayor que ``FACTOR_HUECO_VERTICAL`` veces el
  alto de fila emite exactamente UNA línea vacía (colapso a máximo 1); sin
  espacios colgantes ni filas vacías al inicio o al final de la página.

Las páginas con ``origen_texto == "nativo"`` se devuelven tal cual (su texto
ya trae el layout del PDF); las líneas con caja degenerada ``(0,0,0,0)`` en
páginas OCR caen por la fórmula al tope de la página (``y_centro`` 0, columna
0) y, si TODA la página carece de geometría, se degrada a texto plano en
orden de lectura.

Las líneas DUDOSAS (bajo el umbral de confianza, ``post.lineas_confiables``)
NO se proyectan: política única con ``Legere.texto`` — antes esta salida
incrustaba garabatos de margen en medio de párrafos legítimos (validación: 'viewara'
con conf 0.495 dentro de un párrafo de ARL.pdf) mientras ``texto()`` los
mandaba al final; dos historias distintas del mismo ``Documento``. Las dudosas
siguen íntegras en ``Pagina.lineas`` para quien las necesite.
"""

from __future__ import annotations

import math

from statistics import median

from legereocr._bidi import quitar_bidi
from legereocr.post.confianza import lineas_confiables
from legereocr.salidas._comun import renglones_de
from legereocr.tipos import Documento, Linea, Pagina, Palabra

# Tope de la cuadrícula: una página "gigante" se comprime a este ancho.
MAX_COLUMNAS = 400
# El alto de fila es algo mayor que una línea de texto: absorbe el jitter
# vertical de cajas de una misma fila visual sin fundir renglones contiguos.
FACTOR_ALTO_FILA = 1.15
# Espacios mínimos entre dos LÍNEAS distintas que chocan en la misma fila
# (dentro de una línea, entre palabras, el mínimo es 1 espacio).
SEPARACION_COLISION = 2
# Hueco vertical (en altos de fila) entre filas consecutivas a partir del cual
# se emite una línea vacía: 1.5 = al menos media fila de aire real entre ellas.
FACTOR_HUECO_VERTICAL = 1.5


def layout_texto(doc: Documento) -> str:
    """Texto con layout de todo el documento, una cabecera ``=== Página N ===`` por página.

    ``N`` es 1-based (``pagina.indice + 1``). Las páginas vacías conservan su
    cabecera (deja constancia de que la página existe y no produjo texto).
    """
    bloques = []
    for pagina in doc.paginas:
        cuerpo = layout_texto_pagina(pagina)
        cabecera = f"=== Página {pagina.indice + 1} ==="
        bloques.append(f"{cabecera}\n{cuerpo}" if cuerpo else cabecera)
    return "\n\n".join(bloques)


def layout_texto_pagina(pagina: Pagina) -> str:
    """Proyecta UNA página a la cuadrícula de caracteres y la devuelve como texto plano.

    La salida no lleva controles bidi de incrustación, anulación ni aislamiento
    (``legereocr._bidi``): se quitan del texto ya proyectado.
    """
    return quitar_bidi(_layout_texto_pagina(pagina))


def _layout_texto_pagina(pagina: Pagina) -> str:
    """Cuerpo de ``layout_texto_pagina``.

    Casos especiales: página nativa SIN geometría (capa de texto sin cajas) →
    texto tal cual; página sin líneas → ``""``; página sin ninguna caja real →
    texto plano en orden de lista. Una nativa CON geometría medida (cajas de
    pdfium) se proyecta igual que una página OCR: el mapa espacial también
    existe para PDFs nativos. Las líneas dudosas no se proyectan (ver
    docstring del módulo).
    """
    if pagina.origen_texto == "nativo" and not any(
            _caja_real(linea.caja) for linea in pagina.lineas):
        return "\n".join(linea.texto for linea in pagina.lineas)

    lineas = [linea for linea in renglones_de(lineas_confiables(pagina)) if linea.texto]
    if not lineas:
        return ""

    metricas = _metricas_de_pagina(lineas)
    if metricas is None:
        # Sin geometría utilizable (p. ej. todas las cajas (0,0,0,0)): el orden
        # de la lista ya es orden de lectura — texto plano sin proyección.
        return "\n".join(linea.texto for linea in lineas)
    ancho_celda, alto_fila = metricas
    ancho_celda = _celda_comprimida(lineas, ancho_celda)

    proyecciones = [_proyectar_linea(linea, ancho_celda) for linea in lineas]
    return _renderizar_filas(_agrupar_filas(proyecciones, alto_fila), alto_fila)


def filas_compactas(pagina: Pagina) -> list[str] | None:
    """Una cadena por FILA VISUAL de la página (segmentos de izquierda a derecha, separados por dos espacios).

    Es el mismo agrupado en filas del layout-texto sin la cuadrícula de columnas: lo usa el Markdown de un ticket, donde
    nombre, cantidad e importe son piezas sueltas de una misma fila y deben salir juntas. ``None`` si no hay cajas
    reales (el llamador cae a su camino normal).
    """
    lineas = [linea for linea in renglones_de(lineas_confiables(pagina)) if linea.texto]
    metricas = _metricas_de_pagina(lineas) if lineas else None
    if metricas is None:
        return None
    ancho_celda, alto_fila = metricas
    ancho_celda = _celda_comprimida(lineas, ancho_celda)
    proyecciones = [_proyectar_linea(linea, ancho_celda) for linea in lineas]
    filas = []
    for _centro, segmentos in _agrupar_filas(proyecciones, alto_fila):
        filas.append("  ".join(texto for _, texto in sorted(segmentos, key=lambda seg: seg[0])))
    return filas


# ------------------------------- internos -------------------------------


def _caja_real(caja: tuple[float, float, float, float]) -> bool:
    """Una caja sirve para proyectar si tiene área positiva (descarta (0,0,0,0))."""
    return caja[2] > caja[0] and caja[3] > caja[1]


def _metricas_de_pagina(lineas: list[Linea]) -> tuple[float, float] | None:
    """``(ancho_celda, alto_fila)`` de la página, o ``None`` si no hay cajas reales.

    Ancho de celda: mediana de ``(x1 - x0) / len(texto)`` por línea (el texto de
    línea incluye sus espacios — buena aproximación del ancho medio de carácter).
    Alto de fila: mediana de alturas * ``FACTOR_ALTO_FILA``.
    """
    con_caja = [linea for linea in lineas if _caja_real(linea.caja)]
    if not con_caja:
        return None
    anchos = [(linea.caja[2] - linea.caja[0]) / len(linea.texto) for linea in con_caja]
    altos = [linea.caja[3] - linea.caja[1] for linea in con_caja]
    return median(anchos), median(altos) * FACTOR_ALTO_FILA


def _palabras_utiles(linea: Linea) -> list[Palabra] | None:
    """Palabras proyectables de la línea, ordenadas por ``x0``, o ``None``.

    Solo se proyecta por palabra cuando TODAS las palabras con texto traen una
    caja real en X (una sola degenerada delata posiciones inventadas: se cae a
    la línea entera, que es lo seguro).
    """
    palabras = [p for p in linea.palabras if p.texto]
    if not palabras or not all(p.caja[2] > p.caja[0] for p in palabras):
        return None
    return sorted(palabras, key=lambda p: p.caja[0])


def _celda_comprimida(lineas: list[Linea], ancho_celda: float) -> float:
    """Agranda la celda si el contenido excede ``MAX_COLUMNAS`` (compresión proporcional).

    La extensión se mide sobre lo que de verdad se va a renderizar (máxima
    ``x1`` de las cajas de línea reales y de las palabras proyectables), no
    sobre el ancho declarado de la página: una página ancha con texto angosto
    no necesita comprimirse.
    """
    extension = 0.0
    for linea in lineas:
        if _caja_real(linea.caja):
            extension = max(extension, linea.caja[2])
        palabras = _palabras_utiles(linea)
        if palabras:
            extension = max(extension, *(p.caja[2] for p in palabras))
    if extension / ancho_celda > MAX_COLUMNAS:
        return extension / MAX_COLUMNAS
    return ancho_celda


def _columna(x0: float, ancho_celda: float) -> int:
    if not math.isfinite(x0):          # NaN/inf de una caja corrupta: columna 0 en vez de abortar la página
        return 0
    return min(max(round(x0 / ancho_celda), 0), MAX_COLUMNAS)


def _proyectar_linea(linea: Linea, ancho_celda: float) -> tuple[float, int, str]:
    """``(y_centro, columna_inicial, texto_renderizado)`` de una línea.

    Si la línea trae palabras con texto y TODAS tienen caja real en X, el texto
    se construye palabra a palabra (cada una en su columna, mínimo 1 espacio
    entre consecutivas); si no, se usa ``linea.texto`` entero. Una caja de
    línea degenerada cae por la propia fórmula en ``y_centro`` 0 / columna 0.
    """
    y_centro = (linea.caja[1] + linea.caja[3]) / 2

    palabras = _palabras_utiles(linea)
    if palabras is None:
        return y_centro, _columna(linea.caja[0], ancho_celda), linea.texto

    columna_inicial = _columna(palabras[0].caja[0], ancho_celda)
    partes = [palabras[0].texto]
    cursor = len(palabras[0].texto)            # fin actual, relativo a columna_inicial
    for palabra in palabras[1:]:
        relativa = max(_columna(palabra.caja[0], ancho_celda) - columna_inicial,
                       cursor + 1)
        partes.append(" " * (relativa - cursor) + palabra.texto)
        cursor = relativa + len(palabra.texto)
    return y_centro, columna_inicial, "".join(partes)


def _agrupar_filas(proyecciones: list[tuple[float, int, str]],
                   alto_fila: float) -> list[tuple[float, list[tuple[int, str]]]]:
    """Agrupa las líneas en filas visuales por cercanía de su ``y_centro``.

    Recorrido en orden vertical: una línea se une a la fila en curso si su
    centro dista del centro MEDIO acumulado de la fila a lo sumo
    ``alto_fila / 2`` (la media, y no el último elemento, frena el encadenado
    de uniones en páginas densas). Devuelve ``[(centro_medio, segmentos)]``
    ordenado de arriba abajo.
    """
    umbral = alto_fila / 2.0
    grupos: list[list] = []                    # [centro_medio, suma, n, segmentos]
    for y_centro, columna, texto in sorted(proyecciones, key=lambda p: p[0]):
        if grupos and y_centro - grupos[-1][0] <= umbral:
            grupo = grupos[-1]
            grupo[1] += y_centro
            grupo[2] += 1
            grupo[0] = grupo[1] / grupo[2]
            grupo[3].append((columna, texto))
        else:
            grupos.append([y_centro, y_centro, 1, [(columna, texto)]])
    return [(grupo[0], grupo[3]) for grupo in grupos]


def _renderizar_filas(grupos: list[tuple[float, list[tuple[int, str]]]],
                      alto_fila: float) -> str:
    """Compone las filas visuales (ya ordenadas de arriba abajo) en texto plano.

    Un hueco vertical entre filas consecutivas mayor que
    ``FACTOR_HUECO_VERTICAL * alto_fila`` emite exactamente UNA línea vacía
    (colapso a máximo 1); no se emiten vacías al inicio ni al final. En cada
    fila, los segmentos se colocan de izquierda a derecha; si uno choca con el
    anterior (su columna queda a <= del fin acumulado) se corre hasta dejar
    ``SEPARACION_COLISION`` espacios.
    """
    salida: list[str] = []
    centro_previo: float | None = None
    for centro, segmentos in grupos:
        if (centro_previo is not None
                and centro - centro_previo > FACTOR_HUECO_VERTICAL * alto_fila):
            salida.append("")
        renglon = ""
        for columna, texto in sorted(segmentos, key=lambda seg: seg[0]):
            if renglon and columna <= len(renglon):
                columna = len(renglon) + SEPARACION_COLISION
            renglon += " " * (columna - len(renglon)) + texto
        salida.append(renglon.rstrip())
        centro_previo = centro
    return "\n".join(salida)
