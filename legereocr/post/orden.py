"""Orden de lectura por XY-cut recursivo (asigna ``Linea.orden``).

Algoritmo: se proyectan las cajas sobre un eje y se corta por los valles de la
proyección (huecos sin tinta). Primero bandas horizontales (valles en Y mayores
que 0.6 veces la altura mediana de línea), dentro de cada banda columnas
(valles en X mayores que 1.5 veces esa altura), y recursión banda-columna-banda
hasta que ningún eje admite corte. El bloque final se ordena por (y, x) con
tolerancia de media línea: dos cajas cuyo centro vertical difiere menos de
0.5 veces la altura mediana del bloque se consideran la misma fila y van por x.

Un valle en X solo corta si es CONSISTENTE (fase 0): los formularios
con parejas etiqueta/valor alineadas también dejan un hueco vertical limpio,
pero se LEEN por filas — cortarlos en columnas emitía todas las etiquetas y
después todos los valores (medido con ground truth: la brecha de CER de legere
en páginas limpias era orden de lectura, no reconocimiento). Cada lado del
valle debe parecer una columna de texto corrido — >= 3 filas visuales donde
CADA fila contiene un renglón de >= 3 alturas y la mediana de renglones llega
a >= 5 alturas; el "renglón" de una fila es su run más largo de fragmentos
casi contiguos (huecos < el propio umbral de valle), no una caja del detector:
un renglón partido en fragmentos angostos (escaneo degradado) no deja de ser
columna, pero un bloque de celdas/rótulos con una fila corta sí deja de serlo
— y los dos lados deben convivir en vertical (solape >= 70 % del lado corto).
Excepción asimétrica (revisión): un final de columna (1-2 filas igual de
anchas) contenido en el rango vertical de una columna ALTA (>= 6 filas) del
otro lado también corta — la última página de un artículo a dos columnas
termina así. Excepción de columnas ALTAS (caso D del revisor): dos lados con
MUCHAS filas (>= 6 cada uno) cuya zona compartida atraviesa al menos la mitad
del alto de la PÁGINA también cortan aunque sean angostos — un índice o
directorio real ocupa la página; la pareja etiqueta/valor de un formulario es
LOCAL (medido sobre el corpus GT: de 229 fronteras X rechazadas, ninguna tiene
ambos lados con 6 filas y ninguna zona compartida pasa del 17.5 % del alto).
Las fronteras que no cumplen se fusionan y el grupo cae al orden fila-mayor
(y, x) del bloque final — la convención visual con que se leen formularios y
tablas.

Calles angostas (etapa 2, OmniDocBench): periódicos y revistas dejan calles de
~0.4-1.4 alturas, menos que el valle X. El corte X candidato baja a
``_FACTOR_VALLE_X_ESTRECHO`` y cada frontera con calle angosta (o con
renglones irregulares) solo corta si ambos lados son MUCHAS filas (>= 10),
solapan en vertical, parecen columna de texto corrido (renglón mediano >= 10
alturas y borde izquierdo alineado) y no parecen formulario. Medido: el CER
GT de fase 0 no cambia en ningún documento; el orden de lectura en periódicos
baja de 0.82 a 0.45 (error de secuencia por bloques, proxy local). Con
``post.orden_red`` (PP-DocLayoutV3) baja a 0.14.

Límites conocidos (decididos sobre el corpus GT de fase 0, no resueltos):
un bloque de columnas ANGOSTAS y LOCAL — pocas filas (< 6) o que no llega a
cubrir media página (sumario corto, índice en una banda) — es geométricamente
indistinguible de las parejas etiqueta/valor de un formulario y sale
intercalado fila a fila. Y una columna real con ALGÚN renglón muy corto
(< 3 alturas: cierres de párrafo de una palabra, diálogo) también cae a
fila-mayor: en el corpus las filas cortas delatan bloques de formulario
(medido: relajar ese mínimo partía en columnas cabeceras y formularios
degradados). Distinguir ambos casos exige señales semánticas o de layout que
el XY-cut no tiene (plan B abajo).

Limitación conocida: XY-cut asume layouts "manhattan"
(separables con cortes rectos). Falla con layouts en L y con celdas fusionadas
que abrazan a otra región, porque ningún corte recto las separa. Plan B futuro:
ordenamiento por grafo de vecindad entre cajas, o PP-DocLayoutV3 (layout +
orden de lectura) para el perfil maximo.
"""

import os
from dataclasses import replace
from statistics import median

from legereocr.tipos import Linea

_EJE_Y = 0  # bandas horizontales (proyección sobre Y)
_EJE_X = 1  # columnas (proyección sobre X)

# Factores sobre la altura mediana de línea: el valle entre renglones de un
# mismo párrafo (~0.2-0.5 alturas en imprenta) no debe cortar, el valle entre
# columnas sí debe superar con holgura el espacio entre palabras.
_FACTOR_VALLE_Y = 0.6
_FACTOR_VALLE_X = 1.5
# Valle X ESTRECHO: la mayoría de las revistas y artículos a dos columnas dejan una
# calle de ~0.4-1.4 alturas (periódicos: ~0.4) de línea (menos que _FACTOR_VALLE_X). Se parte con este
# umbral menor, pero cada frontera angosta se somete a un criterio más estricto.
_FACTOR_VALLE_X_ESTRECHO = 0.35
_FACTOR_ANCHO_CALLE = 10.0
_FRACCION_BORDE = 0.5   # 0.7 -> 0.5 (oct-18): la sangría de párrafo deja ~60 % alineado; OmniDocBench 0.370 -> 0.320, GT sin cambio
_MIN_FILAS_CALLE = 10         # filas por lado para cortar columnas irregulares
_FACTOR_TOLERANCIA_FILA = 0.5

# Criterio de valle X consistente (medido sobre el corpus GT de fase 0; los
# cortes dañinos tenían lados de 1-2 filas o fragmentos de 1.7-4.4 alturas de
# ancho mediano; una columna real de texto corrido rara vez baja de 10):
_MIN_FILAS_COLUMNA = 3        # filas visuales por lado del valle
_FACTOR_ANCHO_COLUMNA = 5.0   # mediana de renglones de fila, en alturas de línea
_SOLAPE_MIN_COLUMNAS = 0.7    # solape vertical entre lados / extensión del corto
# El renglón de una fila visual es su run más largo de fragmentos casi
# contiguos: dos fragmentos se unen si el hueco entre ellos no llega al
# umbral de valle X (un hueco capaz de separar columnas no puede vivir
# DENTRO de un renglón). TODAS las filas del lado deben tener renglón de al
# menos _FACTOR_ANCHO_RENGLON alturas: una sola fila corta ('Código:', una
# celda suelta) delata bloque de formulario/cabecera, no columna — medido en
# el corpus GT: sin este mínimo, cabeceras y formularios degradados con
# mediana ancha se partían en columnas (también era el modo de fallo de
# la validación en una fuerte). El precio honesto: una columna real con un cierre de
# párrafo de < 3 alturas cae a fila-mayor (límite documentado arriba).
_FACTOR_ANCHO_RENGLON = 3.0
# Hueco máximo DENTRO de un renglón, en alturas de línea. En texto justificado de
# columnas angostas el detector deja una caja por palabra y los huecos llegan a
# 2-3 alturas (> 1.5 de _FACTOR_VALLE_X): con 1.5 el renglón nunca llegaba a
# ancho de columna y las columnas se intercalaban fila a fila (banco
# benchmark/justificado: CER 0.43-0.67). Los huecos de etiqueta/valor de un
# formulario (>= 5 alturas) siguen sin sumar. Va junto con el partido de cajas en
# huecos (opt-in, LEGERE_PARTIR_HUECOS=1): solo así está medido; sin él rige el valle X.
_FACTOR_HUECO_RENGLON = 3.0


def _factor_hueco_renglon() -> float:
    from legereocr.motores.recorte import partir_huecos_activo

    return _FACTOR_HUECO_RENGLON if partir_huecos_activo() else _FACTOR_VALLE_X


# Frontera asimétrica (final de columna): exige una columna ALTA al otro
# lado — el doble de filas que el mínimo simétrico — porque la evidencia es
# más débil (medido: con 3-4 filas bastaban los bloques de códigos de un
# formulario para disparar el corte); el lado corto (1-2 filas anchas) debe
# vivir CONTENIDO en el rango vertical de esa columna. 0.95 ≈ contención con
# tolerancia al jitter del detector: más laxo y los bloques desfasados en
# diagonal volverían a cortar.
_MIN_FILAS_COLUMNA_CLARA = 2 * _MIN_FILAS_COLUMNA
_SOLAPE_CONTENIDO = 0.95
# Columnas ALTAS aunque angostas (corrección posterior a la revisión, caso D):
# ambos lados con >= _MIN_FILAS_COLUMNA_CLARA filas y zona compartida que
# cubre >= esta fracción del ALTO DE PÁGINA cortan sin exigir renglones
# anchos — el valle de un índice/directorio real atraviesa casi toda la
# página; el de un formulario es local. Margen medido sobre el corpus GT
# (172 páginas, 229 fronteras X rechazadas): ningún lado rechazado convive
# con otro de >= 6 filas, y la zona compartida máxima es 17.5 % del alto
# (2.9x bajo el umbral). Un bloque angosto que no llega a media página
# sigue leyéndose por filas (límite documentado arriba).
_FRACCION_PAGINA_COLUMNAS = 0.5
# Hueco de formulario (auditoría R01): dos lados "anchos" cuyo valle supera esta
# fracción del renglón mediano del lado más angosto no son columnas de texto
# corrido sino etiquetas y valores — un canal entre columnas reales mide ~0.1-0.2
# del ancho de columna, mientras que etiquetas de ~7-10 alturas separadas de sus
# valores por 250 px dejaban >= 0.5 y se leían en columnas (todas las etiquetas
# y luego todos los valores). Segunda señal, textual y sin vocabulario: si la
# mayoría de las filas del lado izquierdo terminan en ':' son rótulos, sea cual
# sea el hueco. La vía de columnas ALTAS solo se somete a la señal de los ':'
# (un índice angosto a página entera tiene canales anchos y sí es columna).
_FRACCION_ROTULOS = 0.5
_FACTOR_HUECO_FORMULARIO = 0.6


# Doble página (revista abierta, libro escaneado a dos páginas): un lomo central sin ninguna línea de texto que lo
# cruce. Cada mitad se lee entera antes de la otra; sin esto el corte en bandas horizontales intercala los
# encabezados y los párrafos de las dos páginas (benchmark/markdown/RESULTADOS-orden-columnas-oct23.md).
VAR_LOMO = "LEGERE_ORDEN_LOMO"
LOMO_POR_DEFECTO = False    # opt-in: ninguna página real de los bancos lo activa; solo hay prueba sintética
_LOMO_ASPECTO_MIN = 1.15        # ancho / alto de la página
_LOMO_ANCHO_TEXTO = 3.0         # alturas: solo cuentan las líneas de texto
_LOMO_RANGO = (0.35, 0.65)      # el lomo está en el tramo central
_LOMO_HUECO_ALTURAS = 2.5
_LOMO_HUECO_PAGINA = 0.015
_LOMO_MIN_LINEAS = 8            # por lado
_LOMO_BANDA_ALTURAS = 4.0       # una banda horizontal vacía de todo el ancho => rejilla de diapositivas, no doble página
_LOMO_ALTO_LADO = 0.45          # extensión vertical mínima de cada lado, fracción del alto de la página


def lomo_activo() -> bool:
    """``LEGERE_ORDEN_LOMO`` (``1``/``0``) manda; si no, ``LOMO_POR_DEFECTO``."""
    crudo = os.environ.get(VAR_LOMO, "").strip().lower()
    if crudo in ("1", "true", "si", "sí", "on"):
        return True
    if crudo in ("0", "false", "no", "off"):
        return False
    return LOMO_POR_DEFECTO


def buscar_lomo(lineas: list[Linea], ancho: float, alto: float) -> float | None:
    """X del lomo de una doble página, o ``None``.

    Página apaisada (``_LOMO_ASPECTO_MIN``), con un hueco vertical en el tramo central que NINGUNA línea de texto cruza,
    de ancho >= max(``_LOMO_HUECO_ALTURAS`` alturas, ``_LOMO_HUECO_PAGINA`` del ancho), y con >= ``_LOMO_MIN_LINEAS``
    líneas de texto a cada lado que ocupan >= ``_LOMO_ALTO_LADO`` del alto. Una diapositiva con título centrado (que
    cruza) o un formulario apaisado de dos columnas cortas no lo cumplen."""
    if not lomo_activo() or alto <= 0 or ancho / alto < _LOMO_ASPECTO_MIN or len(lineas) < 2 * _LOMO_MIN_LINEAS:
        return None
    altura = median(l.caja[3] - l.caja[1] for l in lineas)
    texto = [l.caja for l in lineas if l.caja[2] - l.caja[0] >= _LOMO_ANCHO_TEXTO * altura]
    if len(texto) < 2 * _LOMO_MIN_LINEAS:
        return None
    cursor_y = None
    for c in sorted(texto, key=lambda c: c[1]):   # banda horizontal vacía de lado a lado: filas independientes
        if cursor_y is not None and c[1] - cursor_y >= _LOMO_BANDA_ALTURAS * altura:
            return None
        cursor_y = c[3] if cursor_y is None else max(cursor_y, c[3])
    lo, hi = _LOMO_RANGO[0] * ancho, _LOMO_RANGO[1] * ancho
    # tramos del rango central que ninguna caja de texto cubre
    cubiertos = sorted((max(c[0], lo), min(c[2], hi)) for c in texto if c[2] > lo and c[0] < hi)
    huecos, cursor = [], lo
    for a, b in cubiertos:
        if a > cursor:
            huecos.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < hi:
        huecos.append((cursor, hi))
    minimo = max(_LOMO_HUECO_ALTURAS * altura, _LOMO_HUECO_PAGINA * ancho)
    mejor = None
    for a, b in huecos:
        if b - a < minimo:
            continue
        izq = [c for c in texto if c[2] <= a + 1e-6]
        der = [c for c in texto if c[0] >= b - 1e-6]
        if len(izq) < _LOMO_MIN_LINEAS or len(der) < _LOMO_MIN_LINEAS:
            continue
        if any(max(c[3] for c in lado) - min(c[1] for c in lado) < _LOMO_ALTO_LADO * alto for lado in (izq, der)):
            continue
        centro = (a + b) / 2
        if mejor is None or abs(centro - ancho / 2) < abs(mejor - ancho / 2):
            mejor = centro
    return mejor


def ordenar(lineas: list[Linea], ancho: int, alto: int) -> list[Linea]:
    """Devuelve las líneas en orden de lectura con ``.orden`` asignado 0..n-1.

    No muta la entrada: cada línea de la salida es una copia superficial con
    su ``orden``. ``ancho`` y ``alto`` (px de la página corregida) forman parte
    del contrato; ``alto`` distingue las columnas que atraviesan la página de
    los bloques locales de formulario (``_FRACCION_PAGINA_COLUMNAS``).

    Robustez: listas de 0 o 1 líneas se devuelven tal cual (con orden); las
    cajas degeneradas (ancho o alto <= 0, o coordenadas NaN) no participan del
    corte y van al final conservando su orden relativo de entrada.
    """
    if not lineas:
        return []

    validas: list[Linea] = []
    degeneradas: list[Linea] = []
    for linea in lineas:
        x0, y0, x1, y1 = linea.caja
        # un NaN hace falsa la comparación, así que también cae en degeneradas
        if x1 - x0 > 0 and y1 - y0 > 0:
            validas.append(linea)
        else:
            degeneradas.append(linea)

    lomo = buscar_lomo(validas, ancho, alto) if validas else None
    if lomo is None:
        ordenadas = _xy_cut(validas, alto) if validas else []
    else:
        izq = [l for l in validas if (l.caja[0] + l.caja[2]) / 2 < lomo]
        der = [l for l in validas if (l.caja[0] + l.caja[2]) / 2 >= lomo]
        ordenadas = _xy_cut(izq, alto) + _xy_cut(der, alto)
    return [replace(linea, orden=i) for i, linea in enumerate(ordenadas + degeneradas)]


def _xy_cut(lineas: list[Linea], alto_pagina: float = 0.0) -> list[Linea]:
    """Recorre el árbol de cortes banda-columna-banda y emite en orden de lectura.

    Iterativo con pila explícita (LIFO) para no depender del límite de
    recursión en páginas con cientos de líneas: los subgrupos se apilan en
    orden inverso para procesarlos arriba-abajo / izquierda-derecha.
    """
    if len(lineas) <= 1:
        return list(lineas)

    alto_mediano = median(linea.caja[3] - linea.caja[1] for linea in lineas)
    valle_minimo = {
        _EJE_Y: _FACTOR_VALLE_Y * alto_mediano,
        _EJE_X: _FACTOR_VALLE_X * alto_mediano,
    }

    resultado: list[Linea] = []
    pila: list[tuple[list[Linea], int]] = [(lineas, _EJE_Y)]
    while pila:
        grupo, eje = pila.pop()
        if len(grupo) <= 1:
            resultado.extend(grupo)
            continue

        partes = _partir(grupo, eje, valle_minimo, alto_pagina)
        if len(partes) == 1:
            eje = _perpendicular(eje)
            partes = _partir(grupo, eje, valle_minimo, alto_pagina)
            if len(partes) == 1:
                # ningún eje corta: bloque final
                resultado.extend(_ordenar_bloque(grupo))
                continue

        for parte in reversed(partes):
            pila.append((parte, _perpendicular(eje)))
    return resultado


def _perpendicular(eje: int) -> int:
    return _EJE_X if eje == _EJE_Y else _EJE_Y


def _partir(grupo: list[Linea], eje: int, valle_minimo: dict[int, float],
            alto_pagina: float = 0.0) -> list[list[Linea]]:
    """Partición del grupo sobre ``eje``: bandas en Y, columnas vigiladas en X."""
    if eje == _EJE_X:
        angosto = _FACTOR_VALLE_X_ESTRECHO / _FACTOR_VALLE_X * valle_minimo[eje]
        partes = _partir_por_valles(grupo, eje, min(angosto, valle_minimo[eje]))
        return _fusionar_fronteras_inconsistentes(
            partes, alto_pagina, valle_minimo[eje])
    return _partir_por_valles(grupo, eje, valle_minimo[eje])


def _fusionar_fronteras_inconsistentes(partes: list[list[Linea]],
                                       alto_pagina: float = 0.0,
                                       valle_ancho: float = 0.0) -> list[list[Linea]]:
    """Funde las partes de un corte X cuya frontera no separa columnas reales.

    Cada frontera (valle entre dos partes adyacentes) se evalúa con
    ``_frontera_de_columnas``; las que fallan se fusionan. Evaluar por frontera
    —no todo o nada— conserva el corte entre dos columnas verdaderas aunque un
    fragmento suelto (sello, nota al margen) cuelgue a un costado.
    """
    if len(partes) <= 1:
        return partes
    fusionadas = [list(partes[0])]
    for parte in partes[1:]:
        hueco = (min(linea.caja[0] for linea in parte)
                 - max(linea.caja[2] for linea in fusionadas[-1]))
        if _frontera_de_columnas(fusionadas[-1], parte, alto_pagina,
                                 estrecha=hueco <= valle_ancho):
            fusionadas.append(list(parte))
        else:
            fusionadas[-1].extend(parte)
    return fusionadas


def _frontera_de_columnas(izquierda: list[Linea], derecha: list[Linea],
                          alto_pagina: float = 0.0,
                          estrecha: bool = False) -> bool:
    """¿El valle entre estos dos lados separa columnas de texto de verdad?

    Caso simétrico: ambos lados parecen columnas de texto corrido (>=
    ``_MIN_FILAS_COLUMNA`` filas visuales ANCHAS) y solapan en vertical al
    menos ``_SOLAPE_MIN_COLUMNAS`` de la extensión del lado corto. Caso
    asimétrico (final de columna, revisión): un lado es columna clara y
    el otro tiene MENOS de ``_MIN_FILAS_COLUMNA`` filas pero igual de anchas
    y contenidas en su rango vertical (solape >= ``_SOLAPE_CONTENIDO`` de la
    extensión del corto) — la 2.ª columna de un artículo que termina en 1-2
    renglones. Caso de columnas ALTAS (corrección posterior a la revisión,
    caso D): ambos lados con >= ``_MIN_FILAS_COLUMNA_CLARA`` filas, solape
    consistente Y zona compartida que cubre >=
    ``_FRACCION_PAGINA_COLUMNAS`` del alto de página cortan aunque los
    renglones sean angostos — el índice/directorio real atraviesa la página;
    el bloque etiqueta/valor de un formulario es local. Todo lo demás se
    fusiona: con solape bajo (bloques en diagonal) el orden fila-mayor emite
    casi lo mismo que el corte, así que rechazar es seguro; con lados que no
    parecen columnas (parejas etiqueta/valor de formulario, celdas cortas de
    tabla) rechazar ES el arreglo medido en fase 0.
    """
    filas_izq, ancha_izq = _filas_y_ancho(izquierda)
    filas_der, ancha_der = _filas_y_ancho(derecha)
    altas_irregulares = _columnas_altas_irregulares(izquierda, derecha,
                                                    filas_izq, filas_der)
    if estrecha or altas_irregulares:
        # una calle angosta solo la corta el criterio de columnas altas
        return altas_irregulares
    col_izq = ancha_izq and len(filas_izq) >= _MIN_FILAS_COLUMNA
    col_der = ancha_der and len(filas_der) >= _MIN_FILAS_COLUMNA
    altas = (len(filas_izq) >= _MIN_FILAS_COLUMNA_CLARA
             and len(filas_der) >= _MIN_FILAS_COLUMNA_CLARA)
    if not (col_izq or col_der or altas):
        return False
    iy0 = min(linea.caja[1] for linea in izquierda)
    iy1 = max(linea.caja[3] for linea in izquierda)
    dy0 = min(linea.caja[1] for linea in derecha)
    dy1 = max(linea.caja[3] for linea in derecha)
    solape = min(iy1, dy1) - max(iy0, dy0)
    if (col_izq and col_der) or altas:
        extension_corta = min(iy1 - iy0, dy1 - dy0)
        if extension_corta <= 0:
            return False
        if col_izq and col_der:
            if solape < _SOLAPE_MIN_COLUMNAS * extension_corta:
                return False
            return not _es_formulario(izquierda, derecha)
        # columnas altas y angostas: además de la consistencia simétrica, la
        # zona compartida debe atravesar la página (sin alto conocido no hay
        # señal de globalidad y se rechaza: conservador)
        return (solape >= _SOLAPE_MIN_COLUMNAS * extension_corta
                and not _lado_de_rotulos(izquierda)
                and alto_pagina > 0
                and solape >= _FRACCION_PAGINA_COLUMNAS * alto_pagina)
    # Asimétrico: exige columna ALTA (>= _MIN_FILAS_COLUMNA_CLARA filas) en
    # un lado, y en el otro un FINAL de columna — pocas filas
    # (< _MIN_FILAS_COLUMNA) pero igual de anchas. Con 3+ filas que no
    # parecen columna (etiquetas/celdas), filas angostas (sellos, rótulos) o
    # una columna de pocas filas (bloque de códigos de formulario) se
    # fusiona: es la frontera de formulario medida en fase 0.
    filas_col = filas_izq if col_izq else filas_der
    if len(filas_col) < _MIN_FILAS_COLUMNA_CLARA:
        return False
    filas_resto, ancha_resto, extension_resto = (
        (filas_der, ancha_der, dy1 - dy0) if col_izq
        else (filas_izq, ancha_izq, iy1 - iy0))
    if len(filas_resto) >= _MIN_FILAS_COLUMNA or not ancha_resto:
        return False
    if extension_resto <= 0:
        return False
    return solape >= _SOLAPE_CONTENIDO * extension_resto


def _columnas_altas_irregulares(izquierda: list[Linea], derecha: list[Linea],
                                filas_izq: list, filas_der: list) -> bool:
    """¿Dos lados muy altos separados por una calle limpia son columnas aunque sus renglones sean irregulares?

    Cubre lo que el criterio de renglones anchos rechaza: columnas con
    ecuaciones, listas o renglones cortos (exámenes, revistas) y calles más
    angostas que ``_FACTOR_VALLE_X`` alturas. Exige MUCHAS filas visuales por
    lado (``_MIN_FILAS_CALLE``: los bloques etiqueta/valor de un formulario
    tienen pocas, ver R01), solape vertical consistente y que no parezca
    formulario (rótulos con ':' o hueco grande frente al renglón).
    """
    if min(len(filas_izq), len(filas_der)) < _MIN_FILAS_CALLE:
        return False
    iy0 = min(l.caja[1] for l in izquierda)
    iy1 = max(l.caja[3] for l in izquierda)
    dy0 = min(l.caja[1] for l in derecha)
    dy1 = max(l.caja[3] for l in derecha)
    corta = min(iy1 - iy0, dy1 - dy0)
    if corta <= 0 or min(iy1, dy1) - max(iy0, dy0) < _SOLAPE_MIN_COLUMNAS * corta:
        return False
    if not (_mediana_ancha(izquierda) and _mediana_ancha(derecha)):
        return False
    return not _es_formulario(izquierda, derecha)


def _mediana_ancha(lado: list[Linea]) -> bool:
    """¿El lado se ve como columna de texto corrido, de borde izquierdo alineado?

    Mediana de renglones >= ``_FACTOR_ANCHO_CALLE`` alturas (periódicos y
    revistas miden 11-16; las columnas de celdas de una tabla con texto, 7-9) y
    al menos ``_FRACCION_BORDE`` de las filas con su borde izquierdo dentro de
    media altura de la mediana. A diferencia de ``_filas_y_ancho`` tolera filas
    cortas sueltas (ecuaciones, finales de párrafo).
    """
    alto = median(linea.caja[3] - linea.caja[1] for linea in lado)
    if alto <= 0:
        return False
    filas = _filas_por_centro(lado, _FACTOR_TOLERANCIA_FILA * alto)
    if median(_renglon_de_fila(f, _factor_hueco_renglon() * alto) for f in filas) < _FACTOR_ANCHO_CALLE * alto:
        return False
    bordes = [min(linea.caja[0] for linea in f) for f in filas]
    mediana = median(bordes)
    alineadas = sum(1 for x in bordes if abs(x - mediana) <= 0.5 * alto)
    return alineadas >= _FRACCION_BORDE * len(filas)


def _es_formulario(izquierda: list[Linea], derecha: list[Linea],
                   geometrico: bool = True) -> bool:
    """¿Los lados son rótulos y valores y no dos columnas de texto corrido?

    Señal textual: el lado izquierdo son rótulos (``_lado_de_rotulos``). Señal
    geométrica (si ``geometrico``): el hueco real (extremo derecho de la
    izquierda a extremo izquierdo de la derecha) supera
    ``_FACTOR_HUECO_FORMULARIO`` veces el renglón mediano del lado más angosto.
    """
    if _lado_de_rotulos(izquierda):
        return True
    if not geometrico:
        return False
    hueco = (min(linea.caja[0] for linea in derecha)
             - max(linea.caja[2] for linea in izquierda))
    renglon = min(_renglon_mediano(izquierda), _renglon_mediano(derecha))
    return hueco > _FACTOR_HUECO_FORMULARIO * renglon


def _lado_de_rotulos(lado: list[Linea]) -> bool:
    """¿La mayoría de las filas del lado terminan en ':' (rótulos de formulario)?"""
    alto = median(linea.caja[3] - linea.caja[1] for linea in lado)
    filas = _filas_por_centro(lado, _FACTOR_TOLERANCIA_FILA * alto)
    con_dos_puntos = sum(
        1 for fila in filas
        if max(fila, key=lambda linea: linea.caja[2]).texto.rstrip().endswith(":"))
    return con_dos_puntos >= _FRACCION_ROTULOS * len(filas)


def _renglon_mediano(lado: list[Linea]) -> float:
    alto = median(linea.caja[3] - linea.caja[1] for linea in lado)
    filas = _filas_por_centro(lado, _FACTOR_TOLERANCIA_FILA * alto)
    return median(_renglon_de_fila(fila, _FACTOR_VALLE_X * alto) for fila in filas)


def _filas_y_ancho(lado: list[Linea]) -> tuple[list[list[Linea]], bool]:
    """Filas visuales de un lado y si sus renglones tienen ancho de columna.

    Dos señales sobre la escala LOCAL del lado (su altura mediana de línea):
    las filas visuales (``_filas_por_centro``: fragmentos de la misma fila
    cuentan UNA vez) y el RENGLÓN de cada fila — su run más largo de
    fragmentos casi contiguos (``_renglon_de_fila``). El lado es "ancho" si
    la mediana de renglones llega a ``_FACTOR_ANCHO_COLUMNA`` alturas y
    NINGUNA fila baja de ``_FACTOR_ANCHO_RENGLON``. Medir el renglón y no la
    caja del detector recupera las columnas degradadas (renglones de ~10
    alturas partidos en fragmentos de ~4.7 caían a fila-mayor e intercalaban
    las columnas — revisión); exigir TODAS las filas evita lo
    contrario, que un bloque de formulario/cabecera con mediana ancha pero
    una celda corta se parta como columnas (medido en el corpus GT). Las
    etiquetas/valores cortos de un formulario siguen sin llegar: fusionar
    fragmentos de una etiqueta no la vuelve renglón de columna.
    """
    alto = median(linea.caja[3] - linea.caja[1] for linea in lado)
    if alto <= 0:
        return [], False
    filas = _filas_por_centro(lado, _FACTOR_TOLERANCIA_FILA * alto)
    renglones = [_renglon_de_fila(fila, _factor_hueco_renglon() * alto) for fila in filas]
    ancha = (median(renglones) >= _FACTOR_ANCHO_COLUMNA * alto
             and min(renglones) >= _FACTOR_ANCHO_RENGLON * alto)
    return filas, ancha


def _renglon_de_fila(fila: list[Linea], hueco_maximo: float) -> float:
    """Extensión X del run más largo de fragmentos casi contiguos de la fila.

    Dos fragmentos pertenecen al mismo renglón si el hueco entre ellos no
    llega a ``hueco_maximo`` (el umbral de valle X: un hueco capaz de separar
    columnas no puede vivir dentro de un renglón). Así un renglón fragmentado
    por el detector mide su largo real, pero dos celdas de una cabecera
    separadas por un hueco de columna no se suman como si fueran un renglón.
    """
    cajas = sorted((linea.caja[0], linea.caja[2]) for linea in fila)
    x_ini, x_fin = cajas[0]
    mejor = x_fin - x_ini
    for x0, x1 in cajas[1:]:
        if x0 - x_fin > hueco_maximo:
            x_ini = x0
        x_fin = max(x_fin, x1)
        mejor = max(mejor, x_fin - x_ini)
    return mejor


def _partir_por_valles(grupo: list[Linea], eje: int, valle_minimo: float) -> list[list[Linea]]:
    """Agrupa las líneas por sus intervalos proyectados sobre ``eje``.

    Equivale a buscar valles en el perfil de proyección: se abre grupo nuevo
    cuando el hueco entre el fin acumulado y el siguiente inicio supera
    ``valle_minimo``. Devuelve los grupos en orden ascendente del eje.
    """
    inicio, fin = (1, 3) if eje == _EJE_Y else (0, 2)
    por_inicio = sorted(grupo, key=lambda linea: linea.caja[inicio])

    grupos = [[por_inicio[0]]]
    fin_acumulado = por_inicio[0].caja[fin]
    for linea in por_inicio[1:]:
        if linea.caja[inicio] - fin_acumulado > valle_minimo:
            grupos.append([linea])
        else:
            grupos[-1].append(linea)
        fin_acumulado = max(fin_acumulado, linea.caja[fin])
    return grupos


def _filas_por_centro(grupo: list[Linea], tolerancia: float) -> list[list[Linea]]:
    """Agrupa las líneas en filas visuales por centro vertical, de arriba abajo.

    Una línea entra a la fila abierta si su centro no se aleja de la media
    móvil de la fila más de ``tolerancia`` (robusta a jitter del detector).
    """
    por_centro = sorted(grupo, key=_centro_y)
    filas: list[list[Linea]] = [[por_centro[0]]]
    suma_centros = _centro_y(por_centro[0])
    for linea in por_centro[1:]:
        centro = _centro_y(linea)
        if centro - suma_centros / len(filas[-1]) <= tolerancia:
            filas[-1].append(linea)
            suma_centros += centro
        else:
            filas.append([linea])
            suma_centros = centro
    return filas


def _ordenar_bloque(grupo: list[Linea]) -> list[Linea]:
    """Ordena un bloque final por (y, x) con tolerancia de media línea.

    Agrupa en filas por centro vertical usando la altura mediana del propio
    bloque —no la global— para que bloques de cuerpo distinto (notas al pie)
    usen su propia escala. Dentro de cada fila se ordena por x0.
    """
    if len(grupo) <= 1:
        return list(grupo)

    tolerancia = _FACTOR_TOLERANCIA_FILA * median(
        linea.caja[3] - linea.caja[1] for linea in grupo
    )
    resultado: list[Linea] = []
    for fila in _filas_por_centro(grupo, tolerancia):
        resultado.extend(sorted(fila, key=lambda linea: linea.caja[0]))
    return resultado


def _centro_y(linea: Linea) -> float:
    return (linea.caja[1] + linea.caja[3]) / 2
