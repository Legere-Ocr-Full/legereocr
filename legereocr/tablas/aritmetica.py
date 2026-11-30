"""Verificación ARITMÉTICA de tablas: qué celda es un total, probado con números.

El problema medido (licitaciones multi-lote): un extractor toma el valor de UN grupo
en vez del total del documento (= suma de los grupos). La defensa no es leer
la palabra "TOTAL" (dominio) sino la aritmética pura: una celda ES un total si
su valor coincide con la suma de ≥2 celdas numéricas de su misma columna (o de
una columna de otra tabla del documento). Las relaciones verificadas se anotan
en ``Tabla.verificacion["aritmetica"]`` — el consumidor (LLM, juez, validador)
recibe la respuesta ya probada, no una opinión.

Formatos numéricos: convención es-CO (``$600.901.200``, ``200.300.400,00``)
y anglosajona (``1,234,567.89``). Regla del separador: con AMBOS símbolos, el
ÚLTIMO es el decimal; con uno solo repetido, son miles; con uno solo y
exactamente 3 dígitos detrás, se lee como miles (sesgo es-CO documentado —
un falso "miles" solo puede PERDER una verificación, jamás inventarla, porque
toda relación exige que la suma CUADRE). ``%`` marca porcentaje y queda fuera
de las sumas (otra unidad). Núcleo agnóstico: cero palabras de dominio.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right, insort
from decimal import Decimal, InvalidOperation

# Un número "de tabla": dígitos con separadores de miles/decimal opcionales.
_RE_NUMERO = re.compile(
    r"^[+-]?(?:\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,]\d+)?$")
# Basura tolerada alrededor del número (moneda, espacios, paréntesis contables).
_RE_LIMPIEZA = re.compile(r"[$\s  ]|COP(?![^\W\d_])", re.IGNORECASE)
# Tolerancia: los montos documentales cuadran exacto; se admite el redondeo de
# centavos y el ruido de representación. Sin parte relativa: con 1e-6 un total de
# 8.5e9 «cuadraba» con 503 de diferencia y los números pegados por el OCR (16 a 48
# dígitos) con cualquier cola (corpus real, oct-2026: 29 verificados así, todos falsos).
_TOL_ABS = Decimal("0.01")
# Mínimo de sumandos para declarar una relación (dos celdas que casualmente
# suman una tercera es plausible; se exige >= 2 y la coincidencia exacta).
_MIN_SUMANDOS = 2
# Por encima de esta magnitud el contexto Decimal (28 dígitos) redondea las restas: sin índice, a fuerza bruta.
_TOPE_INDICE = Decimal(10) ** 18
# Guarda de SIGNIFICANCIA: con enteros chicos la coincidencia es trivial
# (medido en tablas reales: una tabla de puntajes con rangos 0/3/6/10 producía
# "6 = 2 + 4" contra otra tabla, y una tabla de menús/gramajes explotaba en 66
# relaciones intra-columna). Toda relación exige un valor con magnitud
# (>= _VALOR_MIN) o >= 3 sumandos — un total real de dinero pasa siempre; el
# azar de enteros de un dígito muere.
_VALOR_MIN = Decimal("1000")
_MIN_SUMANDOS_CHICO = 3


def _significativa(valor: Decimal, n_sumandos: int,
                   con_decimales: bool = False) -> bool:
    """Magnitud >= ``_VALOR_MIN``; o 3+ sumandos CON decimales (el azar de
    enteros chicos, p. ej. 1+2+3=6, nunca basta: índices, puntajes, menús)."""
    if abs(valor) >= _VALOR_MIN:
        return True
    return n_sumandos >= _MIN_SUMANDOS_CHICO and con_decimales


def _con_decimales(valores) -> bool:
    return any(v != v.to_integral_value() for v in valores)


def _es_columna_indice(valores: list[tuple[int, Decimal]]) -> bool:
    """Columna de índices/numeración: enteros que avanzan de 1 en 1 (en el orden
    de las filas), p. ej. 1,2,3,4. Su suma no significa nada."""
    nums = [v for _, v in valores]
    if len(nums) < 2 or _con_decimales(nums):
        return False
    return all(b - a == 1 for a, b in zip(nums, nums[1:]))


def numero_de(texto: str) -> tuple[Decimal, bool] | None:
    """``(valor, es_porcentaje)`` de una celda, o ``None`` si no es numérica.

    Acepta moneda/espacios alrededor; el texto restante debe ser SOLO el
    número (una celda con palabras no es numérica — ``"CUATRO (04) MESES"``
    no parsea). El signo de paréntesis contable ``(123)`` vale como negativo.
    """
    if not texto:
        return None
    crudo = texto.strip().replace("−", "-")   # menos tipográfico (U+2212) como el ASCII
    porcentaje = crudo.endswith("%")
    if porcentaje:
        crudo = crudo[:-1]
    negativo_contable = crudo.startswith("(") and crudo.endswith(")")
    if negativo_contable:
        crudo = crudo[1:-1]
    limpio = _RE_LIMPIEZA.sub("", crudo.replace("−", "-"))
    if not limpio or not _RE_NUMERO.match(limpio):
        return None
    signo = ""
    if limpio[0] in "+-":
        if negativo_contable:
            return None              # «(-5)»: dos formas de negativo a la vez no son un número (antes salía +5)
        signo, limpio = limpio[0], limpio[1:]
    tiene_punto = "." in limpio
    tiene_coma = "," in limpio
    if tiene_punto and tiene_coma:
        # el ÚLTIMO separador es el decimal; el otro, miles
        if limpio.rfind(".") > limpio.rfind(","):
            limpio = limpio.replace(",", "")
        else:
            limpio = limpio.replace(".", "").replace(",", ".")
    elif tiene_coma:
        limpio = _resolver_separador_unico(limpio, ",")
    elif tiene_punto:
        limpio = _resolver_separador_unico(limpio, ".")
    try:
        valor = Decimal(signo + limpio)
    except InvalidOperation:
        return None
    if negativo_contable:
        valor = -valor
    return valor, porcentaje


def _resolver_separador_unico(texto: str, sep: str) -> str:
    """Texto con UN solo tipo de separador → forma canónica con ``.`` decimal.

    Varias apariciones = miles seguro. Una sola: 3 dígitos detrás se leen como
    miles (es-CO); 1-2 (o >3) dígitos detrás, como decimal.
    """
    partes = texto.split(sep)
    if len(partes) == 2 and partes[0].startswith("0"):
        return texto.replace(sep, ".")     # «0,500» es 0.5: un grupo de miles no empieza en cero
    if len(partes) > 2 or len(partes[-1]) == 3:
        return texto.replace(sep, "")
    return texto.replace(sep, ".")


def _cuadra(a: Decimal, b: Decimal) -> bool:
    """¿``a`` ≈ ``b`` dentro de la tolerancia (redondeo de centavos)?"""
    diff = abs(a - b)
    return diff <= _TOL_ABS


def _columnas_numericas(tabla) -> dict[int, list[tuple[int, Decimal]]]:
    """``{columna: [(fila, valor)]}`` de las celdas de DATOS numéricas (sin %)."""
    columnas: dict[int, list[tuple[int, Decimal]]] = {}
    for celda in tabla.celdas:
        if celda.es_encabezado:
            continue
        parseo = numero_de(celda.texto)
        if parseo is None or parseo[1]:
            continue
        columnas.setdefault(celda.columna, []).append((celda.fila, parseo[0]))
    for valores in columnas.values():
        valores.sort()
    return {c: v for c, v in columnas.items() if not _es_columna_indice(v)}


def relaciones_de_tabla(tabla) -> list[dict]:
    """Relaciones de suma DENTRO de la tabla: celda ≈ suma de las de arriba.

    Para cada columna numérica y cada celda candidata, se busca la ventana MÁS
    LARGA de celdas inmediatamente anteriores cuya suma cuadre (>= 2 sumandos).
    Devuelve una relación por total verificado::

        {"tipo": "total_columna", "columna": <encabezado>, "fila": f,
         "valor": "600901200", "sumandos_filas": [f1, f2, ...]}
    """
    relaciones: list[dict] = []
    encabezados = tabla.encabezados or []
    for col, valores in _columnas_numericas(tabla).items():
        n = len(valores)
        # sumas y conteo de no enteros acumulados: cada ventana cuesta O(1) (antes se re-sumaba y re-recorría
        # por ventana: O(n³) por columna; 800 filas = 29 s)
        acumulado = [Decimal(0)]
        fraccionarios = [0]
        for _, v in valores:
            acumulado.append(acumulado[-1] + v)
            fraccionarios.append(fraccionarios[-1] + (v != v.to_integral_value()))
        # índice ordenado por valor de las sumas previas elegibles: la ventana de total ``T`` solo puede
        # empezar en un ``j`` cuya suma acumulada caiga a ``tolerancia`` de ``acumulado[i] - T``; se
        # buscan esos candidatos por bisección (antes se probaba todo ``j`` de 0 a i: O(n²) por columna,
        # 4000 filas = 3.4 s) y se verifica cada uno con el mismo criterio de siempre
        por_valor: list[tuple[Decimal, int]] = []
        for i in range(_MIN_SUMANDOS, n):
            insort(por_valor, (acumulado[i - _MIN_SUMANDOS], i - _MIN_SUMANDOS))
            fila_total, objetivo = valores[i]
            objetivo_fraccion = objetivo != objetivo.to_integral_value()
            if abs(acumulado[i]) > _TOPE_INDICE or abs(objetivo) > _TOPE_INDICE:
                candidatos = range(0, i - _MIN_SUMANDOS + 1)   # magnitudes que el contexto Decimal redondea
            else:
                margen = _TOL_ABS * 2
                centro = acumulado[i] - objetivo
                desde = bisect_left(por_valor, (centro - margen,))
                hasta = bisect_right(por_valor, (centro + margen, n))
                candidatos = sorted(j for _, j in por_valor[desde:hasta])
            for j in candidatos:                            # ventana más larga primero
                if not _significativa(objetivo, i - j,
                                      objetivo_fraccion or fraccionarios[i] > fraccionarios[j]):
                    continue
                suma = acumulado[i] - acumulado[j]
                if _cuadra(suma, objetivo):
                    relaciones.append({
                        "tipo": "total_columna",
                        "columna": (encabezados[col]
                                    if col < len(encabezados) else f"col_{col + 1}"),
                        "fila": fila_total,
                        "valor": str(objetivo),
                        "sumandos_filas": [f for f, _ in valores[j:i]],
                    })
                    break
    return relaciones


def anotar_tabla(tabla) -> None:
    """Deja las relaciones internas en ``tabla.verificacion["aritmetica"]``.

    Solo escribe la clave si hay relaciones (no ensucia la verificación de una
    tabla sin números). Nunca lanza: la aritmética es una anotación, no un paso
    del pipeline.
    """
    try:
        relaciones = relaciones_de_tabla(tabla)
    except Exception:
        return
    if relaciones:
        tabla.verificacion["aritmetica"] = relaciones


def _total_en_columna(relacion: dict, nombre: str, valores: list[tuple[int, Decimal]]) -> bool:
    """¿El total verificado ``relacion`` es de ESTA columna? Por nombre no basta: dos columnas con el mismo
    encabezado compartirían el total (antes la que no lo tenía quedaba fuera de la verificación entre tablas)."""
    if relacion["columna"] != nombre:
        return False
    por_fila = dict(valores)
    return (relacion["fila"] in por_fila and str(por_fila[relacion["fila"]]) == relacion["valor"]
            and all(f in por_fila for f in relacion["sumandos_filas"]))


def _sumas_de_columnas(tabla) -> list[tuple[str, Decimal, int, bool]]:
    """``(encabezado, suma, n_sumandos, con_decimales)`` por columna numérica SIN total interno.

    Si la columna ya tiene un total verificado dentro, su valor representativo
    es ese total (sumar todo doble-contaría); si no, la suma de sus >= 2 celdas.
    """
    internas = [r for r in tabla.verificacion.get("aritmetica", []) if r["tipo"] == "total_columna"]
    encabezados = tabla.encabezados or []
    salida = []
    for col, valores in _columnas_numericas(tabla).items():
        nombre = encabezados[col] if col < len(encabezados) else f"col_{col + 1}"
        if len(valores) < _MIN_SUMANDOS or any(_total_en_columna(r, nombre, valores) for r in internas):
            continue
        salida.append((nombre, sum(v for _, v in valores), len(valores),
                       _con_decimales(v for _, v in valores)))
    return salida


def relacionar_documento(paginas_tablas: list[tuple[int, list]]) -> list[dict]:
    """Relaciones ENTRE tablas del documento: un valor ≈ la suma de una columna
    de OTRA tabla (presupuesto multi-lote: total general = suma de los grupos).

    ``paginas_tablas``: ``[(indice_pagina, [Tabla, ...]), ...]``. Además de
    devolver la lista, anota cada relación en la ``verificacion`` de la tabla
    que CONTIENE el valor total (clave ``aritmetica_doc``).
    """
    entradas = []          # (pagina, i_tabla, tabla)
    for pagina, tablas in paginas_tablas:
        for i, tabla in enumerate(tablas or []):
            entradas.append((pagina, i, tabla))
    relaciones: list[dict] = []
    # Las sumas de cada tabla se calculan UNA vez y se ordenan por valor: cada celda busca por bisección solo las
    # sumas dentro de su tolerancia (antes se recalculaban las sumas de todas las tablas por cada celda: 25 tablas de
    # 90 celdas = 7.6 s y cuadrático). El orden de salida es el de siempre: tabla de la celda, celda, tabla de la suma.
    sumas = []             # (suma, orden, pagina_o, j, nombre, n, deci)
    for orden_o, (pagina_o, j, otra) in enumerate(entradas):
        for k, (nombre, suma, n, deci) in enumerate(_sumas_de_columnas(otra)):
            sumas.append((suma, (orden_o, k), pagina_o, j, nombre, n, deci))
    sumas.sort(key=lambda t: t[0])
    claves = [t[0] for t in sumas]
    for pagina, i, tabla in entradas:
        for celda in tabla.celdas:
            if celda.es_encabezado:
                continue
            parseo = numero_de(celda.texto)
            if parseo is None or parseo[1] or parseo[0] == 0:
                continue
            valor = parseo[0]
            holgura = _TOL_ABS
            candidatas = sumas[bisect_left(claves, valor - holgura):bisect_right(claves, valor + holgura)]
            for suma, _, pagina_o, j, nombre, n, deci in sorted(candidatas, key=lambda t: t[1]):
                if (pagina_o, j) == (pagina, i):
                    continue
                if not _significativa(valor, n, deci or _con_decimales([valor])):
                    continue                 # entero chico + 2 sumandos = azar
                if _cuadra(suma, valor):
                    relacion = {
                        "tipo": "total_entre_tablas",
                        "pagina": pagina, "tabla": i,
                        "fila": celda.fila, "columna": celda.columna,
                        "valor": str(valor),
                        "suma_de": {"pagina": pagina_o, "tabla": j,
                                    "columna": nombre, "sumandos": n},
                    }
                    relaciones.append(relacion)
                    tabla.verificacion.setdefault(
                        "aritmetica_doc", []).append(relacion)
    return relaciones


def anotar_documento(doc) -> list[dict]:
    """Anota el documento entero (tablas ya adjuntas por ``analizar``); nunca lanza."""
    try:
        paginas_tablas = [(pagina.indice, getattr(pagina, "tablas", None) or [])
                          for pagina in doc.paginas]
        return relacionar_documento(paginas_tablas)
    except Exception:
        return []
