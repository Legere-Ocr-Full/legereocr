"""Des-guionado de fin de renglón y normalización de espacios (fusión conservadora)."""

from dataclasses import replace

from legereocr.tipos import Linea

# guion ASCII, guion Unicode y guion blando; via chr() porque U+00AD es
# invisible en un editor
_GUIONES = ("-", chr(0x2010), chr(0x00AD))
_SOLAPE_X_MINIMO = 0.30
# hueco vertical máximo entre cajas, en alturas de la caja más alta del par
_FACTOR_HUECO_VERTICAL = 1.5


def fusionar(lineas: list[Linea]) -> list[Linea]:
    """Une líneas partidas por guion de fin de renglón y normaliza espacios.

    Una línea que termina en guion se une (sin el guion y sin espacio) con la
    siguiente en orden de lectura solo si TODAS estas condiciones se cumplen
    —criterio conservador: ante la duda, no fusionar—:

    - el guion remata una palabra (el carácter anterior es letra), lo que
      descarta rangos tipo "2023-" o guiones sueltos;
    - la siguiente línea empieza en letra minúscula (tras mayúscula no se une:
      puede ser nombre compuesto o ítem nuevo);
    - las cajas se solapan en X más del 30% del ancho menor (misma columna);
    - la segunda está debajo de la primera y el hueco vertical no supera
      1.5 veces la altura mayor del par (renglón contiguo, no otro bloque).

    La línea fusionada toma caja = unión, confianza = mínima, palabras
    concatenadas tal cual (el guion sigue en la última palabra de la primera
    mitad: las cajas de palabra no se reescriben) y el ``orden`` de la primera;
    el ``orden`` de la absorbida desaparece (queda hueco, no se renumera, para
    no romper la correspondencia con líneas filtradas aparte por confianza).

    Además colapsa rachas de espacios en blanco dentro de ``.texto`` a un solo
    espacio (y recorta los bordes). No muta la entrada: las líneas alteradas
    son objetos nuevos.
    """
    if not lineas:
        return []

    # "siguiente en orden": si todas traen .orden asignado se respeta ese
    # orden; si no, el orden de la lista recibida
    if all(linea.orden >= 0 for linea in lineas):
        pendientes = sorted(lineas, key=lambda linea: linea.orden)
    else:
        pendientes = list(lineas)

    fusionadas: list[Linea] = []
    i = 0
    while i < len(pendientes):
        actual = pendientes[i]
        i += 1
        # encadenado: la fusión puede volver a terminar en guion
        while i < len(pendientes) and _se_pueden_unir(actual, pendientes[i]):
            actual = _unir(actual, pendientes[i])
            i += 1
        fusionadas.append(actual)

    resultado: list[Linea] = []
    for linea in fusionadas:
        texto = " ".join(linea.texto.split())
        resultado.append(replace(linea, texto=texto) if texto != linea.texto else linea)
    return resultado


def _se_pueden_unir(primera: Linea, segunda: Linea) -> bool:
    texto_primera = primera.texto.rstrip()
    if (
        len(texto_primera) < 2
        or not texto_primera.endswith(_GUIONES)
        or not texto_primera[-2].isalpha()
    ):
        return False
    texto_segunda = segunda.texto.lstrip()
    if not texto_segunda:
        return False
    inicial = texto_segunda[0]
    if not (inicial.isalpha() and inicial.islower()):
        return False
    return _solapan_en_x(primera.caja, segunda.caja) and _es_renglon_siguiente(
        primera.caja, segunda.caja
    )


def _solapan_en_x(
    caja_a: tuple[float, float, float, float], caja_b: tuple[float, float, float, float]
) -> bool:
    menor = min(caja_a[2] - caja_a[0], caja_b[2] - caja_b[0])
    if menor <= 0:
        return False
    interseccion = min(caja_a[2], caja_b[2]) - max(caja_a[0], caja_b[0])
    return interseccion / menor > _SOLAPE_X_MINIMO


def _es_renglon_siguiente(
    caja_a: tuple[float, float, float, float], caja_b: tuple[float, float, float, float]
) -> bool:
    centro_a = (caja_a[1] + caja_a[3]) / 2
    centro_b = (caja_b[1] + caja_b[3]) / 2
    if not centro_b > centro_a:  # not(>) también descarta centros NaN
        return False
    alto_mayor = max(caja_a[3] - caja_a[1], caja_b[3] - caja_b[1])
    return caja_b[1] - caja_a[3] <= _FACTOR_HUECO_VERTICAL * alto_mayor


def _unir(primera: Linea, segunda: Linea) -> Linea:
    texto = primera.texto.rstrip()[:-1] + segunda.texto.lstrip()
    caja = (
        min(primera.caja[0], segunda.caja[0]),
        min(primera.caja[1], segunda.caja[1]),
        max(primera.caja[2], segunda.caja[2]),
        max(primera.caja[3], segunda.caja[3]),
    )
    return Linea(
        texto=texto,
        caja=caja,
        confianza=min(primera.confianza, segunda.confianza),
        palabras=[*primera.palabras, *segunda.palabras],
        orden=primera.orden,
    )
