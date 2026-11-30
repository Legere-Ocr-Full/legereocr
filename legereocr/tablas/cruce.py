"""Cruce de las palabras YA reconocidas con las celdas de la rejilla — sin re-OCR.

La ventaja estructural sobre PP-Structure: el pipeline ya pagó el OCR de la
página (con preprocesado condicional, re-OCR selectivo y beam), así que las
celdas se llenan asignando esas palabras a la rejilla por geometría:

1. Se toman las palabras de las líneas cuyo CENTRO cae dentro de la región de
   la tabla (con una tolerancia de medio alto de palabra: los bordes de la
   región del layout no son exactos). Una línea sin ``palabras`` (sin
   posiciones CTC) participa como una pseudo-palabra del ancho de la línea.
2. Cada palabra va a la celda que CONTIENE su centro; si ninguna lo contiene
   (huecos entre bboxes de SLANet), va a la celda más cercana por distancia
   centro-a-caja, con tope de medio alto de la palabra + medio alto de celda
   mediano (más lejos = se queda sin celda y cuenta como "suelta").
3. El texto de la celda se arma ordenando sus palabras por línea de origen
   (orden de lectura ya calculado) y por X dentro de la línea.

Todo opera en píxeles de la imagen corregida (el contrato de ``tipos.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

from legereocr.tipos import Linea, Palabra

# Tolerancia de pertenencia a la región, como fracción del alto de la palabra.
_TOLERANCIA_REGION = 0.5


# Glifos que un OCR «lee» en el trazo de una regla de la tabla (o en un resto de
# línea) cuando la celda está vacía. Una celda vacía debe quedar vacía: un
# trazo suelto con confianza baja NO es contenido (un «-» impreso de verdad,
# p. ej. el cero de un balance, sale con confianza alta y se conserva).
_GLIFOS_DE_TRAZO = frozenset("-–—_|.·,:;'`¯~=")
_CONF_MIN_TRAZO = 0.7


def es_trazo_espurio(texto: str, confianza: float) -> bool:
    """¿Es un trazo suelto de baja confianza (resto de regla), no contenido?"""
    t = texto.strip()
    return bool(t) and confianza < _CONF_MIN_TRAZO and all(c in _GLIFOS_DE_TRAZO for c in t)


@dataclass
class PalabraEnTabla:
    """Palabra candidata con su procedencia (línea) para ordenar el texto de celda."""

    texto: str
    caja: tuple[float, float, float, float]
    confianza: float
    linea_idx: int        # índice de la línea de origen (orden de lectura)


def _centro(caja: tuple[float, float, float, float]) -> tuple[float, float]:
    return (caja[0] + caja[2]) / 2.0, (caja[1] + caja[3]) / 2.0


def _dentro(punto: tuple[float, float],
            caja: tuple[float, float, float, float], margen: float = 0.0) -> bool:
    x, y = punto
    return (caja[0] - margen <= x <= caja[2] + margen
            and caja[1] - margen <= y <= caja[3] + margen)


def _distancia_a_caja(punto: tuple[float, float],
                      caja: tuple[float, float, float, float]) -> float:
    """Distancia euclidiana del punto al rectángulo (0 si está dentro)."""
    x, y = punto
    dx = max(caja[0] - x, 0.0, x - caja[2])
    dy = max(caja[1] - y, 0.0, y - caja[3])
    return (dx * dx + dy * dy) ** 0.5


def palabras_en_region(lineas: list[Linea],
                       region: tuple[float, float, float, float]) -> list[PalabraEnTabla]:
    """Palabras de la página cuyo centro cae en ``region`` (con tolerancia).

    Las líneas se recorren en su orden actual (orden de lectura del pipeline);
    una línea sin ``palabras`` participa entera como pseudo-palabra — pierde
    granularidad pero no contenido.
    """
    resultado: list[PalabraEnTabla] = []
    for idx, linea in enumerate(lineas):
        fuentes: list[Palabra] = linea.palabras or [
            Palabra(texto=linea.texto, caja=linea.caja, confianza=linea.confianza)]
        for palabra in fuentes:
            if (not palabra.texto.strip()
                    or es_trazo_espurio(palabra.texto, palabra.confianza)):
                continue
            alto = max(1.0, palabra.caja[3] - palabra.caja[1])
            if _dentro(_centro(palabra.caja), region, margen=alto * _TOLERANCIA_REGION):
                resultado.append(PalabraEnTabla(palabra.texto, palabra.caja,
                                                palabra.confianza, idx))
    return resultado


def asignar_a_celdas(palabras: list[PalabraEnTabla],
                     cajas_celdas: list[tuple[float, float, float, float]],
                     ) -> tuple[list[list[PalabraEnTabla]], list[PalabraEnTabla]]:
    """Asigna cada palabra a una celda por contención del centro (o cercanía).

    Devuelve ``(por_celda, sueltas)``: ``por_celda[i]`` son las palabras de la
    celda ``i`` ORDENADAS para concatenar (línea de origen, luego X), y
    ``sueltas`` las que no encontraron celda razonable (señal para
    ``verificacion``: estructura que no cubre el contenido).
    """
    por_celda: list[list[PalabraEnTabla]] = [[] for _ in cajas_celdas]
    sueltas: list[PalabraEnTabla] = []
    if not cajas_celdas:
        return por_celda, list(palabras)

    altos_celda = sorted(c[3] - c[1] for c in cajas_celdas)
    alto_celda_mediano = altos_celda[len(altos_celda) // 2]

    destinos: list[int] = []
    for palabra in palabras:
        centro = _centro(palabra.caja)
        destino = -1
        # 1) contención estricta; con varias candidatas (bboxes solapados de
        # SLANet) gana la de centro más cercano.
        candidatas = [i for i, caja in enumerate(cajas_celdas)
                      if _dentro(centro, caja)]
        if candidatas:
            destino = min(candidatas,
                          key=lambda i: _distancia_centros(centro, cajas_celdas[i]))
        else:
            # 2) celda más cercana, con tope de distancia: medio alto de
            # palabra + medio alto de celda mediano.
            alto_palabra = max(1.0, palabra.caja[3] - palabra.caja[1])
            tope = alto_palabra / 2.0 + alto_celda_mediano / 2.0
            distancias = [(i, _distancia_a_caja(centro, caja))
                          for i, caja in enumerate(cajas_celdas)]
            i_min, d_min = min(distancias, key=lambda par: par[1])
            if d_min <= tope:
                destino = i_min
        destinos.append(destino)

    _unir_espacios_normales(palabras, destinos, cajas_celdas)
    for palabra, destino in zip(palabras, destinos):
        if destino >= 0:
            por_celda[destino].append(palabra)
        else:
            sueltas.append(palabra)

    for lista in por_celda:
        lista.sort(key=lambda p: (p.linea_idx, p.caja[0]))
    return por_celda, sueltas


# Hueco entre palabras vecinas de una línea que cuenta como espacio normal (fracción
# del alto): un espacio tipográfico mide ~0.25-0.45 del alto; el hueco entre dos
# columnas, bastante más.
_HUECO_ESPACIO = 0.6


def _unir_espacios_normales(palabras: list[PalabraEnTabla], destinos: list[int],
                            cajas_celdas: list[tuple]) -> None:
    """Una frase de la misma línea no se parte entre celdas por un espacio normal.

    Las palabras vecinas de una línea OCR separadas solo por un espacio normal
    (etiqueta alineada a la derecha que abarca varias columnas) van juntas a la
    celda que contiene la mayor parte de su ancho. Un hueco de columna sí parte.
    """
    por_linea: dict[int, list[int]] = {}
    for i, p in enumerate(palabras):
        por_linea.setdefault(p.linea_idx, []).append(i)
    for indices in por_linea.values():
        if len(indices) < 2:
            continue
        indices.sort(key=lambda i: palabras[i].caja[0])
        grupo = [indices[0]]
        for i in indices[1:] + [-1]:
            if i >= 0:
                a, b = palabras[grupo[-1]].caja, palabras[i].caja
                alto = max(1.0, min(a[3] - a[1], b[3] - b[1]))
                if b[0] - a[2] <= _HUECO_ESPACIO * alto:
                    grupo.append(i)
                    continue
            if len(grupo) > 1 and len({destinos[g] for g in grupo}) > 1:
                peso: dict[int, float] = {}
                for g in grupo:
                    c = palabras[g].caja
                    if destinos[g] >= 0:
                        peso[destinos[g]] = peso.get(destinos[g], 0.0) + (c[2] - c[0])
                if peso:
                    mejor = max(peso, key=lambda k: peso[k])
                    for g in grupo:
                        destinos[g] = mejor
            grupo = [i]


def _distancia_centros(punto: tuple[float, float],
                       caja: tuple[float, float, float, float]) -> float:
    cx, cy = _centro(caja)
    return ((punto[0] - cx) ** 2 + (punto[1] - cy) ** 2) ** 0.5


def texto_de_celda(palabras: list[PalabraEnTabla]) -> tuple[str, float | None]:
    """Concatena las palabras ya ordenadas; devuelve ``(texto, conf_ocr_min)``.

    La confianza OCR de la celda es el MÍNIMO de sus palabras (peor caso
    honesto: una cifra dudosa no se esconde tras una media alta). Celda sin
    palabras → ``("", None)``.
    """
    if not palabras:
        return "", None
    texto = " ".join(p.texto for p in palabras)
    return texto, min(p.confianza for p in palabras)
