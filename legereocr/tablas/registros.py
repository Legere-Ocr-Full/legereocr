"""De la rejilla con textos a registros: encabezados de columna → lista de dicts.

El nivel 3 de la capa relacional: una tabla no se entrega como rejilla
de strings sino como registros — cada celda de datos ligada a su encabezado de
columna. Reglas:

* Fila(s) de TÍTULO: una fila inicial con UNA sola celda que abarca todo el
  ancho («PRESUPUESTO» sobre la tabla) no es el encabezado: se excluye de los
  nombres de columna, el encabezado es la fila siguiente y el título se
  conserva aparte (``titulo_de_tabla``). Si la fila siguiente parece de datos
  (trae un número), no hay título que apartar.
* Encabezados: las celdas marcadas ``es_encabezado`` (``<thead>`` de SLANet);
  si el modelo no emitió ``<thead>``, la PRIMERA fila. Un encabezado con
  colspan reparte su texto a todas sus columnas; varias filas de encabezado se
  concatenan por columna (de arriba abajo). Columna sin texto de encabezado →
  ``col_N`` (1-based). Nombres duplicados se desambiguan con sufijo ``_2``...
* Registros: una entrada por fila de datos; la celda ancla de un span aporta su
  texto a SU columna y las columnas cubiertas quedan ``""`` (no se duplica el
  valor: el dato existe UNA vez). La clave ``_celdas`` lleva caja y confianza
  por columna con celda real (el contrato del diseño (docs/DISENO.md) §nivel 3).
* Confianza por celda: ``min(conf_estructura, conf_ocr)`` — la estructura
  aporta la prob del token de SLANet y el OCR el mínimo de sus palabras; una
  celda vacía hereda solo la de estructura.
"""

from __future__ import annotations

from .estructura import CeldaEstructura


_MAX_FILAS_TITULO = 2


def filas_de_titulo(celdas: list[CeldaEstructura], textos: list[str],
                    n_columnas: int, n_filas: int) -> int:
    """Nº de filas iniciales que son TÍTULO de la tabla (una celda de ancho completo).

    Solo cuenta si quedan al menos dos filas más (encabezado + un dato) y la
    fila que sigue al título no parece un registro (ninguna celda numérica).
    """
    if n_columnas < 2 or n_filas < 3:
        return 0
    k = 0
    while k < min(_MAX_FILAS_TITULO, n_filas - 2):
        activas = [i for i, c in enumerate(celdas)
                   if c.fila <= k < c.fila + c.rowspan]
        if (len(activas) == 1 and celdas[activas[0]].fila == k
                and celdas[activas[0]].colspan >= n_columnas
                and textos[activas[0]].strip()):
            k += 1
        else:
            break
    if k and _fila_con_numero(celdas, textos, k):
        return 0
    return k


def _fila_con_numero(celdas: list[CeldaEstructura], textos: list[str],
                     fila: int) -> bool:
    from .aritmetica import numero_de

    for celda, texto in zip(celdas, textos):
        if celda.fila == fila:
            parseo = numero_de(texto)
            if parseo is not None and not parseo[1]:
                return True
    return False


def titulo_de_tabla(celdas: list[CeldaEstructura], textos: list[str],
                    n_columnas: int, n_filas: int) -> str:
    """Texto del título de la tabla (filas iniciales de ancho completo), o ``""``."""
    k = filas_de_titulo(celdas, textos, n_columnas, n_filas)
    partes = [textos[i].strip() for i, c in enumerate(celdas) if c.fila < k]
    return " ".join(p for p in partes if p)


def nombres_de_columnas(celdas: list[CeldaEstructura],
                        textos: list[str], n_columnas: int) -> tuple[list[str], int]:
    """Encabezados por columna y nº de filas de encabezado.

    ``textos[i]`` es el texto ya cruzado de ``celdas[i]``. Devuelve
    ``(encabezados, filas_encabezado)``: ``filas_encabezado`` delimita dónde
    empiezan los datos (las filas ``< filas_encabezado`` no producen registro).
    """
    if not celdas:
        return [], 0
    n_filas = 1 + max(c.fila + c.rowspan - 1 for c in celdas)
    titulo = filas_de_titulo(celdas, textos, n_columnas, n_filas)
    indices_thead = [i for i, c in enumerate(celdas) if c.es_encabezado]
    if indices_thead:
        filas_encabezado = 1 + max(celdas[i].fila + celdas[i].rowspan - 1
                                   for i in indices_thead)
        if titulo and filas_encabezado <= titulo:
            filas_encabezado = titulo + 1         # el thead solo cubría el título
    else:
        filas_encabezado = titulo + 1             # convención: primera fila
    if titulo:
        indices_thead = [i for i, c in enumerate(celdas)
                         if titulo <= c.fila < filas_encabezado]
    elif not indices_thead:
        indices_thead = [i for i, c in enumerate(celdas) if c.fila == 0]

    partes: list[list[str]] = [[] for _ in range(n_columnas)]
    for i in sorted(indices_thead, key=lambda i: (celdas[i].fila, celdas[i].columna)):
        celda = celdas[i]
        texto = textos[i].strip()
        if not texto:
            continue
        for col in range(celda.columna, min(celda.columna + celda.colspan,
                                            n_columnas)):
            partes[col].append(texto)

    encabezados: list[str] = []
    vistos: dict[str, int] = {}
    usados: set[str] = set()
    for col in range(n_columnas):
        nombre = " ".join(partes[col]).strip() or f"col_{col + 1}"
        repeticiones = vistos.get(nombre, 0)
        final = nombre if not repeticiones else f"{nombre}_{repeticiones + 1}"
        while final in usados:                # «A», «A», «A_2» no deben chocar en «A_2»
            repeticiones += 1
            final = f"{nombre}_{repeticiones + 1}"
        vistos[nombre] = repeticiones + 1
        usados.add(final)
        encabezados.append(final)
    return encabezados, filas_encabezado


def construir_registros(celdas: list[CeldaEstructura], textos: list[str],
                        confianzas: list[float], encabezados: list[str],
                        filas_encabezado: int, n_filas: int) -> list[dict]:
    """Filas de datos → lista de dicts ``{encabezado: texto, "_celdas": {...}}``.

    ``confianzas[i]`` es la confianza FINAL de ``celdas[i]`` (ya combinada
    estructura+OCR). Una celda con ``rowspan`` solo aparece en su fila ancla
    (replicarla inventaría datos; el consumidor ve el span en ``_celdas``).
    """
    n_columnas = len(encabezados)
    registros: list[dict] = []
    for fila in range(filas_encabezado, n_filas):
        registro: dict = {nombre: "" for nombre in encabezados}
        detalle: dict = {}
        for i, celda in enumerate(celdas):
            if celda.fila != fila or celda.columna >= n_columnas:
                continue
            nombre = encabezados[celda.columna]
            registro[nombre] = textos[i].strip()
            detalle[nombre] = {
                "caja": tuple(round(v, 1) for v in celda.caja),
                "confianza": round(confianzas[i], 4),
            }
            if celda.colspan > 1 or celda.rowspan > 1:
                detalle[nombre]["colspan"] = celda.colspan
                detalle[nombre]["rowspan"] = celda.rowspan
        registro["_celdas"] = detalle
        registros.append(registro)
    return registros


def confianza_de_celda(conf_estructura: float, conf_ocr: float | None) -> float:
    """``min(estructura, ocr)``; sin palabras la celda vale lo que su estructura."""
    if conf_ocr is None:
        return round(conf_estructura, 4)
    return round(min(conf_estructura, conf_ocr), 4)
