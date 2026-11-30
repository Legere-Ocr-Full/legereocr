"""Pie de totales: las filas «rótulo + monto» que el layout deja fuera de la tabla.

PP-DocLayout-S recorta la caja de una tabla de factura justo antes de Subtotal / IVA / Total (impresos sin reglas),
así que Word y Excel perdían el pie. Aquí se mide si debajo de la tabla hay filas cuyo monto cae alineado a la derecha
con una columna numérica de la propia tabla; solo entonces se vuelve a extraer la tabla con la caja ampliada. Una tabla
sin pie (o con un párrafo debajo) no cambia: ningún renglón de texto corrido pasa la prueba del monto alineado.
"""

from __future__ import annotations

from statistics import median

from .aritmetica import numero_de

# Un rótulo de pie es corto; un párrafo no.
_MAX_ROTULO = 40
# La separación vertical entre filas del pie, en alturas de línea.
_SALTO_MAX = 1.6
# Fracción de las celdas de la columna que deben ser números para llamarla numérica.
_FRAC_NUMERICA = 0.6


def _alto(ln) -> float:
    return max(1.0, ln.caja[3] - ln.caja[1])


def _centro_y(ln) -> float:
    return (ln.caja[1] + ln.caja[3]) / 2


def _es_monto(texto: str) -> bool:
    r = numero_de(texto)
    return r is not None and not r[1]


def _bordes_derechos_de_montos(lineas, region, regiones_otras) -> list[float]:
    """Mediana del borde derecho de los montos del cuerpo, por columna (agrupados por cercanía)."""
    x0, y0, x1, y1 = region
    bordes = sorted(ln.caja[2] for ln in lineas
                    if y0 <= _centro_y(ln) <= y1 and x0 <= ln.caja[0] and ln.caja[2] <= x1 + 5
                    and _es_monto(ln.texto) and len(ln.texto.strip()) > 2)
    if not bordes:
        return []
    h = median(_alto(ln) for ln in lineas)
    grupos: list[list[float]] = [[bordes[0]]]
    for b in bordes[1:]:
        if b - grupos[-1][-1] <= h:
            grupos[-1].append(b)
        else:
            grupos.append([b])
    return [median(g) for g in grupos if len(g) >= 2]


def filas_de_pie(lineas, region, otras_regiones=()) -> list[list]:
    """Filas del pie bajo ``region`` (cada fila: sus líneas, el monto al final), o ``[]``."""
    x0, y0, x1, y1 = region
    ancho = max(1.0, x1 - x0)
    bordes = _bordes_derechos_de_montos(lineas, region, otras_regiones)
    if not bordes:
        return []
    h = median(_alto(ln) for ln in lineas)
    tol = max(0.04 * ancho, 1.5 * h)
    abajo = sorted((ln for ln in lineas
                    if _centro_y(ln) > y1 and ln.caja[0] >= x0 - h and ln.caja[2] <= x1 + 2 * h
                    and ln.texto.strip()
                    and not any(_centro_y(ln) > r[1] and _centro_y(ln) < r[3] and r[0] <= ln.caja[0] <= r[2]
                                for r in otras_regiones)),
                   key=_centro_y)
    filas: list[list] = []
    fondo = y1
    i = 0
    while i < len(abajo):
        ancla = abajo[i]
        fila = [ln for ln in abajo[i:] if abs(_centro_y(ln) - _centro_y(ancla)) <= 0.6 * _alto(ancla)]
        i += len(fila)
        fila.sort(key=lambda ln: ln.caja[0])
        monto = fila[-1]
        rotulos = fila[:-1]
        if (min(ln.caja[1] for ln in fila) - fondo > _SALTO_MAX * h
                or not _es_monto(monto.texto)
                or not any(abs(monto.caja[2] - b) <= tol for b in bordes)
                or len(rotulos) > 1
                or any(_es_monto(r.texto) or len(r.texto.strip()) > _MAX_ROTULO for r in rotulos)
                or any(r.caja[2] > monto.caja[0] for r in rotulos)):
            break
        filas.append(fila)
        fondo = max(ln.caja[3] for ln in fila)
    return filas


def _ultima_columna_numerica(tabla) -> bool:
    if not tabla.n_columnas:
        return False
    ult = tabla.n_columnas - 1
    textos = [c.texto for c in tabla.celdas
              if c.columna + c.colspan - 1 == ult and not c.es_encabezado and c.fila > 0 and c.texto.strip()]
    return bool(textos) and sum(_es_monto(t) for t in textos) >= _FRAC_NUMERICA * len(textos)


def ampliar_con_pie(tabla, pagina, imagen, extraer_en_region, otras_regiones=()):
    """``tabla`` con su pie de totales dentro, o la misma ``tabla`` si no tiene pie o la ampliación no es limpia.

    ``extraer_en_region(caja)`` devuelve la ``Tabla`` de esa caja (o ``None``).
    """
    if tabla.dudosa or not _ultima_columna_numerica(tabla):
        return tabla
    filas = filas_de_pie(pagina.lineas, tuple(tabla.region), otras_regiones)
    if not filas:
        return tabla
    x0, y0, x1, y1 = tabla.region
    fondo = max(ln.caja[3] for f in filas for ln in f)
    h = median(_alto(ln) for ln in pagina.lineas)
    nueva = extraer_en_region((x0, y0, x1, fondo + 0.3 * h))
    if nueva is None or nueva.dudosa or nueva.n_columnas != tabla.n_columnas:
        return tabla
    if nueva.n_filas != tabla.n_filas + len(filas):
        return tabla
    textos = {c.texto.strip() for c in nueva.celdas}
    if not all(f[-1].texto.strip() in textos for f in filas):
        return tabla
    nueva.confianza_region = tabla.confianza_region
    return nueva
