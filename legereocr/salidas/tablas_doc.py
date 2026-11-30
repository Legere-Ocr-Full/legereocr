"""Tablas de una página listas para Word y Excel: UNA sola fuente (``TablaDoc``).

Une las dos vías que hay en el proyecto sin duplicar:

* la **rejilla por reglas** (``estructura_tabla.construir_tablas``: celdas = huecos entre las líneas
  reales de la imagen o las reglas vectoriales del PDF nativo), y
* las tablas del **nivel 3** (``pagina.tablas``: layout + SLANet + consenso con las líneas), que
  cubren las tablas sin reglas.

Las tablas dudosas NO se tiran: salen marcadas (``dudosa=True``) y el consumidor decide. Cada celda
lleva sus líneas de texto, los bordes que de verdad existen en la imagen (por arista) y si el texto
va girado. Todo en px de la imagen CORREGIDA.
"""
from __future__ import annotations
from .. import _entorno

import os
from dataclasses import dataclass, field, replace

from legereocr.tipos import Linea, Palabra

__all__ = ["CeldaDoc", "TablaDoc", "tablas_de_pagina"]


def _todos_los_bordes() -> dict[str, bool]:
    return {"arriba": True, "abajo": True, "izq": True, "der": True}


@dataclass
class CeldaDoc:
    """Celda lógica: posición, spans, caja, texto y líneas, bordes reales y orientación."""

    fila: int
    columna: int
    rowspan: int = 1
    colspan: int = 1
    caja: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    texto: str = ""
    lineas: list[Linea] = field(default_factory=list)
    bordes: dict[str, bool] = field(default_factory=_todos_los_bordes)   # arriba/abajo/izq/der
    vertical: bool = False        # texto girado 90°
    encabezado: bool = False
    # Medidos de la TINTA (no de la caja inflada del detector); 0 / False = sin medir.
    tam_px: float = 0.0           # tamaño de fuente (em) en px de la imagen corregida
    negrita: bool = False
    fondo: str = ""               # relleno RRGGBB de la celda ("" = papel sin relleno)
    color_texto: str = ""         # color RRGGBB de la letra cuando es CLARA sobre fondo oscuro ("" = negro)
    # Subíndices y superíndices medidos de la tinta: ``id(línea) -> [(inicio, fin, "sub" | "sup")]`` sobre ``linea.texto``.
    indices: dict = field(default_factory=dict)


@dataclass
class TablaDoc:
    """Tabla reconstruida: rejilla lógica, fronteras de la malla (px) y su procedencia."""

    caja: tuple[float, float, float, float]
    n_filas: int
    n_columnas: int
    celdas: list[CeldaDoc]
    fronteras_x: list[float] = field(default_factory=list)   # n_columnas+1 valores o []
    fronteras_y: list[float] = field(default_factory=list)   # n_filas+1 valores o []
    origen: str = "reglas"        # "reglas" | "nivel3"
    dudosa: bool = False


# Una tabla del nivel 3 que cubre al menos esta fracción de la menor de las dos cajas es LA MISMA
# que una de reglas (la de reglas manda en la geometría: es exacta).
_SOLAPE_MISMA_TABLA = 0.6
# Ventana (px) y cobertura mínima para decir que una arista tiene regla de verdad.
_VENTANA_ARISTA_PX = 6
_COBERTURA_ARISTA = 0.5
# Texto girado: la línea es al menos tanto más alta que ancha.
_RAZON_VERTICAL = 1.8


def _area(c) -> float:
    return max(0.0, c[2] - c[0]) * max(0.0, c[3] - c[1])


def _solape(a, b) -> float:
    """Intersección / área de la menor de las dos cajas."""
    inter = _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    menor = min(_area(a), _area(b))
    return inter / menor if menor > 0 else 0.0


def _linea_de(palabras: list[Palabra]) -> Linea:
    cajas = [p.caja for p in palabras]
    caja = (min(c[0] for c in cajas), min(c[1] for c in cajas),
            max(c[2] for c in cajas), max(c[3] for c in cajas))
    conf = sum(p.confianza for p in palabras) / len(palabras)
    return Linea(texto=" ".join(p.texto for p in palabras), caja=caja, confianza=conf,
                 palabras=list(palabras))


def _lineas_de_celda(palabras: list[Palabra], origen: dict[int, int]) -> list[Linea]:
    """Agrupa las palabras de una celda en líneas (las mismas líneas OCR de la página)."""
    grupos: dict[int, list[Palabra]] = {}
    for p in palabras:
        grupos.setdefault(origen.get(id(p), -1 - len(grupos)), []).append(p)
    lineas = [_linea_de(sorted(g, key=lambda p: p.caja[0])) for g in grupos.values()]
    lineas.sort(key=lambda ln: (ln.caja[1], ln.caja[0]))
    return lineas


def _es_vertical(lineas: list[Linea]) -> bool:
    largas = [ln for ln in lineas if len(ln.texto.strip()) >= 3]
    if not largas:
        return False
    altas = sum(1 for ln in largas
                if (ln.caja[3] - ln.caja[1]) > _RAZON_VERTICAL * (ln.caja[2] - ln.caja[0]))
    return altas * 2 > len(largas)


def _cobertura(mascara, x0, y0, x1, y1, horizontal: bool) -> float:
    """Fracción del largo de la arista cubierta por la máscara de reglas (ventana ±)."""
    alto, ancho = mascara.shape
    v = _VENTANA_ARISTA_PX
    if horizontal:
        ya, yb = int(max(0, y0 - v)), int(min(alto, y0 + v + 1))
        xa, xb = int(max(0, x0)), int(min(ancho, x1))
        if yb <= ya or xb <= xa:
            return 0.0
        return float((mascara[ya:yb, xa:xb].max(axis=0) > 0).mean())
    xa, xb = int(max(0, x0 - v)), int(min(ancho, x0 + v + 1))
    ya, yb = int(max(0, y0)), int(min(alto, y1))
    if xb <= xa or yb <= ya:
        return 0.0
    return float((mascara[ya:yb, xa:xb].max(axis=1) > 0).mean())


def _bordes_de(caja, masks) -> dict[str, bool]:
    if masks is None:
        return {"arriba": False, "abajo": False, "izq": False, "der": False}
    h, v = masks
    x0, y0, x1, y1 = caja
    return {
        "arriba": _cobertura(h, x0, y0, x1, y0, True) >= _COBERTURA_ARISTA,
        "abajo": _cobertura(h, x0, y1, x1, y1, True) >= _COBERTURA_ARISTA,
        "izq": _cobertura(v, x0, y0, x0, y1, False) >= _COBERTURA_ARISTA,
        "der": _cobertura(v, x1, y0, x1, y1, False) >= _COBERTURA_ARISTA,
    }


def _desde_visual(tv, origen, masks, masks_rectas=None) -> TablaDoc:
    celdas = []
    for c in tv.celdas:
        lineas = _lineas_de_celda(c.palabras, origen)
        celdas.append(CeldaDoc(
            fila=c.fila, columna=c.columna, rowspan=c.rowspan, colspan=c.colspan, caja=c.caja,
            texto=c.texto(), lineas=lineas,
            bordes=(_bordes_de(c.caja_recta, masks_rectas)
                    if tv.giro and c.caja_recta and masks_rectas else _bordes_de(c.caja, masks)),
            vertical=_es_vertical(lineas)))
    return TablaDoc(caja=tv.caja, n_filas=tv.n_filas, n_columnas=tv.n_columnas, celdas=celdas,
                    fronteras_x=list(tv.fronteras_x), fronteras_y=list(tv.fronteras_y),
                    origen="reglas")


def _fronteras_n3(celdas, n: int, eje: int) -> list[float]:
    """Fronteras (px) de la malla del nivel 3 desde las celdas sin span; [] si faltan."""
    tramos = []
    for k in range(n):
        if eje == 0:
            simples = [c.caja for c in celdas if (c.columna, c.colspan) == (k, 1)]
        else:
            simples = [c.caja for c in celdas if (c.fila, c.rowspan) == (k, 1)]
        if not simples:
            return []
        tramos.append((min(b[eje] for b in simples), max(b[eje + 2] for b in simples)))
    bordes = ([tramos[0][0]] + [(a[1] + b[0]) / 2 for a, b in zip(tramos, tramos[1:])]
              + [tramos[-1][1]])
    return bordes if all(b > a for a, b in zip(bordes, bordes[1:])) else []


def _centro_en(caja, region) -> bool:
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def _caja_de_ultima_fila(t, lineas_pagina) -> dict[int, tuple]:
    """Cajas de las celdas de la última fila con el borde inferior ampliado hasta las líneas que ya empiezan dentro.

    SLANet a veces recorta la última fila (16 px de alto sobre una línea de 46): sin ampliarla la celda no recoge
    sus palabras y queda sin texto en la caja. Solo crece hacia abajo y solo hasta lo que una línea de la página, cuyo centro
    horizontal cae en la celda, ya ocupa desde dentro de la fila.
    """
    ultima = max((c.fila + c.rowspan - 1 for c in t.celdas), default=0)
    nuevas = {}
    for c in t.celdas:
        if c.fila + c.rowspan - 1 != ultima:
            continue
        x0, y0, x1, y1 = c.caja
        fondo = y1
        for ln in lineas_pagina:
            lx0, ly0, lx1, ly1 = ln.caja
            if y0 <= ly0 < y1 and ly1 > y1 and x0 <= (lx0 + lx1) / 2 <= x1:
                fondo = max(fondo, ly1)
        if fondo > y1:
            nuevas[id(c)] = (x0, y0, x1, fondo)
    return nuevas


def _desde_nivel3(t, lineas_pagina, masks) -> TablaDoc:
    celdas = []
    ampliadas = _caja_de_ultima_fila(t, lineas_pagina)
    for c in t.celdas:
        caja = ampliadas.get(id(c), c.caja)
        propias = []
        for ln in lineas_pagina:
            ws = [w for w in (ln.palabras or []) if w.texto.strip() and _centro_en(w.caja, caja)]
            if ws:
                propias.append(_linea_de(ws))
        if not propias and c.texto.strip():
            propias = [Linea(texto=c.texto.strip(), caja=caja, confianza=c.confianza,
                             palabras=[])]
        celdas.append(CeldaDoc(
            fila=c.fila, columna=c.columna, rowspan=c.rowspan, colspan=c.colspan, caja=caja,
            texto=c.texto.strip(), lineas=propias, bordes=_bordes_de(caja, masks),
            vertical=_es_vertical(propias), encabezado=bool(c.es_encabezado)))
    td = TablaDoc(caja=tuple(t.region), n_filas=t.n_filas, n_columnas=t.n_columnas, celdas=celdas,
                  fronteras_x=_fronteras_n3(t.celdas, t.n_columnas, 0),
                  fronteras_y=_fronteras_n3(t.celdas, t.n_filas, 1),
                  origen="nivel3", dudosa=bool(t.dudosa))
    if ampliadas and td.fronteras_y:
        td.fronteras_y[-1] = max(td.fronteras_y[-1], max(c.caja[3] for c in celdas))
    _quitar_fila_de_fuera(td)
    _encoger_spans_vacios(td)
    return td


def _encoger_spans_vacios(t: TablaDoc) -> None:
    """Un span cuyo texto cae entero en UNA de sus columnas se encoge a esa columna.

    SLANet extiende el rótulo de un pie sobre columnas vacías («Subtotal» abarca de la A a la D aunque el texto esté
    bajo la D) y en Excel/Word el rótulo cae en la primera. No se toca: la celda que abarca toda la tabla (un título), la
    que tiene texto en varias columnas (cruza fronteras) ni la que tiene borde propio a ambos lados (caja dibujada).
    """
    fx = t.fronteras_x
    if len(fx) != t.n_columnas + 1:
        return
    for c in t.celdas:
        if c.colspan < 2 or c.colspan >= t.n_columnas or c.rowspan != 1 or not c.texto.strip():
            continue
        if c.bordes.get("izq") and c.bordes.get("der"):
            continue
        ws = [w for ln in c.lineas for w in ln.palabras if w.texto.strip()]
        if not ws:
            continue
        x0, x1 = min(w.caja[0] for w in ws), max(w.caja[2] for w in ws)
        cubiertas = [k for k in range(c.columna, c.columna + c.colspan) if x1 > fx[k] and x0 < fx[k + 1]]
        if len(cubiertas) != 1:
            continue
        k = cubiertas[0]
        c.columna, c.colspan = k, 1
        c.caja = (fx[k], c.caja[1], fx[k + 1], c.caja[3])


def _quitar_fila_de_fuera(t: TablaDoc) -> None:
    """Quita la primera fila si es el renglón de texto que SLANet recogió por encima de la región de la tabla.

    Con la página torcida la rejilla agrega arriba una fila con UNA sola celda con texto (el renglón de encima, p. ej.
    «Forma de pago: …»), cuyas líneas empiezan por encima de la caja de la tabla (el layout la cortó ahí). Ese texto ya sale como párrafo.
    """
    if t.n_filas < 3:
        return
    primera = [c for c in t.celdas if c.fila == 0]
    con_texto = [c for c in primera if c.texto]
    if (len(con_texto) != 1 or any(c.rowspan > 1 for c in primera) or not con_texto[0].lineas
            or not all(ln.caja[1] < t.caja[1] for ln in con_texto[0].lineas)):
        return
    t.celdas = [replace(c, fila=c.fila - 1) for c in t.celdas if c.fila > 0]
    t.n_filas -= 1
    if len(t.fronteras_y) == t.n_filas + 2:
        t.fronteras_y = t.fronteras_y[1:]


# ---------------------------------------------------------------- rejilla desde el texto (sin reglas)
# Hueco horizontal (en alturas de palabra) que separa dos celdas de una misma fila.
_HUECO_CELDA = 1.3


def _segmentos_de_fila(palabras: list[Palabra], altura: float) -> list[list[Palabra]]:
    ordenadas = sorted(palabras, key=lambda w: w.caja[0])
    segs: list[list[Palabra]] = [[ordenadas[0]]]
    for w in ordenadas[1:]:
        if w.caja[0] - segs[-1][-1].caja[2] > _HUECO_CELDA * altura:
            segs.append([w])
        else:
            segs[-1].append(w)
    return segs


def _x_de(seg: list[Palabra]) -> tuple[float, float]:
    return min(w.caja[0] for w in seg), max(w.caja[2] for w in seg)


def _solape_x(a: tuple[float, float], b: tuple[float, float]) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def _rejilla_desde_texto(t, lineas_pagina) -> "TablaDoc | None":
    """Reconstruye las COLUMNAS de una tabla sin reglas desde la geometría de sus palabras.

    El nivel 3 deja a veces columnas vacías y las demás corridas cuando el encabezado va alineado a
    la izquierda y los números a la derecha. Aquí las filas son las del nivel 3 (bandas de y) y las
    columnas salen de las filas que parten en el MISMO número de segmentos (el encabezado incluido):
    la unión de sus intervalos x fija cada columna, y las demás filas se reparten por solape.
    Devuelve ``None`` si no hay una rejilla consistente.
    """
    from statistics import median

    region = tuple(t.region)
    palabras = [w for ln in lineas_pagina for w in (ln.palabras or [])
                if w.texto.strip() and _centro_en(w.caja, region)]
    fy = _fronteras_n3(t.celdas, t.n_filas, 1)
    if len(palabras) < 4 or not fy:
        return None
    altura = float(median(w.caja[3] - w.caja[1] for w in palabras))
    filas: list[list[Palabra]] = [[] for _ in range(t.n_filas)]
    for w in palabras:
        cy = (w.caja[1] + w.caja[3]) / 2
        k = max(0, min(t.n_filas - 1, next((i for i in range(t.n_filas) if cy < fy[i + 1]),
                                           t.n_filas - 1)))
        filas[k].append(w)
    segs = [_segmentos_de_fila(f, altura) if f else [] for f in filas]
    cuentas = [len(s) for s in segs if len(s) >= 2]
    if len(cuentas) < 2:
        return None
    n = max(c for c in set(cuentas) if cuentas.count(c) == max(map(cuentas.count, set(cuentas))))
    ancla = [s for s in segs if len(s) == n]
    if len(ancla) < 2 or n < 2:
        return None
    cols = []
    for k in range(n):
        xs = [_x_de(s[k]) for s in ancla]
        cols.append((min(a for a, _ in xs), max(b for _, b in xs)))
    if any(b[0] <= a[1] for a, b in zip(cols, cols[1:])):
        return None                                           # columnas que se pisan: no es una rejilla
    # cada segmento -> rango de columnas [c0, c1]
    por_celda: dict[tuple[int, int, int], list[Palabra]] = {}
    for i, fila in enumerate(segs):
        for sg in fila:
            xs = _x_de(sg)
            ov = [_solape_x(xs, c) for c in cols]
            tocadas = [j for j, o in enumerate(ov) if o > 0]
            if not tocadas:
                centro = (xs[0] + xs[1]) / 2
                tocadas = [min(range(n), key=lambda j: abs(centro - (cols[j][0] + cols[j][1]) / 2))]
            c0, c1 = tocadas[0], tocadas[-1]
            if c1 > c0 and len(sg) and sum(ov[j] > 0 for j in range(c0, c1 + 1)) < 2:
                c1 = c0
            por_celda.setdefault((i, c0, c1 - c0 + 1), []).extend(sg)
    ocupadas = {(i, c) for (i, c0, cs) in por_celda for c in range(c0, c0 + cs)}
    if any(all((i, c) not in ocupadas for i in range(1, t.n_filas)) for c in range(n)):
        return None                                           # sigue habiendo una columna vacía
    fx = [min(w.caja[0] for w in palabras) - 4.0]
    fx += [(a[1] + b[0]) / 2 for a, b in zip(cols, cols[1:])]
    fx += [max(w.caja[2] for w in palabras) + 4.0]
    enc = {c.fila for c in t.celdas if c.es_encabezado}
    celdas, cubiertas = [], set()
    for (i, c0, cs), ws in sorted(por_celda.items()):
        ws = sorted(ws, key=lambda w: (round((w.caja[1] + w.caja[3]) / (2 * altura)), w.caja[0]))
        lineas = _lineas_de_celda(ws, {id(w): k for k, ln in enumerate(lineas_pagina)
                                       for w in (ln.palabras or [])})
        caja = (fx[c0], fy[i], fx[c0 + cs], fy[i + 1])
        celdas.append(CeldaDoc(
            fila=i, columna=c0, colspan=cs, caja=caja, texto=" ".join(w.texto for w in ws).strip(),
            lineas=lineas, bordes={"arriba": False, "abajo": False, "izq": False, "der": False},
            vertical=_es_vertical(lineas), encabezado=i in enc))
        cubiertas.update((i, c) for c in range(c0, c0 + cs))
    for i in range(t.n_filas):
        for c in range(n):
            if (i, c) not in cubiertas:
                celdas.append(CeldaDoc(
                    fila=i, columna=c, caja=(fx[c], fy[i], fx[c + 1], fy[i + 1]), encabezado=i in enc,
                    bordes={"arriba": False, "abajo": False, "izq": False, "der": False}))
    return TablaDoc(caja=region, n_filas=t.n_filas, n_columnas=n, celdas=celdas,
                    fronteras_x=fx, fronteras_y=fy, origen="nivel3", dudosa=bool(t.dudosa))


# Fracción de las filas de una tabla sin reglas que deben ser campos etiqueta/valor para tomarla por formulario.
_FRAC_FILAS_CAMPOS = 0.8


def _es_bloque_de_campos(t, pagina) -> bool:
    """¿La «tabla» del nivel 3 es un bloque de pares etiqueta/valor que la capa relacional ya extrajo?

    El detector S ve como tabla un formulario de dos columnas (etiqueta: valor) y el Excel lo duplicaba: una hoja con
    los pares y otra, ``Campos``, con los mismos. Solo una rejilla SIN reglas (la de reglas es tabla dibujada), de dos
    columnas, cuyas filas son en su gran mayoría campos de la página (la etiqueta cae dentro de la región).
    ``LEGERE_TABLAS_CAMPOS=1`` conserva esas hojas.
    """
    campos = getattr(pagina, "campos", None)
    if (not campos or t.n_columnas != 2 or t.n_filas < 2
            or _entorno.booleano("LEGERE_TABLAS_CAMPOS", False)):
        return False
    x0, y0, x1, y1 = (float(v) for v in t.region)
    dentro = 0
    for c in campos:
        cx = (c.caja_etiqueta[0] + c.caja_etiqueta[2]) / 2
        cy = (c.caja_etiqueta[1] + c.caja_etiqueta[3]) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            dentro += 1
    return dentro >= _FRAC_FILAS_CAMPOS * t.n_filas


# Una «tabla» de 3+ columnas sin reglas en la que menos de esta fracción de las filas reparte su texto en 2+ celdas.
_FRAC_FILAS_REPARTIDAS = 0.5


def _es_texto_suelto(t) -> bool:
    """¿La «tabla» del nivel 3 es texto corrido que SLANet partió en una rejilla de columnas casi vacías?

    El layout S funde a veces el membrete, las etiquetas y la cabecera de la tabla real en una sola región (factura
    con título y datos a dos columnas): la rejilla sale de 3+ columnas con el texto de cada fila entero en UNA celda y
    el resto vacío. Una tabla de verdad reparte la mayoría de sus filas en varias celdas. Las de reglas no pasan por
    aquí (el trazado ya probó que son tabla).
    """
    if t.n_columnas < 3 or t.n_filas < 3 or not getattr(t, "celdas", None):
        return False
    llenas: dict[int, int] = {}
    for c in t.celdas:
        if c.texto.strip():
            llenas[c.fila] = llenas.get(c.fila, 0) + (2 if c.colspan > 1 else 1)
    repartidas = sum(1 for n in llenas.values() if n >= 2)
    return bool(llenas) and repartidas < _FRAC_FILAS_REPARTIDAS * t.n_filas


# Filas de ancho completo (sin contar la primera, el título) que delatan un párrafo metido en la «tabla».
_MIN_FILAS_PARRAFO = 2


def _es_campos_con_parrafo(t, pagina) -> bool:
    """¿La «tabla» de 2 columnas es un bloque de pares etiqueta/valor estirado sobre el párrafo que le sigue?

    Con la página torcida el detector toma el formulario Y el párrafo de debajo como una sola rejilla, y el párrafo
    entra como filas de ancho completo. Las etiquetas ya salen en ``Pagina.campos`` (hoja Campos). Se descarta solo si
    la mitad de las filas son campos de la página y hay párrafo; una tabla en la que los dos motores coinciden
    (``consenso == "ambos"``) se respeta.
    """
    campos = getattr(pagina, "campos", None)
    if (not campos or t.n_columnas != 2 or t.n_filas < 4 or not getattr(t, "celdas", None)
            or (getattr(t, "verificacion", None) or {}).get("consenso") == "ambos"):
        return False
    x0, y0, x1, y1 = (float(v) for v in t.region)
    dentro = sum(1 for c in campos
                 if x0 <= (c.caja_etiqueta[0] + c.caja_etiqueta[2]) / 2 <= x1
                 and y0 <= (c.caja_etiqueta[1] + c.caja_etiqueta[3]) / 2 <= y1)
    anchas = {c.fila for c in t.celdas if c.colspan >= t.n_columnas and c.texto.strip() and c.fila > 0}
    return dentro >= 0.5 * t.n_filas and len(anchas) >= _MIN_FILAS_PARRAFO


def _pie_como_texto(t: TablaDoc) -> None:
    """Saca de la tabla las filas finales «rótulo + monto» (el pie de totales) para que el Word las deje como texto.

    Cuando el layout incluye el pie en la región, su rótulo ocupa varias columnas fundidas y el Word lo recorta; sin el
    pie dentro, sale como texto alineado a la derecha (lo mismo que cuando el layout lo deja fuera). Solo una tabla
    de 4+ columnas cuya última fila tiene a lo sumo un rótulo y un monto en la última columna.
    """
    from legereocr.tablas.aritmetica import numero_de

    if getattr(t, "n_columnas", 0) < 4 or t.n_filas < 4:
        return
    por_fila: dict[int, list[CeldaDoc]] = {}
    for c in t.celdas:
        if c.texto:
            por_fila.setdefault(c.fila, []).append(c)

    def es_pie(f: int) -> bool:
        cs = sorted(por_fila.get(f, []), key=lambda c: c.columna)
        if not cs or len(cs) > 2 or any(c.rowspan > 1 for c in t.celdas if c.fila == f):
            return False
        monto = cs[-1]
        return (monto.columna + monto.colspan == t.n_columnas and numero_de(monto.texto) is not None
                and (len(cs) == 1 or numero_de(cs[0].texto) is None))

    primera = t.n_filas
    while primera > 2 and es_pie(primera - 1):
        primera -= 1
    if primera == t.n_filas:
        return
    lineas = [ln for c in t.celdas if c.fila >= primera for ln in c.lineas]
    if not lineas:
        return
    t.celdas = [c for c in t.celdas if c.fila < primera]
    t.n_filas = primera
    t.caja = (t.caja[0], t.caja[1], t.caja[2], max(t.caja[1] + 1.0, min(ln.caja[1] for ln in lineas) - 1.0))
    t.fronteras_y = t.fronteras_y[:primera] + [t.caja[3]] if t.fronteras_y else []


def _sin_repetidas(nivel3: list) -> list:
    """El layout puede dar la misma tabla dos veces: misma forma y una región dentro de la otra. Queda la mayor (el Word
    repetía el bloque entero). Con otra forma son tablas distintas y quedan las dos."""
    quedan: list = []
    for t in sorted(nivel3, key=lambda t: -_area(tuple(t.region))):
        if not any(_solape(tuple(t.region), tuple(o.region)) >= 0.9
                   and ((t.n_filas, t.n_columnas) == (o.n_filas, o.n_columnas) or _contenido_repetido(t, o))
                   for o in quedan):
            quedan.append(t)
    quedan = [t for t in quedan if not _es_fusion_de_otras(t, quedan)]
    return [t for t in nivel3 if any(t is q for q in quedan)]


def _es_fusion_de_otras(t, tablas: list) -> bool:
    """Una región que abarca DOS o más tablas más que cubren la mayor parte de ella es esas tablas fundidas por el
    layout: dejarla las sacaba dos veces (la fundida con celdas revueltas y cada una de las buenas)."""
    caja = tuple(t.region)
    dentro = [tuple(o.region) for o in tablas if o is not t and _area(tuple(o.region)) < _area(caja)
              and _solape(tuple(o.region), caja) >= 0.9]
    return len(dentro) >= 2 and sum(_area(c) for c in dentro) >= 0.5 * _area(caja)


def _contenido_repetido(t, mayor) -> bool:
    """¿Todo el texto de la tabla ``t`` ya está en las celdas de ``mayor`` (que la contiene)? Pasa cuando el layout y el
    consenso dan la misma tabla con otra rejilla (p. ej. sin la columna de rótulos): el Word la sacaba dos veces."""
    from collections import Counter

    def textos(x):
        return Counter(c.texto.strip() for c in x.celdas if len(c.texto.strip()) >= 2)

    chico, grande = textos(t), textos(mayor)
    n = sum(chico.values())
    return n >= 6 and sum((chico & grande).values()) >= 0.9 * n


def _columna_hueca(t) -> bool:
    """Una columna del nivel 3 sin texto en todo el cuerpo: síntoma de columnas corridas."""
    ocupadas = {c.columna + k for c in t.celdas if c.fila >= 1 and c.texto.strip()
                for k in range(c.colspan)}
    return t.n_filas >= 3 and any(j not in ocupadas for j in range(t.n_columnas))


def _palabras_y_origen(pagina) -> tuple[list[Palabra], dict[int, int]]:
    """Palabras de la página y ``{id(palabra): índice de su línea}``.

    Una línea sin palabras (el OCR de texto girado a veces solo trae el texto de la línea) entra como
    UNA palabra con la caja de la línea: así su texto no se pierde al repartir celdas.
    """
    palabras: list[Palabra] = []
    origen: dict[int, int] = {}
    for k, ln in enumerate(pagina.lineas):
        ws = [p for p in (ln.palabras or []) if p.texto.strip()]
        if not ws and ln.texto.strip():
            ws = [Palabra(ln.texto.strip(), ln.caja, ln.confianza)]
        for p in ws:
            palabras.append(p)
            origen[id(p)] = k
    return palabras, origen


def tablas_de_pagina(pagina, imagen, sin_campos: bool = False, con_pie: bool = False) -> list[TablaDoc]:
    """Tablas de ``pagina`` (``imagen`` = BGR corregida o ``None``), en orden de lectura.

    ``sin_campos``: el Excel omite los bloques de pares etiqueta/valor, que ya van en su hoja ``Campos``. El Word los
    conserva: no tiene hoja de campos y el texto de la región de la tabla no se emite como párrafo.

    Las de reglas mandan en geometría y bordes; las del nivel 3 que no coinciden con ninguna entran
    tal cual (sin bordes salvo que la imagen los tenga). Las dudosas salen marcadas.

    ``con_pie``: usa las tablas con su pie de totales dentro (``Pagina.tablas_con_pie``, ``tablas.pie``). El Excel lo
    pide para que los totales sean números de la hoja; el Word no: su rejilla parte el rótulo «TOTAL A PAGAR» entre
    columnas y pierde la negrita, y el pie sale mejor como texto alineado a la derecha.
    """
    from legereocr.salidas.estructura_tabla import construir_tablas_afinadas, mascaras_lineas

    palabras, origen = _palabras_y_origen(pagina)
    masks = None
    visuales = []
    fino = False
    if imagen is not None:
        try:
            visuales, fino = construir_tablas_afinadas(
                imagen, palabras, pagina.lineas, [tuple(t.region) for t in getattr(pagina, "tablas", None) or []])
            masks = mascaras_lineas(imagen, palabras, reglas_finas=3 if fino else None)
        except Exception:                                  # opcional: sin reglas, sigue el nivel 3
            masks, visuales = None, []
    fuente = (getattr(pagina, "tablas_con_pie", None) if con_pie else None) or getattr(pagina, "tablas", None) or []
    nivel3 = _sin_repetidas(list(fuente))
    masks_rectas = None
    giros = {tv.giro for tv in visuales if tv.giro}
    if giros:
        try:
            from legereocr.salidas.estructura_tabla import enderezar
            masks_rectas = mascaras_lineas(enderezar(imagen, next(iter(giros)))[0], palabras,
                                           reglas_finas=3 if fino else None)
        except Exception:
            masks_rectas = None
    visuales = _sin_marcos_de_grafico(visuales, pagina)
    tablas = [_desde_visual(tv, origen, masks, masks_rectas) for tv in visuales]
    for t in nivel3:
        for i, td in enumerate(tablas):
            if td.origen == "reglas" and _solape(td.caja, tuple(t.region)) >= _SOLAPE_MISMA_TABLA:
                if (_nivel3_ajusta_mejor(t, td, pagina.lineas)
                        and not any(o is not t and _solape(tuple(o.region), tuple(t.region)) >= _SOLAPE_MISMA_TABLA
                                    for o in nivel3)):      # una región que contiene OTRA tabla es de dos tablas fundidas
                    tablas[i] = _desde_nivel3(t, pagina.lineas, masks)
                    # las demás rejillas de reglas que esa tabla del nivel 3 ya contiene no se repiten
                    tablas = [x for j, x in enumerate(tablas) if j == i or x.origen != "reglas"
                              or _solape(x.caja, tuple(t.region)) < _SOLAPE_MISMA_TABLA]
                elif (t.dudosa and _solape(td.caja, tuple(t.region)) > 0.9
                        and (t.n_filas, t.n_columnas) == (td.n_filas, td.n_columnas)):
                    td.dudosa = True
                break
        else:
            if sin_campos and _es_bloque_de_campos(t, pagina):
                continue                 # son los pares etiqueta/valor de ``Pagina.campos`` (hoja Campos), no una tabla
            if _es_texto_suelto(t) or _es_campos_con_parrafo(t, pagina):
                continue                 # texto corrido partido en columnas vacías: sale como párrafos, con su negrita
            td = _rejilla_desde_texto(t, pagina.lineas) if _columna_hueca(t) else None
            td = td if td is not None else _desde_nivel3(t, pagina.lineas, masks)
            if not con_pie:
                _pie_como_texto(td)
            tablas.append(td)
    tablas.sort(key=lambda t: (t.caja[1], t.caja[0]))
    _quitar_basura_de_trazos(tablas, imagen)
    _medir_fondos(tablas, imagen)                  # antes que la tinta: la negrita se compara dentro de cada clase de fondo
    _medir_tinta(tablas, imagen, pagina.lineas)
    _medir_color_texto(tablas, imagen, pagina.lineas)
    return tablas


# Un marco de gráfico solo cuenta como tal si el layout lo cubre así de la rejilla.
_FRAC_EN_GRAFICO = 0.7


def _sin_marcos_de_grafico(visuales: list, pagina) -> list:
    """Quita las rejillas de reglas que son el marco de un gráfico, no una tabla.

    Una sola columna, dentro de una región que el layout etiqueta como gráfico o figura (``pagina.graficos``) y con el
    texto repartido en dos dimensiones (las etiquetas de los ejes), no es una tabla: en Excel salía como una hoja de
    «2000 1000 500…» y en Word tapaba al gráfico, que así no se recortaba como figura.
    ``LEGERE_TABLAS_GRAFICOS=0`` lo apaga.
    """
    graficos = getattr(pagina, "graficos", None)
    if not graficos or not visuales or (not _entorno.booleano("LEGERE_TABLAS_GRAFICOS", True)):
        return visuales
    from legereocr.tablas.ajuste import texto_en_2d

    salida = []
    for tv in visuales:
        if (tv.n_columnas < 2
                and any(_solape_con(tv.caja, g) >= _FRAC_EN_GRAFICO for g in graficos)
                and texto_en_2d(tv.celdas, pagina.lineas, tv.caja)):
            continue
        salida.append(tv)
    return salida


def _solape_con(caja: tuple, otra: tuple) -> float:
    """Fracción de ``caja`` que cubre ``otra``."""
    ancho = min(caja[2], otra[2]) - max(caja[0], otra[0])
    alto = min(caja[3], otra[3]) - max(caja[1], otra[1])
    area = max(1e-6, (caja[2] - caja[0]) * (caja[3] - caja[1]))
    return max(0.0, ancho) * max(0.0, alto) / area


def _nivel3_ajusta_mejor(t, td, lineas) -> bool:
    """¿La tabla del nivel 3 (``t``) ajusta al OCR claramente mejor que la rejilla de reglas (``td``) que la solapa?

    Pasa cuando el nivel 3 quedó con otra rejilla que las reglas (discrepancia) y las reglas dejaron filas fusionadas
    (``tablas.ajuste``). Con las mismas dimensiones no se toca. ``LEGERE_TABLAS_AJUSTE=0`` lo apaga.
    """
    from legereocr.tablas.consenso import _MARGEN_AJUSTE, ajuste_activo

    if not ajuste_activo() or (t.n_filas, t.n_columnas) == (td.n_filas, td.n_columnas):
        return False
    from legereocr.tablas.ajuste import ajuste

    return ajuste(t.celdas, lineas, tuple(t.region)) - ajuste(td.celdas, lineas, td.caja) >= _MARGEN_AJUSTE


def _quitar_basura_de_trazos(tablas: list[TablaDoc], imagen) -> None:
    """Quita de las celdas las palabras poco firmes que un trazo (firma, rúbrica) hizo leer al OCR.

    Los trazos son los mismos que ``figuras_doc`` convierte en figura dentro de la tabla, así que
    la firma sale como imagen y su texto basura no se cuela en las celdas. El texto firme no se toca.
    """
    if imagen is None or not tablas:
        return
    from legereocr.salidas.figuras_doc import _CONF_TEXTO_FIRME, _frac_en, trazos_en_region

    try:
        todas = [w for t in tablas for c in t.celdas for ln in c.lineas
                 for w in (ln.palabras or [Palabra(ln.texto, ln.caja, ln.confianza)])]
        if not any(w.confianza >= _CONF_TEXTO_FIRME for w in todas):
            return
        trazos = {id(t): trazos_en_region(imagen, todas, t.caja) for t in tablas}
    except Exception:                                      # opcional: sin trazos, las celdas quedan como están
        return
    for t in tablas:
        zonas = trazos[id(t)]
        if not zonas:
            continue
        for c in t.celdas:
            lineas = []
            for ln in c.lineas:
                ws = ln.palabras or [Palabra(ln.texto, ln.caja, ln.confianza)]
                sanas = [w for w in ws if w.confianza >= _CONF_TEXTO_FIRME
                         or not any(_frac_en(w.caja, z) >= 0.5 for z in zonas)]
                if len(sanas) == len(ws):
                    lineas.append(ln)
                elif sanas:
                    lineas.append(_linea_de(sanas))
            if len(lineas) != len(c.lineas) or any(a is not b for a, b in zip(lineas, c.lineas)):
                c.lineas = lineas
                c.texto = " ".join(ln.texto for ln in lineas).strip()


# El tamaño por ancho de tinta solo se acepta dentro de esta banda del alto de la caja de la línea
# (una caja de DBNet es mayor que la tinta, pero no la mitad; fuera de la banda la medida falló).
_BANDA_TAM = (0.35, 1.5)
# Una línea es negrita si su trazo relativo supera esta razón sobre la mediana de la página.
_RAZON_NEGRITA = 1.3


def fondo_oscuro_activo() -> bool:
    """Celdas de fondo oscuro con su relleno, su letra clara y su tamaño medido. Opt-in: ``LEGERE_FONDO_OSCURO=1`` lo
    enciende (la verificación no halló ningún verdadero positivo y sí daño en la única página donde actuó)."""
    import os
    return _entorno.booleano("LEGERE_FONDO_OSCURO", False)


def _tinta_de_linea(gris, ln: Linea):
    """``(tam_px, trazo_relativo, tallo_px)`` de una línea medidos sobre su tinta, o ``None``.

    ``tallo_px``: grosor absoluto del trazo (ver ``_tallo_px``); 0.0 si no se pudo medir."""
    import cv2
    import numpy as np

    from legereocr.salidas.pdf_transcrito import _ancho_milesimas

    alto, ancho = gris.shape[:2]
    x0, y0 = int(max(0, ln.caja[0])), int(max(0, ln.caja[1]))
    x1, y1 = int(min(ancho, ln.caja[2])), int(min(alto, ln.caja[3]))
    texto = ln.texto.strip()
    if x1 - x0 < 8 or y1 - y0 < 6 or len(texto) < 2:
        return None
    recorte = gris[y0:y1, x0:x1]
    if (y1 - y0) > _RAZON_VERTICAL * (x1 - x0):     # renglón girado 90°: se endereza para medir su grosor y su tamaño
        recorte = np.ascontiguousarray(np.rot90(recorte))
    from legereocr.motores.recorte import fondo_oscuro
    oscuro = fondo_oscuro_activo() and fondo_oscuro(recorte)[0]     # letra clara sobre banda oscura
    _, tinta = cv2.threshold(recorte, 0, 255, (cv2.THRESH_BINARY if oscuro else cv2.THRESH_BINARY_INV) + cv2.THRESH_OTSU)
    if not 0.01 < float((tinta > 0).mean()) < 0.6:
        return None
    cols = np.flatnonzero(tinta.any(axis=0))
    filas = np.flatnonzero(tinta.any(axis=1))
    ancho_tinta = float(cols[-1] - cols[0] + 1)
    alto_tinta = float(filas[-1] - filas[0] + 1)
    em = ancho_tinta / max(1.0, _ancho_milesimas(texto, False) / 1000.0)
    h = float(recorte.shape[0])
    em = min(max(em, _BANDA_TAM[0] * h), _BANDA_TAM[1] * h)
    dist = cv2.distanceTransform(tinta, cv2.DIST_L2, 3)
    trazo = float(dist[tinta > 0].mean()) / max(alto_tinta, 1.0)
    return em, trazo, _tallo_px(recorte, oscuro, cols, filas)


def _tallo_px(recorte, oscuro: bool, cols, filas) -> float:
    """Grosor del trazo (px) de un renglón: mediana de la masa de tinta de cada carrera horizontal de la tinta.

    La masa se mide en gris (el borde de un trazo fino de escaneo no es todo o nada; la carrera se extiende un píxel a
    cada lado). Es grosor ABSOLUTO: no depende de si el texto lleva ascendentes o solo dígitos, como sí dependía el
    trazo relativo a la altura de la tinta (que marcaba en negrita las cifras). 0.0 si el recorte no tiene contraste."""
    import numpy as np

    base = recorte.astype(np.float32)
    if oscuro:
        base = 255.0 - base
    papel, tinta = float(np.percentile(base, 90)), float(np.percentile(base, 3))
    if papel - tinta < 20:
        return 0.0
    masa = np.clip((papel - base) / (papel - tinta), 0.0, 1.0)[filas[0]:filas[-1] + 1, cols[0]:cols[-1] + 1]
    marca = np.pad(masa > 0.5, ((0, 0), (1, 1))).astype(np.int8)
    d = np.diff(marca, axis=1)
    fila_i, col_i = np.nonzero(d == 1)
    _, col_f = np.nonzero(d == -1)
    if len(col_i) == 0:
        return 0.0
    acum = np.pad(np.cumsum(masa, axis=1), ((0, 0), (1, 0)))      # acum[:, k] = masa de las columnas < k
    ancho = masa.shape[1]
    lo, hi = np.maximum(col_i - 1, 0), np.minimum(col_f + 1, ancho)
    return float(np.median(acum[fila_i, hi] - acum[fila_i, lo]))


# Renglón con subíndices o superíndices: umbrales en alturas de mayúscula (``h_cap``) del propio renglón.
_IDX_ALTO_MAX = 0.8          # un índice mide a lo sumo esto de la mayúscula
_IDX_ALTO_MIN = 0.3          # y al menos esto (los puntos y comas no cuentan)
_IDX_SUB_BAJA = 0.10         # su base cae por debajo de la línea base en esta fracción (subíndice)
_IDX_SUP_SUBE = 0.25         # su base queda por encima de la línea base en esta fracción (superíndice)
_IDX_CAP_MIN_PX = 8.0        # con letra más chica no hay resolución para medir


def _unir_fragmentos(trozos: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Une los trozos de tinta de un mismo glifo que el umbral partió (un 3 o un 5 con la cintura rota): mismo ancho de
    columna y hueco vertical de pocos píxeles. Sin esto, la mitad de arriba de un 3 parece un índice elevado."""
    alto_max = max(t[3] for t in trozos)
    salida = list(trozos)
    cambio = True
    while cambio:
        cambio = False
        for i in range(len(salida)):
            for j in range(i + 1, len(salida)):
                a, b = salida[i], salida[j]
                solape_x = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                hueco_y = max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3])
                if solape_x >= 0.5 * min(a[2], b[2]) and hueco_y <= 0.12 * alto_max:
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                    salida[i] = (x0, y0, x1 - x0, y1 - y0)
                    del salida[j]
                    cambio = True
                    break
            if cambio:
                break
    return salida


def indices_de_linea(gris, ln: Linea) -> list[tuple[int, int, str]]:
    """Subíndices y superíndices de una línea, medidos de la tinta: ``[(inicio, fin, "sub" | "sup")]`` sobre ``ln.texto``.

    Solo candidatos de cifras (con su signo, como el 3+ de Fe3+): un índice es un trozo MÁS CHICO que la mayúscula del
    renglón y con la base desplazada de la línea base (abajo: subíndice; arriba: superíndice). Los trozos de tinta
    desplazados se emparejan con los candidatos del texto por su posición (el ancho de cada letra, escalado a la tinta).
    Lo dudoso queda sin índice: un índice falso escribe un formato que el original no tiene."""
    import re

    import cv2
    import numpy as np

    texto = ln.texto
    # Un índice va PEGADO a lo que indexa: tras una letra, cifra, «)» o «]» (nunca al inicio, ni tras un espacio o «:»).
    candidatos = [(m.start(), m.end()) for m in re.finditer(r"[+\-−]?\d+(?:[+\-−](?!\d))?", texto)
                  if m.start() > 0 and (texto[m.start() - 1].isalnum() or texto[m.start() - 1] in ")]")]
    if not candidatos or not re.search(r"[^\W\d_]|[+\-−]\d", texto):
        return []
    alto_img, ancho_img = gris.shape[:2]
    x0, y0 = int(max(0, ln.caja[0])), int(max(0, ln.caja[1]))
    x1, y1 = int(min(ancho_img, ln.caja[2])), int(min(alto_img, ln.caja[3]))
    if x1 - x0 < 12 or y1 - y0 < 10:
        return []
    recorte = gris[y0:y1, x0:x1]
    _, tinta = cv2.threshold(recorte, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if not 0.01 < float((tinta > 0).mean()) < 0.6:
        return []
    n, _, st, _ = cv2.connectedComponentsWithStats(tinta, connectivity=8)
    trozos = [(int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])) for i in range(1, n)
              if st[i, 4] >= 4 and not (st[i, 2] >= 0.9 * (x1 - x0) and st[i, 3] <= 3)]
    if len(trozos) < 3:
        return []
    trozos = _unir_fragmentos(trozos)
    # Sin una letra alta de verdad (mayúscula, ascendente) no hay alto de mayúscula ni línea base de fiar.
    fuera = {i for a, b in candidatos for i in range(a, b)}      # las cifras que no son candidatas (p. ej. el 10 de 10-3) son altas
    if not any(ch.isupper() or ch.isdigit() or ch in "bdfhklt/()[]" for i, ch in enumerate(texto) if i not in fuera):
        return []
    alto_max = max(t[3] for t in trozos)
    altos = [t for t in trozos if t[3] >= 0.75 * alto_max]
    h_cap = float(np.median([t[3] for t in altos]))
    if h_cap < _IDX_CAP_MIN_PX:
        return []
    b0 = float(np.median([t[1] + t[3] for t in altos]))
    # apoyan en la línea base las mayúsculas, las ascendentes y las minúsculas: las de fondo coherente con las altas
    apoyadas = [t[1] + t[3] for t in trozos if t[3] >= 0.5 * alto_max and abs(t[1] + t[3] - b0) <= 0.15 * h_cap]
    if len(apoyadas) < 2:
        return []
    base = float(np.median(apoyadas))
    movidos = []
    for t in trozos:
        h = t[3]
        if not _IDX_ALTO_MIN * h_cap <= h <= _IDX_ALTO_MAX * h_cap:
            continue
        fondo = t[1] + h
        if fondo >= base + _IDX_SUB_BAJA * h_cap:
            movidos.append((t, "sub"))
        elif fondo <= base - _IDX_SUP_SUBE * h_cap:
            movidos.append((t, "sup"))
    if not movidos:
        return []
    # racimos: trozos movidos contiguos del mismo lado
    movidos.sort(key=lambda m: m[0][0])
    racimos: list[list] = []
    for m in movidos:
        if racimos and racimos[-1][-1][1] == m[1] and m[0][0] - (racimos[-1][-1][0][0] + racimos[-1][-1][0][2]) < 0.5 * h_cap:
            racimos[-1].append(m)
        else:
            racimos.append([m])
    from legereocr.salidas.pdf_transcrito import _ancho_milesimas

    todo = max(1.0, _ancho_milesimas(texto, False))
    cols = np.flatnonzero(tinta.any(axis=0))
    ini, ancho_t = float(cols[0]), float(cols[-1] - cols[0] + 1)
    centros = [ini + ancho_t * (_ancho_milesimas(texto[:a], False) + _ancho_milesimas(texto[a:b], False) / 2) / todo
               for a, b in candidatos]
    usados: set[int] = set()
    salida = []
    for r in racimos:
        xa, xb = min(m[0][0] for m in r), max(m[0][0] + m[0][2] for m in r)
        cx = (xa + xb) / 2
        orden = sorted((abs(centros[k] - cx), k) for k in range(len(candidatos)) if k not in usados)
        if not orden or orden[0][0] > 1.5 * h_cap:
            continue
        k = orden[0][1]
        a, b = candidatos[k]
        esperado = sum(1 for ch in texto[a:b] if ch.isdigit()) * 0.51 * h_cap
        if not 0.35 * esperado <= (xb - xa) <= 2.4 * esperado + 0.3 * h_cap:
            continue
        usados.add(k)
        salida.append((a, b, r[0][1]))
    return sorted(salida)


def _medir_tinta(tablas: list[TablaDoc], imagen, lineas_pagina=()) -> None:
    """Rellena ``tam_px`` y ``negrita`` de cada celda con texto desde los píxeles."""
    from statistics import median

    celdas = [c for t in tablas for c in t.celdas if c.lineas]
    if imagen is None:
        for c in celdas:
            c.negrita = c.encabezado
        return
    import cv2

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    por_celda: dict[int, tuple[list[float], list[float], list[float]]] = {}
    todos = []
    for c in celdas:
        tams, trazos, tallos = [], [], []
        for ln in c.lineas:
            m = _tinta_de_linea(gris, ln)
            if m is not None:
                tams.append(m[0])
                trazos.append(m[1])
                todos.append(m[1])
                if m[2] > 0:
                    tallos.append(m[2])
        por_celda[id(c)] = (tams, trazos, tallos)
    ref = median(todos) if todos else 0.0
    for c in celdas:
        tams, trazos, _ = por_celda[id(c)]
        if tams:
            c.tam_px = float(median(tams))
        c.negrita = bool(trazos and ref > 0 and median(trazos) >= _RAZON_NEGRITA * ref)
    for t in tablas:
        _unificar_tamanos(t)
    if os.environ.get("LEGERE_NEGRITA_CELDAS", "").strip() != "trazo":
        cuerpo = _razones_del_cuerpo(tablas, gris, lineas_pagina)
        _negrita_por_tallo(celdas, por_celda, cuerpo)
        razones = _razones_tallo(celdas, por_celda)
        for t in tablas:
            _cabecera_de_relleno_entera(t)
            _cabecera_de_relleno_pesada(t, razones)
            _guarda_cuerpo_entero(t, razones, cuerpo)
            _cabecera_con_contraste(t, razones)
            _columna_de_rotulos(t, razones, cuerpo)
            _rotulos_junto_al_valor(t, razones, cuerpo)
    if _entorno.booleano("LEGERE_INDICES_CELDAS", False):      # opt-in: sobre OCR dudoso da falsos (docs/CONFIGURACION.md)
        for c in celdas:
            for ln in c.lineas:
                r = indices_de_linea(gris, ln)
                if r:
                    c.indices[id(ln)] = r


# Una celda es negrita si su grosor de trazo (``tallo / tamaño``) supera esta razón sobre la referencia de la página.
# Medido contra la verdad de los pesos de fuente de PDF nativos con tablas (benchmark/banco_salidas/
# RESULTADOS-wordtablas2-oct24.md): 1.25 sobre el cuerpo impreso, 1.25 sobre la mediana de las celdas si no hay cuerpo.
_RAZON_TALLO = 1.25
_MIN_CELDAS_TALLO = 4
# Con cuerpo impreso fuera de las tablas (>= 8 renglones), ESE es la vara en vez de la mediana de las celdas: una tabla
# toda en trazo grueso o en letra chica no puede ser su propia referencia (si todas sus celdas van en negrita, la mediana
# ya es negrita y ninguna destaca), y un formulario de valores manuscritos o grises, que baja esa mediana, no deja en
# negrita las etiquetas que pesan lo mismo que el cuerpo.
_MIN_RENGLONES_CUERPO = 8


def _cabecera_de_relleno_entera(t: TablaDoc) -> None:
    """Una fila 0 con relleno de color en TODAS sus celdas es una cabecera: si al menos 2 de sus >= 3 celdas con texto
    salieron en negrita, va entera en negrita (una cabecera a medias se ve peor que ninguna). Solo con relleno: sin él,
    propagar a toda la fila metió falsos en el cuerpo (benchmark/banco_salidas/RESULTADOS-wordtablas2-oct24.md)."""
    fila = [c for c in t.celdas if c.fila == 0 and c.lineas and c.texto.strip()]
    if len(fila) >= 3 and all(c.fondo for c in fila) and sum(c.negrita for c in fila) >= 2:
        for c in fila:
            c.negrita = True


# Cabecera de relleno más pesada que su cuerpo: una fila 0 con relleno en TODAS sus celdas que pesa de manera pareja más que el
# cuerpo de su tabla es una cabecera en negrita, aunque el desenfoque de una foto deje cada celda bajo ``_RAZON_TALLO``
# (una cabecera en negrita medida en foto pesa 1.10-1.15 veces su cuerpo; una regular, 1.00 +- 0.03).
_PESO_CABECERA_RELLENO = 1.08
_MIN_CUERPO_RELLENO = 4


def _cabecera_de_relleno_pesada(t: TablaDoc, razones: dict[int, float]) -> None:
    from statistics import median

    fila = [c for c in t.celdas if c.fila == 0 and c.lineas and c.texto.strip()]
    if len(fila) < 3 or not all(c.fondo for c in fila) or any(id(c) not in razones for c in fila):
        return
    cuerpo = [razones[id(c)] for c in t.celdas if c.fila >= 1 and c.lineas and id(c) in razones and not c.fondo]
    if len(cuerpo) < _MIN_CUERPO_RELLENO:
        return
    base = median(cuerpo)
    pesos = [razones[id(c)] / base for c in fila]
    if median(pesos) >= _PESO_CABECERA_RELLENO and sum(p >= 1.04 for p in pesos) >= 0.8 * len(pesos):
        for c in fila:
            c.negrita = True


# Guarda de cuerpo entero: si >= esta fracción de las celdas del CUERPO de una tabla (filas que no son la 0) sale en negrita, lo
# más probable es que la vara esté mal (la tabla va en otra letra, más gruesa que la prosa) y no que la tabla sea negrita.
# Se rehace contra la mediana de su PROPIO cuerpo, salvo que pese >= ``_RAZON_TABLA_NEGRITA`` veces el cuerpo impreso de la
# página: una tabla realmente en negrita pesa 1.40-1.60x (medido contra los pesos de fuente de PDF nativos; las tablas con
# negrita falsa medidas pesaban 1.27 y 1.32; corte a 1.35). Sin cuerpo impreso en la página (< ``_MIN_RENGLONES_CUERPO``) no hay con qué
# compararla: solo se rehace si su fila 0 contrasta con su cuerpo (cabecera en negrita sobre cuerpo normal); una tabla toda
# del mismo grosor se conserva (benchmark/banco_salidas/RESULTADOS-wordtablas2-oct24.md, «Tercera vuelta»).
_FRAC_CUERPO_NEGRITA = 0.6
_RAZON_TABLA_NEGRITA = 1.35
# Cabecera con contraste: fila 0 de >= 3 celdas con texto de la que al menos la mitad salió en negrita. Se completan las celdas
# que quedaron sin medida o que pesan >= ``_CONTRASTE_CABECERA`` veces la mediana del cuerpo de SU tabla; sin cuerpo medido
# no se completa (una tabla de etiqueta/valor con la fila 0 mezclada no es una cabecera).
_FRAC_CABECERA = 0.5
_CONTRASTE_CABECERA = 1.1
_MIN_CELDAS_CABECERA = 3
_MIN_CELDAS_GUARDA = 8       # con menos celdas de cuerpo (un encabezado de varias filas, una tablita) la guarda confundiría la cabecera con el cuerpo


def _razones_tallo(celdas: list, por_celda: dict) -> dict[int, float]:
    """``tallo / tamaño`` de cada celda medida, por ``id(celda)``."""
    from statistics import median

    r: dict[int, float] = {}
    for c in celdas:
        tallos = por_celda[id(c)][2]
        if tallos and c.tam_px > 0:
            r[id(c)] = median(tallos) / c.tam_px
    return r


def _guarda_cuerpo_entero(t: TablaDoc, razones: dict[int, float], cuerpo_pagina: list[float] = ()) -> None:
    """Tabla con casi todo el cuerpo en negrita y sin pesar de verdad más que la prosa: se rehace contra su propio cuerpo."""
    from statistics import median

    cuerpo = [c for c in t.celdas if c.lineas and c.fila >= 1 and id(c) in razones]
    if len(cuerpo) < _MIN_CELDAS_GUARDA or sum(c.negrita for c in cuerpo) < _FRAC_CUERPO_NEGRITA * len(cuerpo):
        return
    propia = median(razones[id(c)] for c in cuerpo)
    if propia <= 0:
        return
    if len(cuerpo_pagina) >= _MIN_RENGLONES_CUERPO:
        if propia >= _RAZON_TABLA_NEGRITA * median(cuerpo_pagina):
            return
    else:
        contraste = [razones[id(c)] for c in t.celdas if c.fila == 0 and c.lineas and razones.get(id(c))]
        if not contraste or median(contraste) < _RAZON_TALLO * propia:
            return
    cabecera = [c for c in t.celdas if c.lineas and c.fila == 0 and id(c) in razones]
    for c in cuerpo + cabecera:               # la tabla entera contra su propia mediana: una cabecera sin contraste tampoco es negrita
        c.negrita = razones[id(c)] >= _RAZON_TALLO * propia


def _cabecera_con_contraste(t: TablaDoc, razones: dict[int, float]) -> None:
    """Una cabecera a medias se ve peor que ninguna: completa la fila 0 si la mitad ya va en negrita (ver arriba)."""
    from statistics import median

    fila = [c for c in t.celdas if c.fila == 0 and c.lineas and c.texto.strip()]
    if len(fila) < _MIN_CELDAS_CABECERA or sum(c.negrita for c in fila) < _FRAC_CABECERA * len(fila):
        return
    cuerpo = [razones[id(c)] for c in t.celdas if c.fila >= 1 and c.lineas and razones.get(id(c))]
    if not cuerpo:
        return
    mediana = median(cuerpo)
    for c in fila:
        if not razones.get(id(c)) or razones[id(c)] >= _CONTRASTE_CABECERA * mediana:
            c.negrita = True


# Columna de rótulos: la columna 0 pesa >= ``_CONTRASTE_COLUMNA`` veces el resto del cuerpo de su tabla y casi todas sus
# celdas contrastan (>= ``_PISO_COLUMNA``): son rótulos en negrita aunque la vara de la página (una prosa gruesa) no los alcance.
# Medido sin añadir un solo falso en cuatro conjuntos (benchmark/banco_salidas/RESULTADOS-wordtablas2-oct24.md, «Cuarta vuelta»).
_CONTRASTE_COLUMNA = 1.35
_PISO_COLUMNA = 1.15
_FRAC_COLUMNA = 0.8
_MIN_CELDAS_COLUMNA = 4
# Con prosa en la página, los rótulos tienen que pesar al menos esto de ella: en un formulario de valores finos (tecleados en
# serif, manuscritos) las etiquetas pesan el 0.6x de la prosa y contrastan con los valores sin ser negrita; los rótulos reales
# medidos pesan >= 1.0x.
_PISO_PROSA_COLUMNA = 0.85


def _columna_de_rotulos(t: TablaDoc, razones: dict[int, float], cuerpo_pagina: list[float] = ()) -> None:
    """Rótulos de la primera columna: contraste contra el resto del cuerpo de la MISMA tabla (ver arriba)."""
    from statistics import median

    col = [c for c in t.celdas if c.columna == 0 and c.lineas and id(c) in razones]
    resto = [razones[id(c)] for c in t.celdas if c.columna != 0 and c.fila >= 1 and c.lineas and id(c) in razones]
    if len(col) < _MIN_CELDAS_COLUMNA or len(resto) < _MIN_CELDAS_TALLO:
        return
    base = median(resto)
    pesa = median(razones[id(c)] for c in col)
    if base <= 0 or pesa < _CONTRASTE_COLUMNA * base:
        return
    if len(cuerpo_pagina) >= _MIN_RENGLONES_CUERPO and pesa < _PISO_PROSA_COLUMNA * median(cuerpo_pagina):
        return
    if sum(razones[id(c)] >= _PISO_COLUMNA * base for c in col) >= _FRAC_COLUMNA * len(col):
        for c in col:
            c.negrita = True


# Rótulos junto a su valor: la columna 0 no contrasta lo bastante con la tabla entera (en una foto el desenfoque acerca el
# peso de la negrita al del cuerpo), pero casi cada rótulo pesa más que el valor de SU renglón. Pide >= 3 pares, casi todos
# más pesados y el mismo piso de prosa de arriba (los valores finos de un formulario no hacen negrita a su etiqueta).
_PESO_ROTULO_PAR = 1.15
_FRAC_ROTULO_PAR = 0.8
_MIN_PARES_ROTULO = 3


def _rotulos_junto_al_valor(t: TablaDoc, razones: dict[int, float], cuerpo_pagina: list[float] = ()) -> None:
    from statistics import median

    pares = []                                       # (rótulo, razón del rótulo / razón del valor de su renglón)
    for c in t.celdas:
        if c.columna != 0 or not c.lineas or id(c) not in razones or not c.texto.strip():
            continue
        valor = next((v for v in t.celdas if v.fila == c.fila and v.columna == 1 and v.lineas and id(v) in razones), None)
        if valor is not None and razones[id(valor)] > 0:
            pares.append((c, razones[id(c)] / razones[id(valor)]))
    if len(pares) < _MIN_PARES_ROTULO:
        return
    if sum(r >= _PESO_ROTULO_PAR for _c, r in pares) < _FRAC_ROTULO_PAR * len(pares) or median(r for _c, r in pares) < 1.17:
        return
    if len(cuerpo_pagina) >= _MIN_RENGLONES_CUERPO and             median(razones[id(c)] for c, _r in pares) < _PISO_PROSA_COLUMNA * median(cuerpo_pagina):
        return
    for c, _r in pares:                              # una columna de rótulos va junta: el desenfoque de una celda no la parte
        c.negrita = True


def _razones_del_cuerpo(tablas: list[TablaDoc], gris, lineas_pagina) -> list[float]:
    """``tallo / tamaño`` de las líneas de la página que NO están en una tabla (el cuerpo impreso): otra referencia de la
    página, que no depende de que los valores de las celdas sean de trazo fino (manuscrito, gris) como en un formulario."""
    razones = []
    for ln in lineas_pagina or ():
        cx, cy = (ln.caja[0] + ln.caja[2]) / 2, (ln.caja[1] + ln.caja[3]) / 2
        if any(t.caja[0] <= cx <= t.caja[2] and t.caja[1] <= cy <= t.caja[3] for t in tablas):
            continue
        m = _tinta_de_linea(gris, ln)
        if m is not None and m[2] > 0 and m[0] > 0:
            razones.append(m[2] / m[0])
    return razones


def _negrita_por_tallo(celdas: list, por_celda: dict, cuerpo: list[float] = ()) -> None:
    """Negrita de las celdas por el grosor ABSOLUTO del trazo frente al de la misma página.

    ``tallo / tam`` de cada celda se compara con una referencia de la página, no con un umbral absoluto: la tinta de un
    escaneo engorda con el JPEG y el binarizado, y engorda igual el cuerpo de la página. La referencia es la mediana de
    las celdas o, si la página tiene cuerpo impreso fuera de las tablas, el grosor de ese cuerpo. Con menos de
    ``_MIN_CELDAS_TALLO`` celdas medidas no hay referencia y queda la medida anterior (trazo relativo a la altura)."""
    from statistics import median

    razones: dict[int, float] = {}
    for c in celdas:
        tallos = por_celda[id(c)][2]
        if tallos and c.tam_px > 0:
            razones[id(c)] = median(tallos) / c.tam_px
    if len(razones) < _MIN_CELDAS_TALLO:
        return
    ref = median(razones.values())
    if ref <= 0:
        return
    if len(cuerpo) >= _MIN_RENGLONES_CUERPO:
        ref = median(cuerpo)
    for c in celdas:
        if id(c) in razones:
            c.negrita = razones[id(c)] >= _RAZON_TALLO * ref


# Relleno de celda: diferencia mínima con el papel (gris, o croma) y luminosidad máxima (un fondo oscuro con texto
# claro no se reproduce: el texto del Word es negro).
_FONDO_DIF_GRIS = 18
_FONDO_DIF_CROMA = 20
_FONDO_GRIS_MIN = 150
_FONDO_MARGEN_PX = 3


def _color_dominante(parche):
    """Color BGR dominante de ``parche``: mediana de los píxeles cercanos al gris más frecuente (el texto, minoría, no pesa)."""
    import numpy as np
    import cv2

    gris = cv2.cvtColor(parche, cv2.COLOR_BGR2GRAY).ravel()
    modo = int(np.bincount(gris >> 3, minlength=32).argmax()) * 8 + 4
    cerca = np.abs(gris.astype(int) - modo) <= 10
    pix = parche.reshape(-1, 3)[cerca]
    return np.median(pix, axis=0) if len(pix) else None


# Con la tabla ya medida, el papel de REFERENCIA es el de sus propias celdas sin relleno (la luz de una foto cambia del
# papel de la página al de la tabla) y el margen baja a esto; y una fila donde la mayoría de las celdas lleva el mismo
# relleno lo lleva entera (una franja de lado a lado no se queda a medias por la luz de una celda).
_FONDO_DIF_GRIS_LOCAL = 10
_FONDO_DIF_CROMA_LOCAL = 12
_FONDO_FRANJA_MIN = 0.5            # fracción de las celdas de la fila que ya tienen relleno
_FONDO_FRANJA_TOL = 14             # distancia máxima (por canal) de las demás al relleno de la franja


def _hex_bgr(col) -> str:
    return "%02X%02X%02X" % (int(col[2]), int(col[1]), int(col[0]))


def _medir_color_texto(tablas: list[TablaDoc], imagen, lineas_pagina) -> None:
    """``color_texto`` de las celdas cuya letra es de color (un encabezado azul): el color que
    ``tipografia.colorear`` mide en las palabras de la celda, si TODAS las que mide lo comparten. El color se mide con
    la referencia neutra de la pagina entera. Las celdas de letra clara sobre fondo oscuro no se tocan."""
    from types import SimpleNamespace

    from legereocr.salidas import tipografia as tp

    if imagen is None or imagen.ndim != 3 or not tablas or not tp.activa():
        return
    frags = []
    for ln in lineas_pagina:
        pal = [(p.texto, tuple(p.caja)) for p in (ln.palabras or [])]
        alto = ln.caja[3] - ln.caja[1]
        if pal and alto > 0:
            frags.append(SimpleNamespace(palabras=pal, em=float(alto) * 0.8, base=float(ln.caja[3]), mono=False,
                                         negrita=[], cursiva=[], color=[]))
    if len(frags) < 3:
        return
    try:
        tp.colorear(frags, tp.Medidor(imagen, None, tam_ref=float(max(f.em for f in frags))))
    except Exception:
        return
    def clave(texto, caja):
        return (texto, *(int(round(v)) for v in caja))

    colores = {clave(txt, b): f.color[k] for f in frags for k, (txt, b) in enumerate(f.palabras)}
    for t in tablas:
        for c in t.celdas:
            if c.color_texto:
                continue
            cols = []
            for ln in c.lineas:
                for p in ln.palabras or []:
                    if tp._letras(p.texto) >= tp.MIN_LETRAS:
                        cols.append(colores.get(clave(p.texto, p.caja), False))
            if cols and None not in cols and False not in cols and len(set(cols)) == 1:
                c.color_texto = "%02X%02X%02X" % cols[0]


def _medir_fondos(tablas: list[TablaDoc], imagen) -> None:
    """Rellena ``fondo`` de las celdas cuyo fondo difiere del papel de la página (filas sombreadas)."""
    if imagen is None or imagen.ndim != 3 or not tablas:
        return
    import numpy as np

    papel = _color_dominante(imagen[::4, ::4])
    if papel is None:
        return
    pesos = [0.114, 0.587, 0.299]
    gp = float(papel @ pesos)
    cp = float(papel.max() - papel.min())
    alto, ancho = imagen.shape[:2]
    for t in tablas:
        medidas: list = []                        # (celda, color BGR, parche)
        for c in t.celdas:
            x0, y0, x1, y1 = (int(v) for v in c.caja)
            x0, y0 = max(0, x0 + _FONDO_MARGEN_PX), max(0, y0 + _FONDO_MARGEN_PX)
            x1, y1 = min(ancho, x1 - _FONDO_MARGEN_PX), min(alto, y1 - _FONDO_MARGEN_PX)
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            parche = np.ascontiguousarray(imagen[y0:y1, x0:x1])
            col = _color_dominante(parche)
            if col is not None:
                medidas.append((c, col, parche))
        sin = [col for _c, col, _p in medidas
               if float(col @ pesos) >= _FONDO_GRIS_MIN and abs(float(col @ pesos) - gp) < _FONDO_DIF_GRIS
               and abs(float(col.max() - col.min()) - cp) < _FONDO_DIF_CROMA]
        if len(sin) >= 3:                         # papel local: el de las celdas que el criterio de página deja sin relleno
            ref = np.median(np.array(sin), axis=0)
            gref, cref = float(ref @ pesos), float(ref.max() - ref.min())
            dif_g, dif_c = _FONDO_DIF_GRIS_LOCAL, _FONDO_DIF_CROMA_LOCAL
        else:
            gref, cref, dif_g, dif_c = gp, cp, _FONDO_DIF_GRIS, _FONDO_DIF_CROMA
        colores: dict[int, object] = {}
        for c, col, parche in medidas:
            g, cr = float(col @ pesos), float(col.max() - col.min())
            if g >= _FONDO_GRIS_MIN and (abs(g - gref) >= dif_g or abs(cr - cref) >= dif_c):
                c.fondo = _hex_bgr(col)
                colores[id(c)] = col
            elif g < _FONDO_GRIS_MIN and fondo_oscuro_activo() and c.texto.strip():
                letra = _color_de_letra_clara(parche, g)
                if letra is not None:          # fondo oscuro SOLO con letra clara medida: si no, queda sin relleno
                    c.fondo = _hex_bgr(col)
                    c.color_texto = _hex_bgr(letra)
        _franjas_de_fondo(medidas, colores)


def _franjas_de_fondo(medidas: list, colores: dict) -> None:
    """Una fila con relleno en la mitad o más de sus celdas (y en >= 2) lo lleva entera: las celdas que quedaron sin él
    pero cuyo color está cerca del de la franja lo toman (la luz de una foto las dejó bajo el umbral)."""
    import numpy as np

    filas: dict[int, list] = {}
    for c, col, _p in medidas:
        filas.setdefault(c.fila, []).append((c, col))
    for celdas in filas.values():
        con = [col for c, col in celdas if id(c) in colores]
        if len(con) < 2 or len(con) < _FONDO_FRANJA_MIN * len(celdas) or len(con) == len(celdas):
            continue
        franja = np.median(np.array(con), axis=0)
        if any(float(np.abs(col - franja).max()) > _FONDO_FRANJA_TOL for col in con):
            continue                              # la fila mezcla colores: no es una franja
        for c, col in celdas:
            if id(c) not in colores and not c.fondo and float(np.abs(col - franja).max()) <= _FONDO_FRANJA_TOL:
                c.fondo = _hex_bgr(franja)


def _color_de_letra_clara(parche, g_fondo: float):
    """Color BGR de la letra clara de una celda de fondo oscuro: mediana de los píxeles claramente más claros que el
    fondo (minoría: la letra), o ``None`` si no hay letra clara (la celda es otra cosa: foto, sombra)."""
    import numpy as np
    import cv2

    gris = cv2.cvtColor(parche, cv2.COLOR_BGR2GRAY)
    claros = gris.astype(float) > g_fondo + 70
    fraccion = float(claros.mean())
    if not 0.01 < fraccion < 0.45:
        return None
    pix = parche[claros]
    # la letra es el extremo más claro: se promedia el cuartil superior para no mezclar el antialias con el fondo
    lum = pix @ np.array([0.114, 0.587, 0.299])
    top = pix[lum >= np.percentile(lum, 75)]
    letra = np.median(top, axis=0)
    return letra if float(letra @ [0.114, 0.587, 0.299]) >= 170 else None


# Texto con menos letras que esto no da una medida de tamaño fiable (un «1» mide lo que su caja).
_MIN_CARACTERES_TAM = 4
# Un tamaño a menos de esta fracción del de referencia de la tabla es el MISMO tamaño (ruido).
_TOL_TAM = 0.2


def _unificar_tamanos(t: TablaDoc) -> None:
    """Una tabla real usa 1-3 tamaños: lo que no se mide bien o varía poco toma el de referencia."""
    from statistics import median

    fiables = [c.tam_px for c in t.celdas
               if c.tam_px > 0 and len(c.texto.strip()) >= _MIN_CARACTERES_TAM]
    if not fiables:
        return
    ref = float(median(fiables))
    for c in t.celdas:
        if not c.lineas:
            continue
        if (c.tam_px <= 0 or len(c.texto.strip()) < _MIN_CARACTERES_TAM
                or abs(c.tam_px / ref - 1.0) < _TOL_TAM):
            c.tam_px = ref
