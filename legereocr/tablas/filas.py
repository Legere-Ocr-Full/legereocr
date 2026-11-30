"""Partir las filas fusionadas de una rejilla de SLANet (geometría pura, sin dominio).

Un modelo de estructura a veces mete en una sola fila varios renglones que en realidad son filas distintas (un ticket:
«1 REAL GANACHE 1 EGG TART | 16,500 13,000»). La señal está en el OCR ya hecho: si en una fila TODAS las celdas con
texto llevan k >= 2 líneas del OCR y esas líneas están alineadas en altura de una columna a otra, la fila son k filas.
Un párrafo que se envuelve en una celda mientras las vecinas llevan una sola línea NO cumple y se deja como está.
``LEGERE_TABLAS_PARTIR_FILAS=0`` lo apaga.
"""

from __future__ import annotations
from .. import _entorno

import os
from dataclasses import replace

from .ajuste import _grupos_de_altura, _misma_altura


def activo() -> bool:
    return _entorno.booleano("LEGERE_TABLAS_PARTIR_FILAS", True)


def _bandas(palabras) -> list[tuple[tuple, list]]:
    """Palabras de una celda → ``[(caja_de_la_banda, palabras)]`` de arriba abajo (una banda por altura de línea)."""
    lineas: dict[int, list] = {}
    for p in palabras:
        lineas.setdefault(p.linea_idx, []).append(p)
    grupo_de_linea = list(lineas.values())
    cajas = [(min(p.caja[0] for p in g), min(p.caja[1] for p in g),
              max(p.caja[2] for p in g), max(p.caja[3] for p in g)) for g in grupo_de_linea]
    salida = []
    for g in _grupos_de_altura(cajas):
        ws = [p for i in g for p in grupo_de_linea[i]]
        caja = (min(cajas[i][0] for i in g), min(cajas[i][1] for i in g),
                max(cajas[i][2] for i in g), max(cajas[i][3] for i in g))
        salida.append((caja, sorted(ws, key=lambda p: (p.linea_idx, p.caja[0]))))
    return salida


# Una línea que llena casi todo el ancho de su celda y tiene otra debajo es un renglón de un párrafo envuelto: no hay
# nada que partir (medido en OmniDocBench: tablas de preguntas y respuestas con las dos columnas envueltas).
_LLENA_CELDA = 0.7


def _solo_numeros(bandas: list) -> bool:
    """Todos los renglones de la celda son cifras: una columna de montos alineada a la derecha llena su celda sin ser
    un párrafo envuelto (el pie «Subtotal / IVA / Total» de una factura quedaba en una sola fila)."""
    from .aritmetica import numero_de

    textos = [_texto_de_banda(b) for b in bandas]
    return all(t and numero_de(t) is not None for t in textos)


def _hay_envuelto(bandas_por_celda: list[list], anchos_celda: list[float]) -> bool:
    for bs, ancho in zip(bandas_por_celda, anchos_celda):
        if len(bs) >= 2 and not _solo_numeros(bs) and ancho > 0 and any((c[2] - c[0]) / ancho >= _LLENA_CELDA for c, _ in bs[:-1]):
            return True
    return False


# Un renglón que es casi todo símbolos («∼h», «= 0») es el acento o el subíndice suelto de una fórmula, no una fila.
_ALNUM_MIN = 0.6


def _hay_simbolos(bandas_por_celda: list[list]) -> bool:
    for bs in bandas_por_celda:
        for _, ws in bs:
            texto = "".join(p.texto for p in ws if p.texto.strip())
            if texto and sum(ch.isalnum() for ch in texto) < _ALNUM_MIN * len(texto):
                return True
    return False


def _texto_de_banda(banda) -> str:
    return " ".join(p.texto.strip() for p in banda[1] if p.texto.strip())


def _hay_codigo_partido(bandas_por_celda: list[list]) -> bool:
    """Un renglón que termina en «.» o «-» (con algún dígito) y el siguiente empieza por un dígito: un código que se
    envolvió en su celda («...008.» / «02»), no dos filas."""
    for bs in bandas_por_celda:
        for a, b in zip(bs, bs[1:]):
            ta, tb = _texto_de_banda(a), _texto_de_banda(b)
            if ta and tb and ta[-1] in ".-" and any(ch.isdigit() for ch in ta) and tb[0].isdigit():
                return True
    return False


def _k_comun(bandas_por_celda: list[list], anchos_celda: list[float]) -> int:
    """k >= 2 si todas las celdas con texto tienen k bandas y la banda i de una cae a la altura de la i de otra."""
    if (_hay_envuelto(bandas_por_celda, anchos_celda) or _hay_simbolos(bandas_por_celda)
            or _hay_codigo_partido(bandas_por_celda)):
        return 1
    con_texto = [b for b in bandas_por_celda if b]
    if len(con_texto) < 2:
        return 1
    k = len(con_texto[0])
    if k < 2 or any(len(b) != k for b in con_texto):
        return 1
    for i in range(k):
        if not all(_misma_altura(b[i][0], con_texto[0][i][0]) for b in con_texto[1:]):
            return 1
    return k


def partir_filas(celdas, cajas, por_celda, n_filas: int):
    """``(celdas, cajas, por_celda, n_filas)`` con las filas fusionadas partidas (sin cambio si no hay)."""
    if n_filas < 1 or not celdas:
        return celdas, cajas, por_celda, n_filas
    en_fila: dict[int, list[int]] = {}
    tocadas_por_span: set[int] = set()
    for i, c in enumerate(celdas):
        en_fila.setdefault(c.fila, []).append(i)
        if c.rowspan > 1:
            tocadas_por_span.update(range(c.fila, c.fila + c.rowspan))
    k_de_fila: dict[int, int] = {}
    bandas_de: dict[int, list] = {}
    for f, idx in en_fila.items():
        if f in tocadas_por_span:
            continue
        bs = [_bandas(por_celda[i]) if por_celda[i] else [] for i in idx]
        k = _k_comun(bs, [cajas[i][2] - cajas[i][0] for i in idx])
        if k >= 2:
            k_de_fila[f] = k
            bandas_de.update({i: b for i, b in zip(idx, bs)})
    if not k_de_fila:
        return celdas, cajas, por_celda, n_filas
    nuevas, nuevas_cajas, nuevo_por = [], [], []
    desplazo = 0
    for f in range(n_filas):
        k = k_de_fila.get(f, 1)
        for i in en_fila.get(f, []):
            c, caja = celdas[i], cajas[i]
            if k == 1:
                nuevas.append(replace(c, fila=c.fila + desplazo))
                nuevas_cajas.append(caja)
                nuevo_por.append(por_celda[i])
                continue
            bs = bandas_de.get(i) or []
            for j in range(k):
                y0 = caja[1] if j == 0 else (bs[j - 1][0][3] + bs[j][0][1]) / 2.0 if bs else caja[1]
                y1 = caja[3] if j == k - 1 else (bs[j][0][3] + bs[j + 1][0][1]) / 2.0 if bs else caja[3]
                nuevas.append(replace(c, fila=c.fila + desplazo + j, es_encabezado=c.es_encabezado and j == 0,
                                      caja=c.caja))
                nuevas_cajas.append((caja[0], y0, caja[2], y1))
                nuevo_por.append(bs[j][1] if bs else [])
        desplazo += k - 1
    return nuevas, nuevas_cajas, nuevo_por, n_filas + desplazo
