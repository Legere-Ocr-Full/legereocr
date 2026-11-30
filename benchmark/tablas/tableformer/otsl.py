"""OTSL (la secuencia de etiquetas de TableFormer) -> ``RejillaTabla`` de Legere. Solo numpy/stdlib (sin torch).

Etiquetas: ``fcel`` celda con contenido, ``ecel`` vacía, ``ched``/``rhed``/``srow`` encabezado de columna / de fila /
fila de sección, ``lcel`` continúa la celda de la izquierda, ``ucel`` la de arriba, ``xcel`` ambas, ``nl`` fin de fila.
Las cajas del modelo se emparejan con las etiquetas de inicio igual que lo hace docling-ibm-models
(``tf_cell_matcher._build_table_cells``): una caja por etiqueta de ``fcel ecel xcel ched rhed srow``, en orden de lectura.
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from legereocr.tablas.estructura import CeldaEstructura, RejillaTabla  # noqa: E402

INICIO = ("fcel", "ecel", "ched", "rhed", "srow")
CON_CAJA = ("fcel", "ecel", "xcel", "ched", "rhed", "srow")
CONF_FIJA = 0.95


def filas_otsl(otsl: list[str]) -> list[list[str]]:
    filas, actual = [], []
    for t in otsl:
        if t == "nl":
            filas.append(actual)
            actual = []
        elif t not in ("<pad>", "<unk>", "<start>", "<end>"):
            actual.append(t)
    if actual:
        filas.append(actual)
    ancho = max((len(f) for f in filas), default=0)
    return [f + ["lcel"] * (ancho - len(f)) for f in filas]


def a_rejilla(otsl: list[str], cajas: list[list[float]] | None, ancho: float, alto: float,
              *, escala: tuple[float, float] = (1.0, 1.0), origen: tuple[float, float] = (0.0, 0.0)) -> RejillaTabla:
    """``cajas``: xyxy normalizadas a la imagen de ``ancho`` x ``alto`` px; ``escala`` y ``origen`` las llevan al recorte."""
    filas = filas_otsl(otsl)
    nf, nc = len(filas), (len(filas[0]) if filas else 0)
    dueno: dict[tuple[int, int], tuple[int, int]] = {}
    caja_de: dict[tuple[int, int], tuple] = {}
    k = 0
    for r, fila in enumerate(filas):
        for c, t in enumerate(fila):
            if t in CON_CAJA:
                b = cajas[k] if cajas and k < len(cajas) else None
                k += 1
                if t != "xcel":
                    caja_de[(r, c)] = b
            if t in INICIO:
                dueno[(r, c)] = (r, c)
            elif t == "lcel" and c > 0 and (r, c - 1) in dueno:
                dueno[(r, c)] = dueno[(r, c - 1)]
            elif t == "ucel" and r > 0 and (r - 1, c) in dueno:
                dueno[(r, c)] = dueno[(r - 1, c)]
            elif t == "xcel" and c > 0 and (r, c - 1) in dueno:
                dueno[(r, c)] = dueno[(r, c - 1)]
            else:                                   # lcel/ucel/xcel sin dueño: celda propia
                dueno[(r, c)] = (r, c)
    ext: dict[tuple[int, int], list[int]] = {}
    for (r, c), d in dueno.items():
        e = ext.setdefault(d, [d[0], d[1]])
        e[0], e[1] = max(e[0], r), max(e[1], c)
    thead = {r for r, fila in enumerate(filas) if "ched" in fila}
    celdas = []
    for (r, c), d in sorted(dueno.items()):
        if d != (r, c):
            continue
        b = caja_de.get((r, c))
        if b is None:
            caja = (0.0, 0.0, 0.0, 0.0)
        else:
            x0, y0, x1, y1 = b
            caja = ((x0 * ancho) * escala[0] - origen[0], (y0 * alto) * escala[1] - origen[1],
                    (x1 * ancho) * escala[0] - origen[0], (y1 * alto) * escala[1] - origen[1])
        celdas.append(CeldaEstructura(fila=r, columna=c, rowspan=ext[d][0] - r + 1, colspan=ext[d][1] - c + 1,
                                      caja=caja, confianza=CONF_FIJA, es_encabezado=r in thead))
    return RejillaTabla(nf, nc, celdas, CONF_FIJA, list(otsl))
