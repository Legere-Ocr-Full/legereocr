"""Utilidades comunes de las corridas de tablas de los rivales (mismo protocolo que ``medir_paddle.py``).

Las muestras son las de ``benchmark/tablas/externos/preparar.py`` (``<muestras>/<banco>/gt.jsonl`` + PNG). Se toman
las primeras 60 de la partición ``prueba`` de cada banco (las mismas que midieron Legere y Paddle). Preprocesado:
x2 si el lado mayor mide menos de 1100 px y margen de fondo (el mismo de ``medir_paddle.py``).
Este módulo solo usa numpy y cv2 para poder importarse desde el venv de cada rival.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

BANCOS = ["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"]
N_POR_BANCO = 60


def carpeta_muestras(arg: str | None) -> Path:
    v = arg or os.environ.get("LEGERE_MUESTRAS")
    if not v:
        sys.exit("Falta --muestras o la variable LEGERE_MUESTRAS (carpeta con <banco>/gt.jsonl).")
    return Path(v)


def items(muestras: Path, banco: str, n: int = N_POR_BANCO) -> list[dict]:
    filas = [json.loads(x) for x in (muestras / banco / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return [i for i in filas if i["particion"] == "prueba"][:n]


def cargar_imagen(muestras: Path, banco: str, id_: str):
    import cv2
    import numpy as np
    return cv2.imdecode(np.fromfile(str(muestras / banco / (id_ + ".png")), np.uint8), cv2.IMREAD_COLOR)


def margen(img, frac: float = 0.08):
    import cv2
    import numpy as np
    h, w = img.shape[:2]
    p = max(24, int(frac * max(h, w)))
    borde = img[[0, -1], :, :].reshape(-1, 3)
    fondo = [int(v) for v in np.median(borde, axis=0)]
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=fondo)


def preparar(img, escala: str = "auto"):
    import cv2
    factor = (2.0 if max(img.shape[:2]) < 1100 else 1.0) if escala == "auto" else float(escala)
    if factor != 1.0:
        img = cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    return margen(img)


def hechos(salida: Path) -> set:
    h = set()
    if salida.exists():
        for linea in salida.read_text(encoding="utf-8").splitlines():
            r = json.loads(linea)
            h.add((r["banco"], r["id"]))
    return h


def celdas_a_html(celdas: list[tuple[int, int, int, int, str]], filas: int = 0, columnas: int = 0) -> str:
    """(fila, columna, filas_que_ocupa, columnas_que_ocupa, texto) -> ``<table>`` con rowspan/colspan.

    Con ``filas`` y ``columnas`` (la rejilla que predijo el modelo) las posiciones que ninguna celda cubre salen como
    ``<td></td>`` vacías, igual que la rejilla de ``TableData`` de Docling al exportar a HTML.
    """
    import html as _h
    celdas = list(celdas)
    if filas and columnas:
        cubierto = {(f + i, c + j) for f, c, rs, cs, _ in celdas for i in range(max(rs, 1)) for j in range(max(cs, 1))}
        celdas += [(f, c, 1, 1, "") for f in range(filas) for c in range(columnas) if (f, c) not in cubierto]
    por_fila: dict[int, list] = {}
    for f, c, rs, cs, t in celdas:
        por_fila.setdefault(f, []).append((c, rs, cs, t))
    out = ["<table><tbody>"]
    for f in range(0, (max(por_fila) + 1) if por_fila else 0):
        out.append("<tr>")
        for c, rs, cs, t in sorted(por_fila.get(f, [])):
            at = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            out.append(f"<td{at}>{_h.escape(t or '')}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)
