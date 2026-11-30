"""TEDS y TEDS-struct (Zhong et al., ECCV 2020, PubTabNet) sin dependencias externas.

Implementación propia de la métrica oficial
(https://github.com/ibm-aur-nlp/PubTabNet/blob/master/src/metric.py):

* árbol ``table > tbody > tr > td`` (el oficial también ignora ``thead`` /
  ``tbody`` al comparar: solo cuentan las filas y celdas);
* coste de insertar/borrar un nodo = 1; renombrar un ``td`` = 1 si cambian
  ``colspan``/``rowspan`` y, si no, la distancia de Levenshtein normalizada de
  su contenido (en TEDS-struct, 0); renombrar entre etiquetas distintas = 1;
* ``TEDS = 1 - distancia / max(nodos_pred, nodos_gt)``.

La distancia de edición de árboles ordenados es Zhang-Shasha (``O(n^2 m^2)``
en el peor caso; las tablas del benchmark son de decenas a pocos cientos de
nodos). Se pasa el texto sin etiquetas de formato (``<b>``, ``<i>``…): el
oficial las trata como caracteres del contenido; aquí se descartan en ambos
lados, lo que no favorece a ninguno.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

from rapidfuzz.distance import Levenshtein


class Nodo:
    __slots__ = ("etiqueta", "colspan", "rowspan", "contenido", "hijos")

    def __init__(self, etiqueta: str, colspan: int = 1, rowspan: int = 1):
        self.etiqueta = etiqueta
        self.colspan = colspan
        self.rowspan = rowspan
        self.contenido = ""
        self.hijos: list[Nodo] = []


class _Analizador(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tabla = Nodo("table")
        self._cuerpo = Nodo("tbody")
        self.tabla.hijos.append(self._cuerpo)
        self._fila: Nodo | None = None
        self._celda: Nodo | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._fila = Nodo("tr")
            self._cuerpo.hijos.append(self._fila)
        elif tag in ("td", "th"):
            if self._fila is None:
                self._fila = Nodo("tr")
                self._cuerpo.hijos.append(self._fila)
            d = dict(attrs)
            self._celda = Nodo("td", _entero(d.get("colspan")),
                               _entero(d.get("rowspan")))
            self._fila.hijos.append(self._celda)

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self._celda = None
        elif tag == "tr":
            self._fila = None

    def handle_data(self, data):
        if self._celda is not None:
            self._celda.contenido += data


def _entero(valor) -> int:
    try:
        return max(1, int(valor))
    except (TypeError, ValueError):
        return 1


def analizar_html(html: str) -> Nodo:
    p = _Analizador()
    p.feed(html)
    for fila in p._cuerpo.hijos:
        for celda in fila.hijos:
            celda.contenido = re.sub(r"\s+", " ", celda.contenido).strip()
    return p.tabla


def _lista_posorden(raiz: Nodo):
    """Zhang-Shasha: nodos en posorden, hoja más a la izquierda y claves."""
    nodos: list[Nodo] = []
    izq: list[int] = []

    def visitar(n: Nodo) -> int:
        primera = None
        for h in n.hijos:
            v = visitar(h)
            if primera is None:
                primera = v
        nodos.append(n)
        i = len(nodos) - 1
        izq.append(i if primera is None else primera)
        return izq[i]

    visitar(raiz)
    claves = []
    vistos: set[int] = set()
    for i in range(len(nodos) - 1, -1, -1):
        if izq[i] not in vistos:
            vistos.add(izq[i])
            claves.append(i)
    return nodos, izq, sorted(claves)


def _coste_renombrar(a: Nodo, b: Nodo, solo_estructura: bool) -> float:
    if a.etiqueta != b.etiqueta:
        return 1.0
    if a.etiqueta == "td":
        if a.colspan != b.colspan or a.rowspan != b.rowspan:
            return 1.0
        if not solo_estructura:
            return Levenshtein.normalized_distance(a.contenido, b.contenido)
    return 0.0


def _distancia(a: Nodo, b: Nodo, solo_estructura: bool) -> float:
    na, la, ka = _lista_posorden(a)
    nb, lb, kb = _lista_posorden(b)
    td = [[0.0] * len(nb) for _ in na]

    for i in ka:
        for j in kb:
            m, n = i - la[i] + 2, j - lb[j] + 2
            fd = [[0.0] * n for _ in range(m)]
            oi, oj = la[i] - 1, lb[j] - 1
            for x in range(1, m):
                fd[x][0] = fd[x - 1][0] + 1.0
            for y in range(1, n):
                fd[0][y] = fd[0][y - 1] + 1.0
            for x in range(1, m):
                for y in range(1, n):
                    ix, jy = x + oi, y + oj
                    if la[ix] == la[i] and lb[jy] == lb[j]:
                        fd[x][y] = min(
                            fd[x - 1][y] + 1.0, fd[x][y - 1] + 1.0,
                            fd[x - 1][y - 1] + _coste_renombrar(
                                na[ix], nb[jy], solo_estructura))
                        td[ix][jy] = fd[x][y]
                    else:
                        p, q = la[ix] - 1 - oi, lb[jy] - 1 - oj
                        fd[x][y] = min(
                            fd[x - 1][y] + 1.0, fd[x][y - 1] + 1.0,
                            fd[p][q] + td[ix][jy])
    return td[len(na) - 1][len(nb) - 1]


def _contar(n: Nodo) -> int:
    return 1 + sum(_contar(h) for h in n.hijos)


def teds(html_pred: str, html_gt: str, solo_estructura: bool = False) -> float:
    """TEDS (o TEDS-struct) entre dos tablas HTML, en [0, 1]."""
    a, b = analizar_html(html_pred), analizar_html(html_gt)
    total = max(_contar(a), _contar(b))
    return max(0.0, 1.0 - _distancia(a, b, solo_estructura) / total)


def _celdas(html: str, *, vacias: bool) -> dict[tuple[int, int], str]:
    """Celdas ancladas por fila/columna 0-based; el texto se normaliza como en ``tablas/medir.py``."""
    raiz = analizar_html(html)
    salida = {}
    ocupadas = set()
    for i, fila in enumerate(raiz.hijos[0].hijos):
        j = 0
        for celda in fila.hijos:
            while (i, j) in ocupadas:
                j += 1
            texto = celda.contenido.lower()
            if texto or vacias:
                salida[(i, j)] = texto
            for di in range(celda.rowspan):
                for dj in range(celda.colspan):
                    ocupadas.add((i + di, j + dj))
            j += celda.colspan
    return salida


def cell_f1(html_pred: str, html_gt: str) -> dict[str, float | int]:
    """Cell-F1 e2e sobre celdas no vacías de bancos HTML reales o sintéticos."""
    pred, gt = _celdas(html_pred, vacias=False), _celdas(html_gt, vacias=False)
    aciertos = sum(texto == gt.get(pos) for pos, texto in pred.items())
    precision = aciertos / len(pred) if pred else 0.0
    recall = aciertos / len(gt) if gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "aciertos": aciertos,
            "celdas_pred": len(pred), "celdas_gt": len(gt)}


def jaccard_posiciones(html_pred: str, html_gt: str) -> float:
    """Jaccard de anclas lógicas, incluidas las celdas vacías."""
    pred, gt = set(_celdas(html_pred, vacias=True)), set(_celdas(html_gt, vacias=True))
    union = pred | gt
    return len(pred & gt) / len(union) if union else 0.0
