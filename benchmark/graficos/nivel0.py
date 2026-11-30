"""Nivel 0 de gráfico -> tabla: valores IMPRESOS emparejados con su marca por geometría.

Entrada: líneas del OCR ya corrido dentro de la caja del gráfico. Sin píxeles, sin modelo.

Heurística («etiqueta de dato junto a su marca»):
1. Fichas: cada línea se parte por huecos grandes (más de ~1 alto) y las líneas con varios números en
   fila se parten por palabra.
2. Marcas de eje: columnas o filas alineadas de >= 3 números en progresión aritmética (salvo años
   consecutivos, que son categorías) se descartan. Lo numérico que queda son las ETIQUETAS DE DATO.
3. Hipótesis de disposición, por cuántas etiquetas de dato se explican:
   - vertical: las categorías son una fila de texto bajo los datos y cada etiqueta cae sobre una;
   - horizontal: las categorías son una columna a la izquierda y cada etiqueta queda a su altura;
   - sectores: la mayoría de las etiquetas lleva «%» y no hay marcas de eje (convención: sentido
     horario desde las 12 y leyenda en orden).
4. Series: la leyenda es la columna alineada de textos con tantas entradas como etiquetas por
   categoría; en una categoría, etiquetas a izquierda/derecha = agrupadas (orden izquierda->derecha),
   en la misma vertical = apiladas o líneas (orden de abajo hacia arriba).
Sin etiquetas de dato (o sin categorías) devuelve una tabla vacía: el gráfico no imprime valores.
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from puntuar import parse_numero  # noqa: E402


@dataclass
class Ficha:
    texto: str
    x0: float
    y0: float
    x1: float
    y1: float
    num: float | None = None

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def w(self) -> float:
        return max(1.0, self.x1 - self.x0)


def _limpiar(t: str) -> str:
    """Quita símbolos sueltos que el OCR pega a una marca de eje (cuadritos, guiones, comillas)."""
    return re.sub(r"^[^\w%-]+|[^\w%]+$", "", t.strip())


def _es_anio(v: float | None) -> bool:
    return v is not None and v == int(v) and 1900 <= v <= 2100


def fichas(ocr: dict) -> list[Ficha]:
    out: list[Ficha] = []
    for ln in ocr["lineas"]:
        texto = _limpiar(ln["texto"])
        if not texto:
            continue
        x0, y0, x1, y1 = ln["caja"]
        pal = [p for p in ln.get("palabras", []) if p["texto"].strip()]
        h = max(1.0, y1 - y0)
        partes: list[list[dict]] = []
        if len(pal) >= 2:
            act = [pal[0]]
            for p in pal[1:]:
                if p["caja"][0] - act[-1]["caja"][2] > 1.0 * h:
                    partes.append(act)
                    act = [p]
                else:
                    act.append(p)
            partes.append(act)
            if len(partes) == 1 and all(parse_numero(p["texto"]) is not None for p in pal):
                partes = [[p] for p in pal]
        if len(partes) > 1:
            for grp in partes:
                t = _limpiar(" ".join(p["texto"] for p in grp))
                out.append(Ficha(t, grp[0]["caja"][0], y0, grp[-1]["caja"][2], y1, parse_numero(t)))
        else:
            out.append(Ficha(texto, x0, y0, x1, y1, parse_numero(texto)))
    return out


def _progresion(fs: list[Ficha], pos) -> bool:
    """Valores en progresión aritmética Y posiciones a pasos iguales y en el mismo sentido (marcas de eje)."""
    if len(fs) < 3:
        return False
    g = sorted(fs, key=pos)
    v = [f.num for f in g]
    d = [b - a for a, b in zip(v, v[1:])]
    m = sum(d) / len(d)
    if m == 0 or any(abs(x - m) > 0.12 * abs(m) for x in d):
        return False
    p = [pos(f) for f in g]
    dp = [b - a for a, b in zip(p, p[1:])]
    mp = sum(dp) / len(dp)
    return mp > 0 and all(abs(x - mp) <= 0.25 * mp for x in dp)


def _grupos(fs: list[Ficha], clave, tol: float) -> list[list[Ficha]]:
    fs = sorted(fs, key=clave)
    out: list[list[Ficha]] = []
    for f in fs:
        if out and abs(clave(f) - clave(out[-1][-1])) <= tol:
            out[-1].append(f)
        else:
            out.append([f])
    return out


def separar_ejes(nums: list[Ficha]) -> tuple[list[Ficha], list[Ficha]]:
    """(marcas de eje, etiquetas de dato) entre las fichas numéricas."""
    marcas: set[int] = set()
    h = sorted(f.h for f in nums)[len(nums) // 2] if nums else 10
    for clave, pos in ((lambda f: f.x1, lambda f: f.cy), (lambda f: f.cy, lambda f: f.cx)):
        for g in _grupos(nums, clave, 0.6 * h):
            if _progresion(g, pos) and not all(_es_anio(f.num) for f in g):
                marcas.update(id(f) for f in g)
    return [f for f in nums if id(f) in marcas], [f for f in nums if id(f) not in marcas]


def _filas_categoria(txt: list[Ficha], anios: list[Ficha], datos: list[Ficha]) -> list[Ficha]:
    """Fila de categorías por debajo de los datos: la fila con más fichas (a igualdad, la más baja)."""
    h = sorted(f.h for f in datos)[len(datos) // 2]
    ref = sorted(f.cy for f in datos)[len(datos) // 2]
    cand = [f for f in txt + anios if f.cy > ref]
    mejor: list[Ficha] = []
    for g in _grupos(cand, lambda f: f.cy, 0.7 * h):
        if len(g) >= 2 and len(g) >= len(mejor):
            mejor = g
    return sorted(mejor, key=lambda f: f.cx)


def _leyenda(txt: list[Ficha], excluir: set[int], m: int) -> list[Ficha]:
    cand = [f for f in txt if id(f) not in excluir]
    if not cand or m <= 0:
        return []
    h = sorted(f.h for f in cand)[len(cand) // 2]
    mejor, dmejor = [], 99
    for g in _grupos(cand, lambda f: f.x0, 1.0 * h):
        d = abs(len(g) - m)
        if len(g) >= max(2, m) and d < dmejor:
            mejor, dmejor = g, d
    if not mejor and m == 1:
        return []
    return sorted(mejor, key=lambda f: f.cy)[:m]


def _tabla_vertical(datos: list[Ficha], cats: list[Ficha], txt: list[Ficha]) -> list[list]:
    por_cat: dict[int, list[Ficha]] = {i: [] for i in range(len(cats))}
    for d in datos:
        i = min(range(len(cats)), key=lambda k: abs(cats[k].cx - d.cx))
        por_cat[i].append(d)
    m = max((len(v) for v in por_cat.values()), default=0)
    nombres = [""] * m
    if m > 1:
        leg = _leyenda(txt, {id(c) for c in cats}, m)
        if len(leg) == m:
            nombres = [f.texto for f in leg]
    celdas = []
    for i, ds in por_cat.items():
        if len(ds) > 1:
            ancho = max(f.cx for f in ds) - min(f.cx for f in ds)
            hh = sorted(f.h for f in ds)[0]
            orden = sorted(ds, key=lambda f: f.cx) if ancho > 1.2 * hh else sorted(ds, key=lambda f: -f.cy)
        else:
            orden = ds
        for j, d in enumerate(orden):
            celdas.append([cats[i].texto, nombres[j] if j < len(nombres) else "", d.num])
    return celdas


def _tabla_horizontal(datos: list[Ficha], cats: list[Ficha]) -> list[list]:
    return [[cats[min(range(len(cats)), key=lambda k: abs(cats[k].cy - d.cy))].texto, "", d.num] for d in datos]


def _columna_categorias(txt: list[Ficha], datos: list[Ficha]) -> list[Ficha]:
    """Columna de textos a la izquierda, cada uno a la altura de una etiqueta de dato."""
    h = sorted(f.h for f in datos)[len(datos) // 2]
    mejor: list[Ficha] = []
    for g in _grupos(txt, lambda f: f.x1, 1.5 * h):
        if len(g) >= 2 and len(g) >= len(mejor):
            mejor = g
    return sorted(mejor, key=lambda f: f.cy)


def _tabla_sectores(datos: list[Ficha], txt: list[Ficha]) -> list[list]:
    cx = (min(f.cx for f in datos) + max(f.cx for f in datos)) / 2
    cy = (min(f.cy for f in datos) + max(f.cy for f in datos)) / 2
    orden = sorted(datos, key=lambda f: math.atan2(f.cx - cx, -(f.cy - cy)) % (2 * math.pi))
    leg = _leyenda(txt, set(), len(datos))
    if len(leg) != len(datos):
        return []
    return [[l.texto, "", d.num] for l, d in zip(leg, orden)]


def extraer(ocr: dict) -> dict:
    """Tabla [[categoria, serie, valor]] y diagnóstico. Vacía si el gráfico no imprime sus valores."""
    fs = fichas(ocr)
    nums = [f for f in fs if f.num is not None]
    txt = [f for f in fs if f.num is None]
    marcas, datos = separar_ejes(nums)
    anios = [f for f in datos if _es_anio(f.num) and "%" not in f.texto]
    datos = [f for f in datos if f not in anios or len(anios) < 2]
    base = {"tabla": [], "disposicion": None, "n_datos": len(datos), "n_marcas": len(marcas)}
    if len(datos) < 2:
        return base
    pct = sum("%" in f.texto for f in datos)
    if pct >= 0.6 * len(datos) and not marcas:
        t = _tabla_sectores(datos, txt)
        return {**base, "tabla": t, "disposicion": "sectores"}
    cats_v = _filas_categoria(txt, anios, datos)
    ok_v = sum(any(abs(c.cx - d.cx) <= max(c.w, d.w) for c in cats_v) for d in datos) if cats_v else 0
    cats_h = _columna_categorias(txt + anios, datos)
    ok_h = sum(any(abs(c.cy - d.cy) <= 0.7 * c.h for c in cats_h) for d in datos) if cats_h else 0
    if ok_v >= ok_h and ok_v >= 0.5 * len(datos):
        t = _tabla_vertical(datos, cats_v, txt)
        if len({c[0] for c in t}) >= 0.8 * len(cats_v):
            return {**base, "tabla": t, "disposicion": "vertical"}
        return base
    if ok_h >= 0.5 * len(datos):
        t = _tabla_horizontal(datos, cats_h)
        if len({c[0] for c in t}) >= 0.8 * len(cats_h):
            return {**base, "tabla": t, "disposicion": "horizontal"}
    return base
