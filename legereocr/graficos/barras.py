"""Barras verticales y horizontales (simples, agrupadas, apiladas): geometría por color + eje calibrado por OCR.

Todo se calcula en un marco (c, u): ``c`` = coordenada a lo largo de las categorías, ``u`` = coordenada en la
dirección del valor (crece con el valor). Barras verticales: c = x, u = -y. Horizontales: c = y, u = x.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibracion import Calibracion, calibrar
from .etiquetas import Etiqueta
from .formas import Rect
from .leyenda import Entrada
from .modelo import Grafico, ValorGrafico

TOL_BASE = 3.0


@dataclass
class Barra:
    c0: float
    c1: float
    u0: float          # extremo del lado de la base
    u1: float          # extremo libre (valor)
    color: int
    relleno: float

    @property
    def cc(self) -> float:
        return (self.c0 + self.c1) / 2

    @property
    def ancho(self) -> float:
        return self.c1 - self.c0


@dataclass
class Rotulo:
    e: Etiqueta
    cc: float
    cu: float
    ec: float          # extensión a lo largo de c
    eu: float          # extensión a lo largo de u
    c_der: float = 0.0 # extremo «posterior» a lo largo de c (para texto girado)


def _barra(r: Rect, vertical: bool) -> Barra:
    if vertical:
        return Barra(r.x0, r.x1, -r.y1, -r.y0, r.color, r.relleno)
    return Barra(r.y0, r.y1, r.x0, r.x1, r.color, r.relleno)


def _rotulo(e: Etiqueta, vertical: bool) -> Rotulo:
    if vertical:
        return Rotulo(e, e.cx, -e.cy, e.ancho, e.alto, e.x1)
    return Rotulo(e, e.cy, e.cx, e.alto, e.ancho, e.y1)


def _agrupar(barras: list[Barra]) -> list[list[Barra]]:
    """Columnas: barras que se solapan en c (transitivo)."""
    grupos: list[list[Barra]] = []
    for b in sorted(barras, key=lambda q: q.c0):
        for g in grupos:
            if any(min(b.c1, q.c1) - max(b.c0, q.c0) >= 0.5 * min(b.ancho, q.ancho) for q in g):
                g.append(b)
                break
        else:
            grupos.append([b])
    for g in grupos:
        g.sort(key=lambda q: q.u0)
    return sorted(grupos, key=lambda g: np.mean([q.cc for q in g]))


def _base_col(g: list[Barra]) -> float:
    """Base de una columna: el extremo inferior de sus barras de tamaño real (una mota no la desplaza)."""
    mayor = max((q.c1 - q.c0) * (q.u1 - q.u0) for q in g)
    return min(q.u0 for q in g if (q.c1 - q.c0) * (q.u1 - q.u0) >= 0.25 * mayor)


def orientacion(rects: list[Rect]) -> str:
    """'v' | 'h' | '' por alineación de la base: las verticales comparten el borde inferior de su columna; las
    horizontales, el izquierdo de su fila. Exige al menos dos columnas/filas alineadas."""
    if len(rects) < 2:
        return ""
    res = {}
    for nombre in ("v", "h"):
        bs = [_barra(r, nombre == "v") for r in rects]
        cols = _agrupar(bs)
        if len(cols) < 2:
            continue
        base = [_base_col(g) for g in cols]
        ext = max(q.u1 for q in bs) - min(q.u0 for q in bs)
        tol = max(TOL_BASE, 0.01 * ext)
        med = float(np.median(base))
        # alineación ponderada por superficie: un icono o una muestra suelta pesa poco frente a las barras
        peso = [sum((q.c1 - q.c0) * (q.u1 - q.u0) for q in g) for g in cols]
        alin = sum(p for b, p in zip(base, peso) if abs(b - med) <= tol) / max(sum(peso), 1e-9)
        n_ok = sum(abs(b - med) <= tol for b in base)
        if n_ok >= 2:
            res[nombre] = (alin, n_ok)
    ok = {k: v for k, v in res.items() if v[0] >= 0.8}
    return max(ok, key=lambda n: ok[n]) if ok else ""


def sobre_base(rects: list[Rect], vertical: bool) -> list[Rect]:
    """Deja solo los rectángulos que son barras: apoyados en la base común de sus columnas o montados sobre otra
    barra (apilado). Quita iconos, recuadros de la página y manchas que no cuelgan de la base."""
    bs = [_barra(r, vertical) for r in rects]
    cols = _agrupar(bs)
    if len(cols) < 2:
        return rects
    base = float(np.median([_base_col(g) for g in cols]))
    ext = max(q.u1 for q in bs) - min(q.u0 for q in bs)
    tol = max(TOL_BASE, 0.01 * ext)
    ok = [abs(b.u0 - base) <= tol for b in bs]
    for _ in range(4):                                  # apilado: se apoya en una barra ya aceptada
        for i, b in enumerate(bs):
            if ok[i]:
                continue
            for j, q in enumerate(bs):
                if ok[j] and j != i and min(b.c1, q.c1) - max(b.c0, q.c0) >= 0.5 * min(b.ancho, q.ancho)                         and abs(q.u1 - b.u0) <= tol:
                    ok[i] = True
                    break
    return [r for r, o in zip(rects, ok) if o]


def _mejor_hilera(marcas: list[Rotulo], clave, tol: float) -> list[Rotulo]:
    mejor: list[Rotulo] = []
    for m in marcas:
        s = [o for o in marcas if abs(clave(o) - clave(m)) <= tol]
        if len(s) > len(mejor):
            mejor = s
    return mejor


def _grupos_categoria(cols: list[list[Barra]], apilado: bool) -> list[list[Barra]]:
    if apilado:
        return cols
    ancho = float(np.median([b.ancho for c in cols for b in c]))
    grupos: list[list[Barra]] = []
    ultimo = None
    for c in cols:
        b = c[0]
        if ultimo is not None and b.c0 - ultimo.c1 <= 0.3 * ancho + 1.5 and b.color not in {q.color for q in grupos[-1]}:
            grupos[-1].append(b)
        else:
            grupos.append([b])
        ultimo = b
    return grupos


def leer_barras(rects: list[Rect], entradas: list[Entrada], etqs: list[Etiqueta],
                caja_img: tuple[float, float, float, float]) -> Grafico | None:
    ori = orientacion(rects)
    if not ori:
        return None
    vertical = ori == "v"
    rects = sobre_base(rects, vertical)
    if len(rects) < 2:
        return None
    tipo = "barras_v" if vertical else "barras_h"
    barras = [_barra(r, vertical) for r in rects]
    cols = _agrupar(barras)
    apilado = any(len(c) >= 2 for c in cols)
    gr = _grupos_categoria(cols, apilado)
    avisos: list[str] = []
    en_leyenda = {id(en.etiqueta) for en in entradas}
    rot = [_rotulo(e, vertical) for e in etqs if id(e) not in en_leyenda]
    nombre_color = {en.color: en.etiqueta.texto for en in entradas}

    base = float(np.median([_base_col(c) for c in cols]))
    c_min, c_max = min(b.c0 for b in barras), max(b.c1 for b in barras)
    u_max = max(b.u1 for b in barras)
    ancho_med = float(np.median([b.ancho for b in barras]))
    alto_txt = float(np.median([e.alto for e in etqs])) if etqs else 10.0

    # ---- series
    colores: list[int] = []
    for c in cols:
        for b in c:
            if b.color not in colores:
                colores.append(b.color)
    multi = len(colores) > 1 and (apilado or (len(gr[0]) > 1 and all(len(g) == len(gr[0]) for g in gr)))
    series = {c: (nombre_color.get(c, "") if multi else "") for c in colores}
    if multi and not all(series.values()):
        avisos.append("serie sin nombre en la leyenda")
    modo = "apiladas" if apilado else ("agrupadas" if multi else "simple")

    # ---- marcas del eje de valores
    num = [r for r in rot if r.e.valores]
    if vertical:
        cand = [r for r in num if r.c_der <= c_min + 0.45 * ancho_med and base - 14 <= r.cu <= u_max + 0.2 * (u_max - base) + 14]
        ticks = _mejor_hilera(cand, lambda r: r.c_der, 0.7 * alto_txt + 3)
    else:
        # marcas bajo la base de las filas: en c (y) por debajo de todas las barras
        cand = [r for r in num if r.cc >= c_max - 2 and c_min - 30 <= r.cu - 0 and r.cu <= u_max + 0.25 * (u_max - base) + 40]
        ticks = _mejor_hilera(cand, lambda r: r.cc, 0.7 * alto_txt + 3)
    cal: Calibracion | None = None
    if len(ticks) >= 2:
        cal = calibrar([(t.cu, t.e.valores) for t in ticks])
    ids_ticks = {id(t.e) for t in ticks}

    # ---- valores impresos junto a la barra
    cand_imp: dict[int, tuple[list[float], float]] = {}
    for r in num:
        if id(r.e) in ids_ticks:
            continue
        mejor, dmejor = None, 1e9
        for b in barras:
            if abs(r.cc - b.cc) > 0.6 * b.ancho + 4:
                continue
            dentro = b.u0 - 2 <= r.cu <= b.u1 + 2
            holgura = (r.cu - r.eu / 2) - b.u1
            fuera = -3 <= holgura <= 2.0 * alto_txt + 4
            if apilado:
                if not dentro:
                    continue
                d = abs(r.cu - (b.u0 + b.u1) / 2)
            elif dentro:
                d = abs(r.cu - b.u1) + 1.0
            elif fuera:
                d = max(0.0, holgura)
            else:
                continue
            if d < dmejor:
                mejor, dmejor = b, d
        if mejor is not None:
            ant = cand_imp.get(id(mejor))
            if ant is None or dmejor < ant[1]:
                cand_imp[id(mejor)] = (r.e.valores, dmejor)

    def altura(b: Barra) -> float:
        return b.u1 - b.u0 if apilado else b.u1 - base

    escala_imp = None
    if cal is None and cand_imp:
        pares = [(altura(b), cand_imp[id(b)][0][0]) for b in barras if id(b) in cand_imp and altura(b) > 3 and cand_imp[id(b)][0]]
        if len(pares) >= 2:
            ks = np.array([v / h for h, v in pares])
            k0 = float(np.median(ks))
            if k0 > 0 and sum(abs(k - k0) <= 0.04 * k0 for k in ks) >= max(2, int(np.ceil(0.7 * len(ks)))):
                escala_imp = k0
            else:
                avisos.append("valores impresos incoherentes con las alturas")

    # ---- celdas
    nombres_cat, av = _categorias(gr, rot, base, c_min, c_max, vertical, ids_ticks, ancho_med)
    avisos += av
    orden_series = [series[c] for c in colores] if multi else [""]
    out: list[ValorGrafico] = []
    # los impresos que coinciden con la geometría validan la calibración: con mayoría de acuerdo, un impreso que
    # no cuadra es una mala lectura del OCR y se emite lo medido; sin mayoría, la discrepancia deja el valor dudoso
    acuerdo = 0.5
    if cal is not None:
        tot = ok = 0
        for g in gr:
            for b in g:
                lect = (cand_imp.get(id(b)) or ([], 0))[0]
                if not lect:
                    continue
                vg = (cal.valor(b.u1) - cal.valor(b.u0)) if apilado else cal.valor(b.u1)
                tol = abs(cal.valor(2.5) - cal.valor(0.0)) + 0.012 * abs(vg)
                tot += 1
                ok += any(abs(x - vg) <= tol for x in lect)
        acuerdo = ok / tot if tot >= 2 else 0.5
    for ig, g in enumerate(gr):
        for b in g:
            serie = series[b.color] if multi else ""
            it = cand_imp.get(id(b))
            lect = it[0] if it else []
            if cal is not None:
                vg = (cal.valor(b.u1) - cal.valor(b.u0)) if apilado else cal.valor(b.u1)
                conf = cal.confianza * (1.0 if b.relleno >= 0.93 else 0.85)
                if lect:
                    mejor = min(lect, key=lambda x: abs(x - vg))
                    tol = abs(cal.valor(2.5) - cal.valor(0.0)) + 0.012 * abs(vg)
                    if abs(mejor - vg) <= tol:
                        out.append(ValorGrafico(nombres_cat[ig], serie, mejor, 0.97, "impreso"))
                    elif acuerdo >= 0.6 or cal.inliers >= 4:
                        out.append(ValorGrafico(nombres_cat[ig], serie, vg, 0.75 * conf, "medido", False,
                                                f"el impreso {mejor:g} no cuadra con la geometría; el eje está validado"))
                    else:
                        out.append(ValorGrafico(nombres_cat[ig], serie, vg, 0.3, "medido", True,
                                                f"el impreso {mejor:g} no cuadra con la geometría"))
                else:
                    out.append(ValorGrafico(nombres_cat[ig], serie, vg, conf, "medido", conf < 0.6,
                                            "calibración con 2 marcas" if conf < 0.6 else ""))
            elif escala_imp is not None:
                vm = altura(b) * escala_imp
                if lect and abs(lect[0] - vm) <= 0.04 * abs(vm) + 1e-9:
                    out.append(ValorGrafico(nombres_cat[ig], serie, lect[0], 0.9, "impreso"))
                elif lect:
                    out.append(ValorGrafico(nombres_cat[ig], serie, lect[0], 0.3, "impreso", True,
                                            "el impreso no cuadra con la altura"))
                else:
                    out.append(ValorGrafico(nombres_cat[ig], serie, vm, 0.45, "medido", True,
                                            "sin impreso en esta barra"))
    if not out:
        avisos.append("sin escala: ni marcas de eje ni valores impresos coherentes")
    buenos = [v.confianza for v in out if not v.dudoso]
    return Grafico(tipo, caja_img, out, modo, [s for s in orden_series if s], nombres_cat,
                   ("log" if cal.log else "lineal") if cal else ("impresos" if escala_imp else ""),
                   float(np.mean(buenos)) if buenos else 0.0, avisos)


def _categorias(gr, rot: list[Rotulo], base, c_min, c_max, vertical, ids_ticks, ancho_med):
    avisos: list[str] = []
    cent = [float(np.mean([b.cc for b in g])) for g in gr]
    libres = [r for r in rot if id(r.e) not in ids_ticks]
    cand = [r for r in libres if r.cu < base - 2 and c_min - ancho_med <= r.cc <= c_max + ancho_med]
    if not cand:
        return [str(i + 1) for i in range(len(gr))], ["sin etiquetas de categoría"]
    alto = float(np.median([r.e.alto for r in cand]))
    if vertical:
        u_top = max(r.cu for r in cand)                 # fila más cercana a la base
        fila = [r for r in cand if u_top - r.cu <= 0.8 * alto + 2]
        if len(fila) < 0.6 * len(gr):
            fila = [r for r in cand if u_top - r.cu <= 1.8 * alto + 4]
    else:
        borde = max(r.cu + r.eu / 2 for r in cand)       # columna de rótulos más cercana a la base
        fila = [r for r in cand if borde - (r.cu + r.eu / 2) <= 14]

    def asignar(posterior: bool) -> tuple[float, dict[int, int]]:
        pares = sorted((abs((r.c_der if posterior else r.cc) - c), j, i)
                       for i, r in enumerate(fila) for j, c in enumerate(cent))
        uj, ui, asig, tot = set(), set(), {}, 0.0
        for d, j, i in pares:
            lim = max(0.9 * (max(b.c1 for b in gr[j]) - min(b.c0 for b in gr[j])), 25.0)
            if j in uj or i in ui or d > lim:
                continue
            uj.add(j)
            ui.add(i)
            asig[j] = i
            tot += d
        return tot + 1e4 * (len(gr) - len(asig)), asig

    a, asig = asignar(False)
    if vertical:
        b, asig_d = asignar(True)
        if b < a:
            asig = asig_d
    nombres = [fila[asig[j]].e.texto if j in asig else "" for j in range(len(gr))]
    if not vertical and len(cent) >= 2:
        # rótulo de varias líneas: las líneas sueltas dentro de la franja de una barra se unen a su nombre
        paso = float(np.median(np.diff(sorted(cent))))
        extras: dict[int, list[Rotulo]] = {}
        usadas = set(asig.values())
        for i, r in enumerate(fila):
            if i in usadas:
                continue
            j = int(np.argmin([abs(r.cc - c) for c in cent]))
            if abs(r.cc - cent[j]) <= 0.5 * paso:
                extras.setdefault(j, []).append(r)
        for j, rs in extras.items():
            if j in asig:
                todas = sorted(rs + [fila[asig[j]]], key=lambda q: q.cc)
                nombres[j] = " ".join(q.e.texto for q in todas)
    if any(not n for n in nombres):
        avisos.append("categorías sin etiqueta")
    return nombres, avisos
