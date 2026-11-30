"""Parte B: ¿cuántas FILAS de la verdad de CORD quedan enteras en UNA línea de la salida de texto de Legere?

La verdad agrupa las valid_line por ``row_id`` (nombre + cantidad + precio de un ítem = una fila). Para cada fila de la
verdad con >= 2 elementos se busca una línea de salida que contenga TODOS sus elementos (emparejamiento difuso, cada
elemento consume el tramo que casa, para que un «1» no case dos veces) y se mide:

* ``unida``: existe una línea con todos los elementos de la fila (la asociación nombre-cantidad-precio sobrevive);
* ``exacta``: además la línea no trae otra cosa (sobrante <= 25 % de la fila): no se mezcló con otra fila;
* ``hallada``: cada elemento aparece en alguna parte (techo de lo medible: lo que el lector no leyó no cuenta contra
  la agrupación). Las tasas ``unida/hallada`` y ``exacta/hallada`` descuentan esa pérdida.

No necesita coordenadas: sirve igual para el layout-texto, el Markdown y el texto plano, y para cualquier motor.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa" / "vlm_api"))
import comun  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

UMBRAL = 82.0
SOBRANTE = 0.25


def filas_verdad(verdad: dict, largo_min: int = 1) -> list[list[str]]:
    """Filas con >= 2 elementos: lista de elementos (alfanum) ordenados de izquierda a derecha.

    ``largo_min=3`` deja solo nombre y precio (la cantidad «1» es un elemento de un carácter que casa en cualquier
    línea y que el detector suele perder: mezcla la pérdida de detección con la de agrupado)."""
    filas: dict[int, list[tuple[float, str]]] = {}
    for ln in verdad["lineas"]:
        if not ln["p"]:
            continue
        txt = comun.alfanum(" ".join(p["t"] for p in ln["p"]))
        if not txt:
            continue
        x = min(min(p["q"][0], p["q"][6]) for p in ln["p"])
        filas.setdefault(ln["row"], []).append((x, txt))
    out = []
    for k, v in filas.items():
        elems = [t for _, t in sorted(v) if len(t) >= largo_min]
        if k != -1 and len(elems) >= 2:
            out.append(elems)
    return out


PREFIJO_DESDE = 8     # un elemento largo (nombre de ítem) puede partirse en dos renglones del ticket: se exige su comienzo


def _consumir(texto: str, elem: str, prefijo: bool = True) -> tuple[str, bool]:
    """Busca ``elem`` en ``texto`` (difuso); si casa, devuelve el texto con ese tramo tachado.

    Con ``prefijo``, un elemento de >= 8 caracteres casa si está su primera mitad (un nombre que el ticket parte en
    dos renglones tiene su comienzo en el renglón del precio): la fila queda en UNA línea aunque el nombre siga abajo.
    """
    if not elem:
        return texto, True
    if prefijo and len(elem) >= PREFIJO_DESDE:
        corte = (len(elem) + 1) // 2
        al = fuzz.partial_ratio_alignment(elem[:corte], texto, score_cutoff=UMBRAL)
        if al is None:
            return texto, False
        texto = texto[:al.dest_start] + "#" * (al.dest_end - al.dest_start) + texto[al.dest_end:]
        resto = elem[corte:]                    # si el resto del nombre también está en la línea, se consume igual
        al2 = fuzz.partial_ratio_alignment(resto, texto[al.dest_end:], score_cutoff=UMBRAL)
        if al2 is not None and len(resto) >= 3:
            a, b = al.dest_end + al2.dest_start, al.dest_end + al2.dest_end
            texto = texto[:a] + "#" * (b - a) + texto[b:]
        return texto, True
    if len(elem) <= 2:
        i = texto.find(elem)
        if i < 0:
            return texto, False
        return texto[:i] + "#" * len(elem) + texto[i + len(elem):], True
    al = fuzz.partial_ratio_alignment(elem, texto, score_cutoff=UMBRAL)
    if al is None:
        return texto, False
    return texto[:al.dest_start] + "#" * (al.dest_end - al.dest_start) + texto[al.dest_end:], True


def puntuar_fila(elementos: list[str], lineas: list[str], prefijo: bool = True) -> tuple[bool, bool, bool]:
    """``(unida, exacta, hallada)`` de una fila contra las líneas (alfanum) de la salida."""
    hallada = all(any(_consumir(ln, e, prefijo)[1] for ln in lineas) for e in elementos)
    orden = sorted(elementos, key=len, reverse=True)
    total = sum(len(e) for e in elementos)
    mejor = (False, False)
    for ln in lineas:
        if len(ln) < len(orden[0]) * 0.6:
            continue
        resto, ok = ln, True
        for e in orden:
            resto, casa = _consumir(resto, e, prefijo)
            if not casa:
                ok = False
                break
        if ok:
            sobrante = len(resto.replace("#", ""))
            ex = sobrante <= max(2, SOBRANTE * total)
            mejor = (True, ex)
            if ex:
                break
    return mejor[0], mejor[1], hallada


def normalizar_lineas(texto: str) -> list[str]:
    return [a for a in (comun.alfanum(ln) for ln in texto.split("\n")) if a]


def puntuar_recibo(verdad: dict, texto: str, prefijo: bool = True, largo_min: int = 1) -> dict:
    lineas = normalizar_lineas(texto)
    n = u = e = h = 0
    for f in filas_verdad(verdad, largo_min):
        un, ex, ha = puntuar_fila(f, lineas, prefijo)
        n += 1
        u += un
        e += ex
        h += ha
    return {"n": n, "unida": u, "exacta": e, "hallada": h}


def resumen(res: list[dict]) -> dict:
    n = sum(r["n"] for r in res)
    u = sum(r["unida"] for r in res)
    e = sum(r["exacta"] for r in res)
    h = sum(r["hallada"] for r in res)
    return {"filas": n, "unida": u / max(n, 1), "exacta": e / max(n, 1), "hallada": h / max(n, 1),
            "unida_de_hallada": u / max(h, 1), "exacta_de_hallada": e / max(h, 1)}


def ic_pareado(a: list[dict], b: list[dict], campo: str = "exacta", reps: int = 1000) -> tuple[float, float, float]:
    """Delta (b - a) de la tasa ``campo`` con IC95 por bootstrap pareado sobre recibos (semilla 42)."""
    import random
    rnd = random.Random(42)
    idx = [i for i in range(len(a)) if a[i]["n"]]
    def tasa(sel, r):
        return sum(r[i][campo] for i in sel) / max(sum(r[i]["n"] for i in sel), 1)
    d0 = tasa(idx, b) - tasa(idx, a)
    ds = []
    for _ in range(reps):
        sel = [rnd.choice(idx) for _ in idx]
        ds.append(tasa(sel, b) - tasa(sel, a))
    ds.sort()
    return d0, ds[int(0.025 * reps)], ds[int(0.975 * reps)]


def cargar_verdades(raiz: Path, banco: str) -> dict[str, dict]:
    return {f.stem: json.loads(f.read_text(encoding="utf8")) for f in sorted((raiz / banco / "verdad").glob("cord*.json"))}
