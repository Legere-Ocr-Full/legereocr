"""Puntuador de gráfico -> tabla al estilo DePlot/UniChart (aproximación propia, sin scipy).

Una tabla es una lista de celdas ``(categoria, serie, valor)``. Gráficos de una sola serie
(y sectores) llevan ``serie == ""``: la comparación de la clave de columna es entonces neutra.

Métricas:
- ``rms_f1``: emparejado uno a uno (voraz por similitud descendente). Similitud de una celda =
  sim(categoría) x sim(serie) x sim(valor); sim de texto = 1 - NL si NL <= TAU, si no 0 (NL = distancia
  de Levenshtein normalizada); sim de valor = 1 - min(1, error_relativo / THETA_RMS).
  Precisión = suma de similitudes / celdas predichas; exhaustividad = suma / celdas de la verdad.
- ``rnss``: igual pero ignora las claves (solo el conjunto de números), THETA_RNSS = 1.
- ``celdas_correctas``: fracción de celdas de la verdad con clave emparejada (NL <= 0.34) y valor
  dentro de ``tol`` (5 % por defecto).
- ``inventado``: fracción de valores emitidos que no coinciden (dentro de ``tol``) con NINGÚN valor de
  la verdad del mismo gráfico (proxy de «sin soporte en el gráfico»).
"""
from __future__ import annotations

import random
import re
import unicodedata

TAU = 0.5
THETA_RMS = 0.5
THETA_RNSS = 1.0
NL_CLAVE = 0.34


def parse_numero(s: str) -> float | None:
    """Lee un número escrito a la española o inglesa («1.234,5», «12,5 %», «-3»). None si no es número."""
    t = s.strip().replace("%", "").replace("−", "-").replace(" ", "").replace("$", "")
    if not re.fullmatch(r"-?\d[\d.,]*", t):
        return None
    if "," in t and "." in t:
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif "," in t:
        t = t.replace(",", ".") if t.count(",") == 1 else t.replace(",", "")
    elif "." in t:
        partes = t.split(".")
        if len(partes) > 2 and len(partes[-1]) != 3:
            t = "".join(partes[:-1]) + "." + partes[-1]           # «8.176.2»: el OCR cambió la coma final
        elif len(partes) > 2 or (len(partes[-1]) == 3 and partes[0].lstrip("-") not in ("0", "")):
            t = t.replace(".", "")
    try:
        return float(t)
    except ValueError:
        return None


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s).lower())
    return re.sub(r"\s+", " ", "".join(c for c in s if unicodedata.category(c) != "Mn")).strip()


def nl(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        act = [i]
        for j, cb in enumerate(b, 1):
            act.append(min(prev[j] + 1, act[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = act
    return prev[-1] / max(len(a), len(b))


def _sim_texto(a: str, b: str) -> float:
    if not _norm(a) or not _norm(b):
        return 1.0
    d = nl(a, b)
    return 1.0 - d if d <= TAU else 0.0


def _err_rel(p: float, t: float) -> float:
    if t == 0:
        return 0.0 if p == 0 else 1.0
    return abs(p - t) / abs(t)


def _sim_valor(p: float, t: float, theta: float) -> float:
    return 1.0 - min(1.0, _err_rel(p, t) / theta)


def _emparejar(sims: list[list[float]]) -> float:
    """Suma de similitudes del emparejado voraz uno a uno."""
    cand = sorted(((s, i, j) for i, fila in enumerate(sims) for j, s in enumerate(fila) if s > 0),
                  reverse=True)
    usado_i, usado_j, total = set(), set(), 0.0
    for s, i, j in cand:
        if i in usado_i or j in usado_j:
            continue
        usado_i.add(i)
        usado_j.add(j)
        total += s
    return total


def _f1(suma: float, n_pred: int, n_ver: int) -> float:
    if n_pred == 0 or n_ver == 0:
        return 0.0
    p, r = suma / n_pred, suma / n_ver
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def rms_f1(pred, ver) -> float:
    sims = [[_sim_texto(p[0], t[0]) * _sim_texto(p[1], t[1]) * _sim_valor(p[2], t[2], THETA_RMS)
             for t in ver] for p in pred]
    return _f1(_emparejar(sims), len(pred), len(ver))


def rnss(pred, ver) -> float:
    sims = [[_sim_valor(p[2], t[2], THETA_RNSS) for t in ver] for p in pred]
    return _f1(_emparejar(sims), len(pred), len(ver))


def celdas_correctas(pred, ver, tol: float = 0.05) -> float:
    """Fracción de celdas de la verdad recuperadas (clave emparejada y valor dentro de ``tol``)."""
    if not ver:
        return 0.0
    cand = []
    for i, p in enumerate(pred):
        for j, t in enumerate(ver):
            if (nl(p[0], t[0]) <= NL_CLAVE and (not _norm(p[1]) or not _norm(t[1]) or nl(p[1], t[1]) <= NL_CLAVE)
                    and _err_rel(p[2], t[2]) <= tol):
                cand.append((_err_rel(p[2], t[2]), i, j))
    cand.sort()
    ui, uj = set(), set()
    for _, i, j in cand:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
    return len(uj) / len(ver)


def inventado(pred, ver, tol: float = 0.05) -> tuple[int, int]:
    """(valores emitidos sin respaldo en la verdad, valores emitidos)."""
    n = sum(1 for p in pred if not any(_err_rel(p[2], t[2]) <= tol for t in ver))
    return n, len(pred)


def puntuar_grafico(pred, ver, tol: float = 0.05) -> dict:
    cc = celdas_correctas(pred, ver, tol)
    inv, emit = inventado(pred, ver, tol)
    return {"rms_f1": rms_f1(pred, ver), "rnss": rnss(pred, ver), "celdas_ok": cc,
            "ok90": cc >= 0.90, "inventado": inv, "emitidos": emit}


def agregar(resultados: list[dict]) -> dict:
    n = len(resultados) or 1
    emit = sum(r["emitidos"] for r in resultados)
    return {"n": len(resultados),
            "rms_f1": sum(r["rms_f1"] for r in resultados) / n,
            "rnss": sum(r["rnss"] for r in resultados) / n,
            "pct_ok90": 100.0 * sum(r["ok90"] for r in resultados) / n,
            "pct_inventado": 100.0 * sum(r["inventado"] for r in resultados) / emit if emit else 0.0}


def ic95(valores: list[float], reps: int = 2000, semilla: int = 0) -> tuple[float, float, float]:
    """(media, inferior, superior) por bootstrap sobre los gráficos."""
    if not valores:
        return 0.0, 0.0, 0.0
    rng = random.Random(semilla)
    n = len(valores)
    medias = sorted(sum(valores[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return sum(valores) / n, medias[int(0.025 * reps)], medias[int(0.975 * reps) - 1]


def ic95_dif(a: list[float], b: list[float], reps: int = 2000, semilla: int = 0) -> tuple[float, float, float]:
    """Bootstrap pareado de la diferencia media a - b (mismo orden de gráficos)."""
    return ic95([x - y for x, y in zip(a, b)], reps, semilla)
