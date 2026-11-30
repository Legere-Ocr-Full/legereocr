"""Medida de texto inventado sobre dibujos con la verdad de DocLayNet (celdas de texto y regiones Picture).
Una linea del OCR es «inventada» si no coincide con ninguna celda verdadera cercana (CER > 0.5 contra la mejor) y su centro cae en una
region Picture verdadera. Las coordenadas del OCR se llevan al espacio de la verdad con la razon de tamanos de pagina."""
from __future__ import annotations

from rapidfuzz.distance import Levenshtein
from rapidfuzz import fuzz

UMBRAL_CER = 0.5


def _norm(s: str) -> str:
    return "".join(s.split()).casefold()


def cer_min(texto: str, caja, celdas) -> float:
    """Mejor CER de ``texto`` contra las celdas verdaderas que tocan ``caja`` (misma escala), solas y concatenadas."""
    a = _norm(texto)
    if not a:
        return 0.0
    x0, y0, x1, y1 = caja
    m = 0.2 * (y1 - y0)
    cerca = []
    for c in celdas:
        if c[2] < x0 - m or c[0] > x1 + m or c[3] < y0 - m or c[1] > y1 + m:
            continue
        cerca.append(c)
    if not cerca:
        return 1.0
    cerca.sort(key=lambda c: c[0])
    cand = [_norm(c[4]) for c in cerca]
    conj = "".join(cand)
    mejor = 1.0
    for b in cand + [conj]:
        if not b:
            continue
        mejor = min(mejor, Levenshtein.distance(a, b) / max(len(b), len(a)))
    if mejor > UMBRAL_CER and conj and len(a) >= 3 and fuzz.partial_ratio(a, conj) >= 85:
        mejor = min(mejor, 0.15)                           # la linea es un tramo de la celda
    return mejor


def en_figura(caja, figs, escala: float = 1.0) -> int:
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    for i, f in enumerate(figs):
        if f[0] <= cx <= f[2] and f[1] <= cy <= f[3]:
            return i
    return -1


def clasificar(man: dict, oc: dict) -> list[dict]:
    """Por linea del OCR: ``{i, texto, caja (espacio de la verdad), conf, fig, cer, inventada}``."""
    sx, sy = man["w"] / max(oc["W"], 1), man["h"] / max(oc["H"], 1)
    out = []
    for i, ln in enumerate(oc["lineas"]):
        if not ln["t"].strip():
            continue
        c = ln["c"]
        caja = [c[0] * sx, c[1] * sy, c[2] * sx, c[3] * sy]
        f = en_figura(caja, man["figs"])
        cer = cer_min(ln["t"], caja, man["celdas"])
        out.append({"i": i, "texto": ln["t"], "caja": caja, "conf": ln["conf"], "fig": f, "cer": round(cer, 3),
                    "inventada": f >= 0 and cer > UMBRAL_CER})
    return out
