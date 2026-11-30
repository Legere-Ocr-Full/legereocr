"""Similitud de texto con rapidfuzz (dependencia base) y un respaldo EXACTO para instalaciones rotas.

``fuzz.ratio`` (Indel/LCS) es el resultado de referencia. Si ``rapidfuzz`` no se puede importar, se avisa UNA vez
por proceso y el respaldo da el MISMO número: la subsecuencia común más larga se calcula con vectores de bits (los
enteros de Python), una pasada por carácter con operaciones sobre todo el texto a la vez, sin ``difflib`` (que es
cuadrático y puntúa distinto). ``distancia_normalizada`` (renglones cortos) sigue con programación dinámica acotada.
"""
from __future__ import annotations

import logging
import threading

_log = logging.getLogger("legereocr.texto_difuso")
TOPE_RESPALDO = 1500        # caracteres que compara la distancia de Levenshtein del respaldo (renglones cortos)
_aviso_dado = False
_cerrojo = threading.Lock()


def _rapidfuzz():
    try:
        import rapidfuzz
        return rapidfuzz
    except ImportError:
        _avisar()
        return None


def _avisar() -> None:
    global _aviso_dado
    with _cerrojo:
        if _aviso_dado:
            return
        _aviso_dado = True
    _log.warning("rapidfuzz no está instalado (es dependencia base de legereocr): la comparación de texto usa un "
                 "respaldo en Python puro (mismo resultado, más lento). Reinstale con «pip install rapidfuzz».")


def _lcs(a: str, b: str) -> int:
    """Largo de la subsecuencia común más larga (Hyyrö; los enteros de Python como vectores de bits)."""
    if len(a) > len(b):
        a, b = b, a
    n = len(a)
    if n == 0:
        return 0
    mascara = (1 << n) - 1
    coincide: dict[str, int] = {}
    for i, c in enumerate(a):
        coincide[c] = coincide.get(c, 0) | (1 << i)
    v = mascara
    for c in b:
        m = coincide.get(c)
        if m:
            u = v & m
            v = ((v + u) | (v - u)) & mascara
    return n - v.bit_count()


def _ratio_respaldo(a: str, b: str) -> float:
    """``fuzz.ratio / 100`` sin rapidfuzz: 1 - Indel/(|a|+|b|), con Indel = |a|+|b| - 2·LCS."""
    total = len(a) + len(b)
    if total == 0:
        return 1.0
    return 1.0 - (total - 2 * _lcs(a, b)) / total


def similitud(a: str, b: str) -> float:
    """Similitud 0..1 (Indel normalizada de rapidfuzz; sin él, el respaldo exacto da el mismo número)."""
    rf = _rapidfuzz()
    if rf is not None:
        from rapidfuzz import fuzz
        return fuzz.ratio(a, b) / 100.0
    return _ratio_respaldo(a, b)


def distancia_normalizada(a: str, b: str) -> float:
    """Distancia de Levenshtein normalizada 0..1 (para renglones cortos; el respaldo es DP puro de Python)."""
    rf = _rapidfuzz()
    if rf is not None:
        from rapidfuzz.distance import Levenshtein
        return float(Levenshtein.normalized_distance(a, b))
    a, b = a[:TOPE_RESPALDO], b[:TOPE_RESPALDO]
    if not a and not b:
        return 0.0
    previa = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        act = [i]
        for j, cb in enumerate(b, 1):
            act.append(min(previa[j] + 1, act[j - 1] + 1, previa[j - 1] + (ca != cb)))
        previa = act
    return previa[-1] / max(len(a), len(b))
