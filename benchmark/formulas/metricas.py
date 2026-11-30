r"""Métricas de fórmulas compartidas por los medidores: edit distance normalizada, exactitud y BLEU-4.

La normalización es propia y mínima (el evaluador oficial de OmniDocBench usa una más elaborada; las cifras
oficiales salen de ``benchmark/externos/correr.py``): quita delimitadores ``$$``, espacios, llaves,
``\left/\right`` y estilos de fuente, para no castigar diferencias de escritura equivalentes.
"""

from __future__ import annotations

import math
import re
from collections import Counter


def normalizar(latex: str) -> str:
    s = latex.strip()
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    s = re.sub(r"^\\\[|\\\]$", "", s).strip()
    s = re.sub(r"\\(left|right|displaystyle|,|;|!|quad|qquad)\b", "", s)
    s = re.sub(r"\\(mathrm|mathbf|mathit|text|operatorname|boldsymbol|bf|rm|it)\b", "", s)
    s = s.replace("\\{", "LBRACE").replace("\\}", "RBRACE")
    s = re.sub(r"[\s{}]", "", s)
    return s


def ed_normalizada(pred: str, gt: str) -> float:
    """Levenshtein / longitud mayor (0 = idéntico, 1 = nada en común)."""
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.distance(pred, gt) / max(len(pred), len(gt), 1)


def tokens(s: str) -> list[str]:
    return re.findall(r"\\[A-Za-z]+|\\.|[A-Za-z]|\d|\S", s)


def bleu4(pred: str, gt: str) -> float:
    p, g = tokens(pred), tokens(gt)
    if not p or not g:
        return 0.0
    logs = []
    for n in range(1, 5):
        cp = Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1))
        cg = Counter(tuple(g[i:i + n]) for i in range(len(g) - n + 1))
        tot = sum(cp.values())
        if tot == 0:
            return 0.0
        ok = sum(min(c, cg[k]) for k, c in cp.items())
        logs.append(math.log(ok / tot) if ok else math.log(1e-9))
    bp = min(1.0, math.exp(1 - len(g) / len(p)))
    return bp * math.exp(sum(logs) / 4)


def resumir(filas: list[dict]) -> dict:
    import numpy as np

    n = len(filas)
    return {
        "n": n,
        "ed_media": round(sum(f["ed"] for f in filas) / n, 4),
        "ed_mediana": round(float(np.median([f["ed"] for f in filas])), 4),
        "bleu_medio": round(sum(f["bleu"] for f in filas) / n, 4),
        "exactas": sum(f["exacto"] for f in filas),
        "seg_mediana": round(float(np.median([f["seg"] for f in filas])), 3),
        "seg_media": round(sum(f["seg"] for f in filas) / n, 3),
        "seg_p90": round(float(np.percentile([f["seg"] for f in filas], 90)), 3),
    }
