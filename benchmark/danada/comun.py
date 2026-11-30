"""Utilidades del trabajo de páginas dañadas: corpus GT por ruta absoluta, partición ajuste/prueba, CER pareado."""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

CORPUS = Path(os.environ["LEGERE_CORPUS_GT"])   # corpus GT del repo (benchmark/fase0/corpus); sin valor por defecto
AQUI = Path(__file__).resolve().parent
WT = AQUI.parents[1]
sys.path.insert(0, str(WT / "benchmark" / "fase0"))
import metricas  # noqa: E402
from rapidfuzz.distance.Levenshtein import distance as _dist  # noqa: E402

SALIDAS = AQUI / "resultados"          # gitignorado dentro de benchmark/?  (se versionan solo conteos)


def manifest() -> dict:
    return json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))


def ids() -> list[str]:
    return [i["id"] for i in manifest()["items"]]


def gt(id_: str) -> str:
    for it in manifest()["items"]:
        if it["id"] == id_:
            return (CORPUS / it["gt"]).read_text(encoding="utf-8")
    raise KeyError(id_)


def ruta(id_: str, variante: str) -> Path:
    for it in manifest()["items"]:
        if it["id"] == id_:
            return CORPUS / it["variantes"][variante]["archivo"]
    raise KeyError(id_)


def particion(semilla: int = 42) -> tuple[list[str], list[str]]:
    """(ajuste, prueba): ~mitad por base, semilla fija. Se afina SOLO sobre ajuste."""
    todos = sorted(ids())
    r = random.Random(semilla)
    r.shuffle(todos)
    mitad = (len(todos) + 1) // 2
    return sorted(todos[:mitad]), sorted(todos[mitad:])


def plano(t: str) -> str:
    return " ".join(metricas.normalizar_lineas(t))


def dist(id_: str, texto: str) -> tuple[int, int]:
    g = plano(gt(id_))
    return _dist(g, plano(texto)), max(1, len(g))


def cer_micro(d: dict[str, tuple[int, int]], claves=None) -> float:
    ks = list(claves if claves is not None else d)
    return sum(d[k][0] for k in ks) / max(1, sum(d[k][1] for k in ks))


def delta_ic(a: dict, b: dict, claves=None, n=2000, semilla=42) -> tuple[float, float, float]:
    """cer(a)-cer(b) con IC95 bootstrap pareado por base."""
    ks = sorted(set(a) & set(b)) if claves is None else sorted(claves)
    rng = np.random.default_rng(semilla)
    A = np.array([a[k] for k in ks], float)
    B = np.array([b[k] for k in ks], float)
    obs = A[:, 0].sum() / A[:, 1].sum() - B[:, 0].sum() / B[:, 1].sum()
    idx = rng.integers(0, len(ks), size=(n, len(ks)))
    da = A[idx, 0].sum(1) / A[idx, 1].sum(1) - B[idx, 0].sum(1) / B[idx, 1].sum(1)
    return float(obs), float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))
