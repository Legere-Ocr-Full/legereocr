"""Arnés de unión entre páginas (benchmark/union): verdad desde el PDF y métricas, sin modelos ni LibreOffice."""
import importlib.util
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "benchmark" / "word_excel"))


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(f"union_{nombre}", RAIZ / "benchmark" / "union" / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _w(t):
    return {"t": t, "caja": [0, 0, 10, 10]}


def test_verdad_detecta_tabla_y_parrafo_partidos():
    gen = _cargar("generar")
    ext = {"paginas": [
        {"palabras": [_w("A001"), _w("A002"), _w("Punto01:"), _w("Punto02:"), _w("Ref01."), _w("B001")]},
        {"palabras": [_w("A003"), _w("Ref02.")]},
        {"palabras": [_w("B002")]},
    ]}
    v = gen.verdad_desde_pdf(ext, {})
    assert v["saltos"][0] == {"salto": 0, "tabla_partida": True, "parrafo_partido": True}
    assert v["saltos"][1]["tabla_partida"] is False and v["saltos"][1]["parrafo_partido"] is False
    assert v["tabla_paginas"] == {"A": [0, 1], "B": [0, 2]}


def test_precision_y_recall():
    cor = _cargar("correr")
    assert cor.pr(8, 2, 0) == (0.8, 1.0)
    assert cor.pr(0, 0, 0) == (None, None)
    assert cor.f(None) == "n/a" and cor.f(0.5) == "0.50"


def test_medir_cuenta_por_salto(tmp_path):
    cor = _cargar("correr")
    import json
    verdad = tmp_path / "v.json"
    verdad.write_text(json.dumps({"saltos": [{"salto": 0, "tabla_partida": True, "parrafo_partido": False},
                                              {"salto": 1, "tabla_partida": False, "parrafo_partido": False}]}))
    man = [{"id": "d", "caso": "c", "verdad": str(verdad)}]
    legere = {"d|limpio": {"tabla": [0], "parrafo": []}}
    paddle = {"d|limpio": {"tabla": [0, 1], "parrafo": [0]}}
    c = cor.medir(man, legere, paddle, ["limpio"], None)
    assert dict(c[("legere", "tabla", "c", "limpio")]) == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}
    assert c[("paddle", "tabla", "c", "limpio")]["fp"] == 1 and c[("paddle", "parrafo", "c", "limpio")]["fp"] == 1
