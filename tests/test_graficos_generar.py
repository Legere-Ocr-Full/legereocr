"""Pruebas del generador del banco de gráficos (benchmark/graficos/generar.py)."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")  # el generador del banco dibuja con matplotlib (fuera de los extras de la suite)
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "benchmark" / "graficos"))

import generar as G  # noqa: E402


def test_especificar_es_reproducible():
    assert G.especificar(7, 0) == G.especificar(7, 0)
    assert G.especificar(7, 0) != G.especificar(7, 1)


def test_sectores_suman_cien():
    for i in range(60):
        e = G.especificar(i, 3)
        if e["tipo"] == "sectores":
            assert abs(sum(e["series"][""]) - 100.0) < 1e-6
            assert min(e["series"][""]) > 0


def test_generar_pequeno(tmp_path):
    banco = G.generar(12, 0, tmp_path)
    assert len(banco) == 12
    assert (tmp_path / "verdad.json").exists()
    for e in banco:
        assert (tmp_path / e["archivo"]).exists()
        assert len(e["tabla"]) == len(e["categorias"]) * len(e["series"])
        x0, y0, x1, y1 = e["geometria"]["caja"]
        assert x1 > x0 and y1 > y0


def test_fmt_es():
    assert G.fmt_es(1234.5, 1, True) == "1.234,5"
    assert G.fmt_es(1234.5, 1, False) == "1234,5"
