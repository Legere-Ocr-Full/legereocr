"""Traducción con los modelos reales (slow). Se salta si faltan sentencepiece o los ONNX del par.

Los ONNX se buscan en ``$LEGERE_MODELOS/traduccion/<modelo>/`` o, si se define, en ``$TRADUCCION_TEST_DIR/<modelo>/``.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow
pytest.importorskip("sentencepiece")

from legereocr.traduccion import modelos  # noqa: E402
from legereocr.traduccion.traductor import Traductor  # noqa: E402


def _carpeta(par: str) -> Path:
    p = modelos.PARES[par]
    base = os.environ.get("TRADUCCION_TEST_DIR")
    if base:
        c = Path(base) / p.carpeta
    else:
        c = modelos.carpeta_de(p, None)
    if [n for n in (*modelos.ONNX_INT8, "source.spm", "target.spm", "vocab.json") if not (c / n).is_file()]:
        pytest.skip(f"faltan los modelos de {par}")
    return c


@pytest.fixture(scope="module")
def es_en():
    with Traductor("es", "en", carpeta=_carpeta("es-en")) as t:
        yield t


@pytest.fixture(scope="module")
def en_es():
    from legereocr.dominios import es_legal
    with Traductor("en", "es", carpeta=_carpeta("en-es"), glosario=es_legal.glosario_traduccion("en", "es")) as t:
        yield t


def test_es_en_conserva_cifras(es_en):
    r = es_en.traducir("El contrato 202600000926 se firmó el 12/03/2026 por $1.500.000, según el artículo 4(1).")
    assert r.estado == "ok"
    for ficha in ("202600000926", "12/03/2026", "$1.500.000", "4(1)"):
        assert ficha in r.texto
    assert "contract" in r.texto.lower()


def test_es_en_mayusculas(es_en):
    r = es_en.traducir("ACTA DE LIQUIDACIÓN")
    assert r.texto == r.texto.upper() and r.texto.strip()


def test_en_es_glosario_y_cifras(en_es):
    r = en_es.traducir("The start record shall be signed within 15 days. The performance bond covers 10% of the price.")
    assert "acta de inicio" in r.texto.lower() and "garantía de cumplimiento" in r.texto.lower()
    assert "15" in r.texto and "10%" in r.texto


def test_entrada_hostil_no_cuelga(es_en):
    import time
    t0 = time.perf_counter()
    r = es_en.traducir("palabra " * 600)
    assert r.estado in ("sin_marcas", "ok", "presupuesto") and time.perf_counter() - t0 < 600
