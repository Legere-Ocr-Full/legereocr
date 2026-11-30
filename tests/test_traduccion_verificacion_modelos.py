"""Verificación independiente con los modelos reales (slow): caracteres que el modelo no sabe escribir."""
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
    c = Path(base) / p.carpeta if base else modelos.carpeta_de(p, None)
    if [n for n in (*modelos.ONNX_INT8, "source.spm", "target.spm", "vocab.json") if not (c / n).is_file()]:
        pytest.skip(f"faltan los modelos de {par}")
    return c


@pytest.fixture(scope="module")
def es_en():
    with Traductor("es", "en", carpeta=_carpeta("es-en")) as t:
        yield t


@pytest.mark.parametrize("texto", [
    "El plazo es de 5–10 días hábiles.",
    "• Entregar el informe final. • Firmar el acta de inicio.",
    "Los pagos en € mensuales — según § 4 de la cláusula segunda.",
    "El valor del contrato © Entidad = pendiente <sin dato>.",
])
def test_sin_token_desconocido_en_la_salida(es_en, texto):
    r = es_en.traducir(texto)
    assert "⁇" not in r.texto
    for c in "•§€©–—<>=":
        if c in texto:
            assert c in r.texto
