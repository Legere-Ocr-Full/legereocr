"""Orden de lectura y segmentación geométrica de la capa nativa (ingesta/orden_nativo).

PDFs sintéticos con el texto emitido en desorden (como los contratos tabulares reales):
la salida debe leerse por filas visuales y los pares etiqueta→valor quedar contiguos.
"""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

from legereocr import Legere
from legereocr.ingesta.orden_nativo import ordenar_lineas_nativas
from legereocr.ingesta.pdf import LineaNativa, PalabraNativa, iterar_paginas_pdf

_RUTA_SINT = Path(__file__).resolve().parents[1] / "benchmark" / "nativo" / "sintetico.py"
_spec = importlib.util.spec_from_file_location("sintetico_nativo", _RUTA_SINT)
sint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sint)


def _pdf(ruta, modo, caso="form", semilla=3):
    rng = random.Random(semilla)
    if caso == "form":
        ops, gt, _ = sint.pagina_form(rng, modo)
    else:
        ops, gt, _ = sint.pagina_tabla(rng, modo, True)
    sint.escribir_pdf(ruta, [ops])
    return gt


def _texto_pagina(ruta):
    ocr = Legere(perfil="minimo", modelos_dir=ruta.parent / "sin_modelos", workers=1)
    return ocr.analizar(ruta).paginas[0]


@pytest.mark.parametrize("modo", ["natural", "barajado", "columnas"])
def test_formulario_desordenado_deja_los_pares_contiguos(tmp_path, modo):
    gt = _pdf(tmp_path / "f.pdf", modo)
    pagina = _texto_pagina(tmp_path / "f.pdf")
    assert pagina.origen_texto == "nativo"
    texto = " ".join(ln.texto for ln in pagina.lineas)
    for etiqueta, valor in gt["pares"]:
        assert f"{etiqueta}: {valor}" in texto, (etiqueta, valor)


@pytest.mark.parametrize("modo", ["barajado", "columnas"])
def test_filas_de_tabla_se_leen_completas(tmp_path, modo):
    gt = _pdf(tmp_path / "t.pdf", modo, caso="tabla")
    pagina = _texto_pagina(tmp_path / "t.pdf")
    texto = " ".join(ln.texto for ln in pagina.lineas)
    por_fila: dict = {}
    for c in gt["tablas"][0]["celdas"]:
        por_fila.setdefault(c["fila"], {})[c["col"]] = c["texto"]
    for fila in por_fila.values():
        assert " ".join(fila[c] for c in sorted(fila)) in texto


def test_no_se_pierde_ninguna_palabra(tmp_path):
    _pdf(tmp_path / "f.pdf", "barajado")
    crudo = next(iter(iterar_paginas_pdf(tmp_path / "f.pdf")))
    originales = sorted(crudo.texto_nativo.split())
    nuevas = sorted(p for ln in crudo.lineas_nativas for p in ln.texto.split())
    assert nuevas == originales


def test_pagina_ordenada_queda_identica():
    def pal(t, x0, y0, x1, y1):
        return PalabraNativa(texto=t, caja_pt=(x0, y0, x1, y1))
    a = LineaNativa("uno dos", (10, 10, 60, 20),
                    (pal("uno", 10, 10, 30, 20), pal("dos", 34, 10, 60, 20)))
    b = LineaNativa("tres", (10, 30, 40, 40), (pal("tres", 10, 30, 40, 40),))
    assert ordenar_lineas_nativas([a, b], 200, 200) == [a, b]


def test_palabra_sin_caja_deja_la_entrada_intacta():
    a = LineaNativa("uno dos", (10, 10, 30, 20),
                    (PalabraNativa("uno", (10, 10, 30, 20)),))
    b = LineaNativa("tres", (10, 30, 40, 40), (PalabraNativa("tres", (10, 30, 40, 40)),))
    assert ordenar_lineas_nativas([b, a], 200, 200) == [b, a]
