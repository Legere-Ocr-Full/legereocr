"""Regresiones de funciones especiales (casillas, sellos, fórmulas, traducción, dominio, VLM)."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _malla(n: int, lado: int = 18, sep: int = 8) -> np.ndarray:
    tam = n * (lado + sep) + 40
    im = np.full((tam, tam), 255, np.uint8)
    for i in range(n):
        for j in range(n):
            x, y = 20 + i * (lado + sep), 20 + j * (lado + sep)
            cv2.rectangle(im, (x, y), (x + lado, y + lado), 0, 1)
    return im


def test_casillas_pagina_llena_no_es_cuadratica(monkeypatch):
    """La exclusión de solapados mira solo las cajas vecinas: comparaciones ~lineales, no n^2."""
    from legereocr import casillas

    llamadas = [0]
    original = casillas._iou

    def contar(a, b):
        llamadas[0] += 1
        return original(a, b)

    monkeypatch.setattr(casillas, "_iou", contar)
    res = casillas.detectar_casillas(_malla(20))
    assert len(res) == 400
    assert llamadas[0] < 400 * 40          # antes: ~80 000


def test_sellos_imagen_vacia_no_lanza():
    from legereocr.sellos import localizar_sellos

    assert localizar_sellos(np.zeros((0, 0, 3), np.uint8)) == []
    assert localizar_sellos(np.zeros((0, 5), np.uint8)) == []


@pytest.mark.parametrize("latex,esperado", [
    (r"\$5 + x", r"\$5 + x"),            # ya escapado: no se duplica la barra
    (r"a$b", r"a\$b"),
    (r"a\\$b", r"a\\\$b"),               # «\\» es salto de línea: el $ sigue sin escapar
    ("$$", r"\$\$"),
])
def test_latex_md_no_rompe_el_dolar_escapado(latex, esperado):
    from legereocr.salidas.markdown import _latex_md

    assert _latex_md(latex) == esperado


def test_monto_con_miles_de_digitos_no_lanza():
    from legereocr import dominios

    es_legal = dominios.obtener("es-legal")
    assert not es_legal.VALIDADORES["monto"]("9" * 5000)
    c = es_legal.corregir_campo("monto", "9" * 5000)
    assert c.valido is False and c.texto == "9" * 5000


def test_vlm_url_con_salto_de_linea_no_filtra_la_clave():
    from legereocr.consenso.vlm import ClienteVLM, _sin_credenciales

    assert "secreto" not in _sin_credenciales("http://u\nser:secreto@h:1/x")
    with pytest.raises(ValueError) as e:
        ClienteVLM("http://u\nser:secreto@localhost:9")
    assert "secreto" not in str(e.value)


def test_glosario_pluraliza_segun_el_idioma_de_destino():
    from legereocr.traduccion.proteccion import Glosario, pluralizar, proteger, restaurar

    assert pluralizar("garantía de cumplimiento") == "garantías de cumplimiento"
    assert pluralizar("performance bond", "en") == "performance bonds"
    assert pluralizar("bond of performance", "en") == "bonds of performance"
    assert pluralizar("policy", "en") == "policies"
    g = Glosario({"contrato": "contract"})
    marcado, piezas = proteger("Los contratos 5", glosario=g, destino="en")
    assert restaurar(marcado, piezas)[0].endswith("contracts 5")


def test_traductor_cerrado_lanza_error_tipado():
    from test_traduccion_modulo import _traductor

    from legereocr.traduccion.marian import ErrorTraduccion

    t = _traductor(lambda x: [x])
    t.cerrar()
    with pytest.raises(ErrorTraduccion):
        t.traducir("hola 3")
