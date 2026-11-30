"""Docstrings, tipos y pares en inglés (regresiones)."""

import numpy as np
import pytest

from legereocr._ingles import claves_a_espanol_json, traducir_claves
from legereocr.anclaje import documento_desde_dict
from legereocr.compat.paddle import PaddleOCR


def test_inverso_json_no_traduce_los_dicts_libres():
    """Encabezados de tabla, ``calidad`` y claves de ``resultados`` son DATOS (aunque se llamen como una clave
    inglesa del glosario): la vuelta a español no los toca."""
    en = {"tables": [{"records": [{"value": 1, "text": "a", "total": 2}]}],
          "quality": {"pages": 1, "lines": 2},
          "results": {"value": {"status": "exacto"}}}
    es = claves_a_espanol_json(en)
    assert es["tablas"][0]["registros"] == [{"value": 1, "text": "a", "total": 2}]
    assert es["calidad"] == {"pages": 1, "lines": 2}
    assert es["resultados"] == {"value": {"estado": "exacto"}}
    assert traducir_claves(es, "en") == en


def test_documento_desde_dict_en_con_diagnostico_libre():
    datos = {"pages": [{"lines": [{"text": "x", "box": [0, 0, 1, 1]}], "diagnostics": {"pages": 3}}]}
    doc = documento_desde_dict(datos)
    assert doc.paginas[0].diagnostico == {"pages": 3}


@pytest.mark.parametrize("pagina", [
    {"transformacion": [1]}, {"transformacion": "x"}, {"ancho": None}, {"ancho": float("inf")},
    {"indice": None}, {"transformacion": {"rotacion": None}},
])
def test_documento_desde_dict_malformado_lanza_valueerror(pagina):
    datos = {"paginas": [{"lineas": [{"texto": "a", "caja": [0, 0, 1, 1]}], **pagina}]}
    with pytest.raises(ValueError):
        documento_desde_dict(datos)


@pytest.mark.parametrize("linea", [
    {"texto": "a", "caja": [0, 0, 1, 1], "confianza": None},
    {"texto": "a", "caja": [None, 0, 1, 1]},
    {"texto": "a", "caja": [0, 0, 1, 1], "palabras": 5},
    {"texto": "a", "caja": [0, 0, 1, 1], "orden": None},
])
def test_documento_desde_dict_linea_malformada_lanza_valueerror(linea):
    with pytest.raises(ValueError):
        documento_desde_dict({"paginas": [{"lineas": [linea]}]})


@pytest.mark.parametrize("imagen", [np.zeros((5, 5, 2), np.uint8), np.zeros((5, 5), bool)])
def test_compat_paddle_ndarray_invalido_lanza_valueerror(imagen):
    ocr = PaddleOCR.__new__(PaddleOCR)          # no necesita motor: falla antes del OCR
    with pytest.raises(ValueError):
        ocr._predecir_array(imagen)
