"""Regresiones de la API (sintéticas, sin modelos)."""
import json

import numpy as np
import pytest

from legereocr import Legere, cli
from legereocr.compat.paddle import PaddleOCR


def test_ubicar_umbral_invalido_es_error_de_uso_antes_del_ocr(tmp_path):
    doc = tmp_path / "doc.json"
    doc.write_text(json.dumps({"paginas": [{"lineas": [{"texto": "202600000926"}]}]}), encoding="utf-8")
    for umbral in ("2", "-1", "0", "nan", "inf"):
        codigo = cli.main(["ubicar", str(doc), "--valor", "202600000926", "--umbral", umbral])
        assert codigo == cli.CODIGO_USO, umbral
    ext = tmp_path / "e.json"
    ext.write_text('{"a": "202600000926"}', encoding="utf-8")
    assert cli.main(["ubicar", str(doc), "--extraccion", str(ext), "--umbral", "2"]) == cli.CODIGO_USO
    assert cli.main(["ubicar", str(doc), "--valor", "202600000926", "--umbral", "1"]) == cli.CODIGO_OK


def test_umbral_confianza_nan_se_rechaza_en_legere():
    with pytest.raises(ValueError, match="NaN"):
        Legere(perfil="minimo", umbral_confianza=float("nan"))


def test_compat_paddle_ignora_umbral_no_finito():
    for clave in ("text_rec_score_thresh", "drop_score"):
        motor = PaddleOCR(**{clave: float("nan")})
        assert motor.legere.perfil.umbral_confianza == 0.5
    assert PaddleOCR(text_rec_score_thresh=0.7).legere.perfil.umbral_confianza == 0.7


@pytest.mark.parametrize("forma", [(0, 0, 3), (0, 10), (5, 0, 3), (2, 2, 3, 1)])
def test_compat_paddle_ndarray_invalido_lanza_valueerror(forma):
    with pytest.raises(ValueError, match="ndarray"):
        PaddleOCR().predict(np.zeros(forma, np.uint8))
