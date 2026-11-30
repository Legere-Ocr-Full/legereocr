"""Cableado opt-in de fórmulas (``formulas=`` / ``LEGERE_FORMULAS``) y líneas de ``legere info``."""

import numpy as np
import pytest
from PIL import Image

from legereocr import Legere, ModelosFaltantesError
from legereocr.api import _formulas_activas
from legereocr.cli import _motor_efectivo, _texto_limite_contenedor, main
from legereocr.tipos import Formula, Linea, Pagina, Transformacion


class _Extractor:
    def __init__(self, hay=True):
        self.hay, self.vistas = hay, []

    def disponible(self):
        return self.hay

    def adjuntar(self, pagina, imagen):
        self.vistas.append(pagina.indice)
        pagina.formulas = [Formula(latex="x^2", caja=(0.0, 0.0, 5.0, 5.0), confianza=0.99)]


def _procesar(cruda, devolver_imagen=False, **_):
    pag = Pagina(indice=cruda.indice, ancho=40, alto=30,
                 lineas=[Linea(texto="a", caja=(0, 0, 5, 5), confianza=0.9, palabras=[])],
                 transformacion=Transformacion(), diagnostico={})
    return (pag, np.zeros((30, 40, 3), np.uint8)) if devolver_imagen else pag


@pytest.fixture
def legere(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_RELACIONES", "0")
    monkeypatch.delenv("LEGERE_FORMULAS", raising=False)
    lg = Legere(perfil="equilibrado", modelos_dir=tmp_path, workers=1)
    monkeypatch.setattr(lg, "_procesar_pagina", _procesar)
    yield lg
    lg.cerrar()


@pytest.fixture
def imagen(tmp_path):
    ruta = tmp_path / "p.png"
    Image.new("RGB", (40, 30), "white").save(ruta)
    return ruta


def test_interruptor_de_entorno(monkeypatch):
    monkeypatch.delenv("LEGERE_FORMULAS", raising=False)
    assert _formulas_activas(False) is False and _formulas_activas(True) is True
    monkeypatch.setenv("LEGERE_FORMULAS", "1")
    assert _formulas_activas(False) is True
    monkeypatch.setenv("LEGERE_FORMULAS", "0")
    assert _formulas_activas(True) is False


def test_apagado_por_defecto_no_toca_el_extractor(legere, imagen):
    legere._formulas = _Extractor()
    doc = legere.analizar(imagen)
    assert legere._formulas.vistas == [] and doc.paginas[0].formulas == []


def test_formulas_true_adjunta_y_env_lo_enciende(legere, imagen, monkeypatch):
    legere._formulas = _Extractor()
    assert legere.analizar(imagen, formulas=True).paginas[0].formulas[0].latex == "x^2"
    monkeypatch.setenv("LEGERE_FORMULAS", "1")
    assert legere.analizar(imagen).paginas[0].formulas
    assert legere._formulas.vistas == [0, 0]


def test_sin_modelo_falla_claro_antes_de_procesar(legere, imagen):
    legere._formulas = _Extractor(hay=False)
    with pytest.raises(ModelosFaltantesError, match="formulas.modelo"):
        legere.analizar(imagen, formulas=True)


def test_info_muestra_motor_y_contenedor(capsys):
    assert main(["info"]) == 0
    salida = capsys.readouterr().out
    assert "Motor ONNX:" in salida and "Contenedor:" in salida


def test_texto_motor_y_contenedor():
    class P:
        motor = "ort"
    assert _motor_efectivo(P()).startswith("onnxruntime")
    assert _texto_limite_contenedor(None) == "sin límite detectado"
    assert "2 hilos" in _texto_limite_contenedor({"hilos": 2, "ram_total_mb": 2048, "cpus_cgroup": 2})
