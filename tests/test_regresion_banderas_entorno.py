"""Variables de entorno booleanas y numéricas: un solo criterio para las variables LEGERE_* booleanas y numéricas."""
from __future__ import annotations

import logging

import pytest

from legereocr import _entorno


@pytest.fixture(autouse=True)
def _limpio():
    _entorno._AVISADOS.clear()
    yield
    _entorno._AVISADOS.clear()


@pytest.mark.parametrize("valor", ["1", "true", "TRUE", " On ", "sí", "si", "yes"])
def test_booleano_activa(monkeypatch, valor):
    monkeypatch.setenv("LEGERE_X", valor)
    assert _entorno.booleano("LEGERE_X", False) is True


@pytest.mark.parametrize("valor", ["0", "false", "False", " OFF", "no", "No"])
def test_booleano_desactiva(monkeypatch, valor):
    monkeypatch.setenv("LEGERE_X", valor)
    assert _entorno.booleano("LEGERE_X", True) is False


def test_booleano_vacio_y_ausente_dan_defecto(monkeypatch):
    monkeypatch.delenv("LEGERE_X", raising=False)
    assert _entorno.booleano("LEGERE_X", True) is True
    monkeypatch.setenv("LEGERE_X", "  ")
    assert _entorno.booleano("LEGERE_X", False) is False


def test_booleano_invalido_avisa_una_vez(monkeypatch, caplog):
    monkeypatch.setenv("LEGERE_X", "quizas")
    with caplog.at_level(logging.WARNING, logger="legereocr.entorno"):
        assert _entorno.booleano("LEGERE_X", True) is True
        assert _entorno.booleano("LEGERE_X", True) is True
    assert len(caplog.records) == 1


def test_entero_y_real_validan_rango(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="legereocr.entorno"):
        for crudo in ("1.5", "abc", "-3"):
            monkeypatch.setenv("LEGERE_N", crudo)
            assert _entorno.entero("LEGERE_N", 7, minimo=0) == 7
        for crudo in ("nan", "inf", "-inf", "x", "9"):
            monkeypatch.setenv("LEGERE_R", crudo)
            assert _entorno.real("LEGERE_R", 0.5, minimo=0.0, maximo=1.0) == 0.5
    assert len(caplog.records) == 8
    monkeypatch.setenv("LEGERE_N", " 12 ")
    assert _entorno.entero("LEGERE_N", 7, minimo=0) == 12
    monkeypatch.setenv("LEGERE_R", "0.25")
    assert _entorno.real("LEGERE_R", 0.5, 0.0, 1.0) == 0.25


def test_interruptor_tri_estado(monkeypatch):
    monkeypatch.delenv("LEGERE_X", raising=False)
    assert _entorno.interruptor("LEGERE_X") is None
    for v, esperado in (("0", False), ("false", False), ("off", False), ("no", False), ("1", True), ("2", True)):
        monkeypatch.setenv("LEGERE_X", v)
        assert _entorno.interruptor("LEGERE_X") is esperado


@pytest.mark.parametrize("valor", ["false", "off", "no"])
def test_false_off_no_desactivan_lo_que_antes_activaban(monkeypatch, valor):
    from legereocr import api, blanco, idioma_auto
    from legereocr.pre import jpeg
    from legereocr.motores import giro
    for var, fn in (("LEGERE_BLANCO", blanco.activo), ("LEGERE_IDIOMA_AUTO", idioma_auto.activo),
                    ("LEGERE_JPEG", jpeg.activo if hasattr(jpeg, "activo") else None),
                    ("LEGERE_PRE", api._pre_activo)):
        if fn is None:
            continue
        monkeypatch.setenv(var, valor)
        assert fn() is False, var
        monkeypatch.setenv(var, "1")
        assert fn() is True, var
    monkeypatch.setenv("LEGERE_RELACIONES", valor)
    assert api._relaciones_activas(True) is False
    monkeypatch.setenv("LEGERE_TABLAS", valor)
    assert api._tablas_activas(True) is False
    monkeypatch.setenv("LEGERE_NIVEL2", valor)
    assert api._nivel2_activo(type("P", (), {})()) is False
    assert giro.__name__


@pytest.mark.parametrize("valor", ["false", "off", "no"])
def test_perfil_arena_y_int8_respetan_el_criterio(monkeypatch, valor):
    from legereocr import perfiles
    monkeypatch.setenv("LEGERE_ARENA", valor)
    perfil = perfiles.resolver_perfil("equilibrado", hw=perfiles.detectar_hardware())
    assert perfil.arena is False
    monkeypatch.setenv("LEGERE_ARENA", "true")
    perfil = perfiles.resolver_perfil("equilibrado", hw=perfiles.detectar_hardware())
    assert perfil.arena is True


def test_escalar_lado_y_banda_decimal_avisan_y_caen_al_defecto(monkeypatch, caplog):
    from legereocr import api
    monkeypatch.setenv("LEGERE_ESCALAR_LADO", "1.5")
    monkeypatch.setenv("LEGERE_ESCALAR_BANDA", "1.5")
    with caplog.at_level(logging.WARNING, logger="legereocr.entorno"):
        assert api._escalada_lado() == 0
        assert api._escalada_banda()[0] == 0
    assert any("LEGERE_ESCALAR_LADO" in r.getMessage() for r in caplog.records)
    assert any("LEGERE_ESCALAR_BANDA" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv("LEGERE_ESCALAR_LADO", "1600")
    monkeypatch.setenv("LEGERE_ESCALAR_BANDA", "800")
    assert api._escalada_lado() == 1600
    assert api._escalada_banda()[0] == 800


def test_valores_historicos_no_cambian(monkeypatch):
    from legereocr import blanco
    monkeypatch.delenv("LEGERE_BLANCO", raising=False)
    assert blanco.activo() is True
    monkeypatch.setenv("LEGERE_BLANCO", "0")
    assert blanco.activo() is False
    monkeypatch.setenv("LEGERE_BLANCO", "")
    assert blanco.activo() is True
