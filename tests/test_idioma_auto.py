"""Idioma automático por página: compuerta, margen del verificador y degradación sin modelo (sin modelos ONNX)."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from legereocr import idioma_auto
from legereocr.api import Legere, ModelosFaltantesError
from legereocr.tipos import Linea, Pagina


def _lin(texto: str, ancho: float = 400.0, alto: float = 40.0, conf: float = 0.9) -> Linea:
    return Linea(texto=texto, caja=(10.0, 10.0, 10.0 + ancho, 10.0 + alto), confianza=conf, palabras=[])


def _intento(lineas):
    return SimpleNamespace(todas=lineas)


def test_latino_normal_no_dispara():
    # ~2.5 caracteres por proporción de caja: texto latino corriente
    lineas = [_lin("x" * 25, ancho=400, alto=40) for _ in range(5)]
    assert idioma_auto.car_por_proporcion(lineas) == pytest.approx(2.5)
    assert not idioma_auto.dispara(lineas)


def test_cjk_leido_como_latino_dispara():
    # cajas anchas que el rec latino casi no lee
    lineas = [_lin("", ancho=600, alto=30, conf=0.2), _lin("ı", ancho=500, alto=30, conf=0.3)]
    assert idioma_auto.dispara(lineas)


def test_pagina_mixta_con_mucho_latin_y_formulas_dispara():
    # 1.3 caracteres por proporción: una página china con cifras y fórmulas (antes, con el umbral 1.2, no se veía)
    lineas = [_lin("x" * 13, ancho=400, alto=40) for _ in range(5)]
    assert idioma_auto.car_por_proporcion(lineas) == pytest.approx(1.3)
    assert idioma_auto.dispara(lineas)
    # y el latín más ralo medido (1.5) sigue sin disparar
    assert not idioma_auto.dispara([_lin("x" * 15, ancho=400, alto=40) for _ in range(5)])


def test_sin_lineas_no_dispara():
    assert not idioma_auto.dispara([])
    assert idioma_auto.car_por_proporcion([]) is None


def test_margen_y_piso_del_verificador():
    assert idioma_auto.gana_cjk(lat=10.0, cjk=100.0)
    assert not idioma_auto.gana_cjk(lat=100.0, cjk=120.0)       # no supera el margen
    assert not idioma_auto.gana_cjk(lat=0.0, cjk=5.0)           # bajo el piso absoluto (página casi vacía)


def test_cajas_a_verificar_toma_las_mas_anchas():
    lineas = [_lin("a", ancho=a) for a in range(50, 50 + 20 * 10, 10)]
    elegidas = idioma_auto.cajas_a_verificar(lineas)
    assert len(elegidas) == idioma_auto.MAX_CAJAS
    assert min(ln.caja[2] - ln.caja[0] for ln in elegidas) >= 50 + 12 * 10


def test_variable_de_entorno_apaga(monkeypatch):
    monkeypatch.setenv("LEGERE_IDIOMA_AUTO", "0")
    assert not idioma_auto.activo()
    assert not Legere(modelos_dir=".")._auto_cjk
    monkeypatch.delenv("LEGERE_IDIOMA_AUTO")
    assert idioma_auto.activo()


def test_no_aplica_con_idioma_pedido(tmp_path):
    assert Legere(modelos_dir=tmp_path)._auto_cjk
    assert not Legere(idioma="es", modelos_dir=tmp_path)._auto_cjk
    assert not Legere(rec_modelo="rec_latin", modelos_dir=tmp_path)._auto_cjk


def test_pagina_latina_no_toca_nada(tmp_path):
    lg = Legere(modelos_dir=tmp_path)
    assert lg._idioma_auto(None, {}, np.zeros((50, 50, 3), np.uint8), _intento([_lin("x" * 25)])) is None
    assert lg._n_idioma_disparos == 0


def test_sin_modelo_cjk_se_queda_latino_y_avisa_una_vez(tmp_path, caplog):
    lg = Legere(modelos_dir=tmp_path)

    def sin_modelo():
        raise ModelosFaltantesError("sin red")
    lg._asegurar_hijo_cjk = sin_modelo
    intento = _intento([_lin("", ancho=600, alto=30, conf=0.2)])
    with caplog.at_level(logging.WARNING, logger="legereocr.api"):
        assert lg._idioma_auto(None, {}, np.zeros((50, 50, 3), np.uint8), intento) is None
        assert lg._idioma_auto(None, {}, np.zeros((50, 50, 3), np.uint8), intento) is None
    assert sum("idioma automático desactivado" in r.message for r in caplog.records) == 1
    assert not lg._auto_cjk


def test_gana_el_cjk_reprocesa_con_el_hijo(tmp_path):
    lg = Legere(modelos_dir=tmp_path)
    leida = SimpleNamespace(texto="中" * 30, confianza=0.95)
    pagina = Pagina(indice=0, ancho=10, alto=10, lineas=[], transformacion=None)

    class Hijo:
        def _asegurar_motores(self):
            return (None, SimpleNamespace(reconocer=lambda img, cajas: [leida for _ in cajas]), None)

        def _pagina_ocr(self, cruda, base, hotwords):
            assert hotwords is None
            return pagina, "imagen"
    lg._asegurar_hijo_cjk = lambda: Hijo()
    intento = _intento([_lin("", ancho=600, alto=30, conf=0.2), _lin(".", ancho=500, alto=30, conf=0.3)])
    pag, img = lg._idioma_auto(object(), {}, np.zeros((50, 50, 3), np.uint8), intento)
    assert pag.idioma_detectado == "zh" and img == "imagen"
    assert pag.diagnostico["idioma_auto"]["puntaje_cjk"] > pag.diagnostico["idioma_auto"]["puntaje_latino"]


def test_pagina_sin_idioma_detectado_por_defecto():
    assert Pagina(indice=0, ancho=1, alto=1, lineas=[], transformacion=None).idioma_detectado is None


def _hijo_que_lee(texto: str, confianza: float = 0.95):
    leida = SimpleNamespace(texto=texto, confianza=confianza)

    class Hijo:
        def _asegurar_motores(self):
            return (None, SimpleNamespace(reconocer=lambda img, cajas: [leida for _ in cajas]), None)

        def _pagina_ocr(self, cruda, base, hotwords):
            raise AssertionError("no debía re-procesar la página")
    return Hijo()


def test_cirilico_leido_como_letras_latinas_por_el_cjk_no_gana(tmp_path):
    # el rec CJK transcribe cirílico/griego/hebreo como letras latinas parecidas con confianza alta: no es escritura CJK
    lg = Legere(modelos_dir=tmp_path)
    lg._asegurar_hijo_cjk = lambda: _hijo_que_lee("Cpok ncoeHn o3aenbcB CoctaBnet tpyab")
    intento = _intento([_lin("з", ancho=600, alto=30, conf=0.2), _lin(".", ancho=500, alto=30, conf=0.3)])
    assert lg._idioma_auto(object(), {}, np.zeros((50, 50, 3), np.uint8), intento) is None


def test_puntaje_cjk_solo_cuenta_escritura_cjk():
    assert idioma_auto.puntaje_cjk([("Cpok ncoeHn 123 αβγ", 0.9)]) == 0.0
    assert idioma_auto.puntaje_cjk([("中文かなカナ、", 0.5)]) == pytest.approx(3.5)
    assert idioma_auto.puntaje_cjk([(None, 0.9)]) == 0.0


def test_gana_cjk_exige_escritura_cjk_real_pero_no_recorta_el_total():
    assert not idioma_auto.gana_cjk(lat=3.0, cjk=200.0, cjk_escritura=0.0)       # letras latinas parecidas: no gana
    assert not idioma_auto.gana_cjk(lat=3.0, cjk=200.0, cjk_escritura=19.0)
    assert idioma_auto.gana_cjk(lat=110.0, cjk=190.0, cjk_escritura=25.0)        # formulario CJK lleno de cifras: sigue ganando
    assert idioma_auto.gana_cjk(lat=10.0, cjk=100.0)                             # sin el requisito (compatibilidad)
