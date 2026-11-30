"""Recibos: compuerta del reconocedor de apoyo, interruptores y degradación sin modelo (sin modelos ONNX)."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from legereocr import recibo_auto
from legereocr.api import Legere, ModelosFaltantesError
from legereocr.tipos import Linea


def _lin(texto: str) -> Linea:
    return Linea(texto=texto, caja=(0.0, 0.0, 100.0, 20.0), confianza=0.9, palabras=[])


def _ticket():
    piezas = ["TOTAL", "60,000", "CASH", "100,000", "CHANGE", "40,000", "ITEM A", "15.000", "ITEM B", "5.455",
              "Qty", "2", "TAX"]
    return [_lin(t) for t in piezas]


def _documento():
    return [_lin("El contratista se obliga a entregar los bienes descritos en la cláusula segunda de este contrato "
                 f"por valor de $ 1.250.000 en el plazo pactado {i}") for i in range(20)]


def test_ticket_dispara_y_documento_no():
    assert recibo_auto.dispara(_ticket())
    assert not recibo_auto.dispara(_documento())


def test_pocas_lineas_o_sin_importes_no_disparan():
    assert not recibo_auto.dispara(_ticket()[:4])
    assert not recibo_auto.dispara([_lin(t) for t in ["TOTAL", "CASH", "CHANGE", "ITEM", "TAX", "Qty", "A", "B", "C"]])
    assert not recibo_auto.dispara([])


def test_un_numero_de_pagina_o_una_fecha_no_es_importe():
    ind = recibo_auto.indicadores([_lin("Página 12"), _lin("2026-10-22"), _lin("NIT 900123456")])
    assert ind["importes"] == 0


def test_variable_de_entorno_apaga_y_cambia_el_rec(monkeypatch, tmp_path):
    monkeypatch.delenv("LEGERE_RECIBO_AUTO", raising=False)
    assert not Legere(modelos_dir=tmp_path)._auto_recibo          # opt-in
    monkeypatch.setenv("LEGERE_RECIBO_AUTO", "1")
    assert Legere(modelos_dir=tmp_path)._auto_recibo
    assert recibo_auto.clave_rec() == recibo_auto.REC_DEFECTO
    monkeypatch.setenv("LEGERE_RECIBO_REC", "rec_v6_medium")
    assert recibo_auto.clave_rec() == "rec_v6_medium"


def test_no_aplica_con_reconocedor_o_idioma_pedido(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_RECIBO_AUTO", "1")
    assert not Legere(rec_modelo="rec_latin", modelos_dir=tmp_path)._auto_recibo
    assert not Legere(idioma="es", modelos_dir=tmp_path)._auto_recibo


def test_pagina_corriente_no_toca_nada(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_RECIBO_AUTO", "1")
    lg = Legere(modelos_dir=tmp_path)
    assert lg._recibo_auto(None, {}, SimpleNamespace(todas=_documento())) is None
    assert lg._n_recibo_disparos == 0


def test_sin_modelo_se_queda_con_la_primera_pasada_y_avisa_una_vez(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("LEGERE_RECIBO_AUTO", "1")
    lg = Legere(modelos_dir=tmp_path)

    def sin_modelo():
        raise ModelosFaltantesError("sin red")
    lg._asegurar_hijo_recibo = sin_modelo
    intento = SimpleNamespace(todas=_ticket())
    with caplog.at_level(logging.WARNING, logger="legereocr.api"):
        assert lg._recibo_auto(None, {}, intento) is None
        assert lg._recibo_auto(None, {}, intento) is None     # ya desactivado el aviso: no repite
    assert sum("tickets" in r.message for r in caplog.records) == 1
