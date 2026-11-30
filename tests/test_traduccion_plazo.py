"""Tope de costo de la traducción (cap proporcional y plazo)."""
from __future__ import annotations

import math
import time

import pytest

from legereocr import limites
from legereocr.traduccion import marian
from legereocr.traduccion import traductor as trad_mod
from legereocr.traduccion.marian import PlazoVencido

from tests.test_traduccion_modulo import _traductor


# ------------------------------- tope de costo -------------------------------

def test_cap_de_salida_proporcional_a_la_fuente(monkeypatch):
    visto = []

    class _M(marian.Marian):
        def __init__(self):
            pass

        def ids(self, texto):
            return [5] * 20

        def _codificar(self, ids):
            return len(ids) + 1, None, None

        def _voraz(self, m, h, maxlen):
            visto.append(maxlen)
            return []

        def texto(self, ids):
            return ""

    _M().traducir_varios("x", beam=1)
    esperado = min(marian.MAX_TOKENS_SALIDA, math.ceil(marian.FACTOR_SALIDA * 21) + marian.CONSTANTE_SALIDA)
    assert visto == [esperado] and esperado < marian.MAX_TOKENS_SALIDA


def test_plazo_vencido_deja_el_original_con_estado_tiempo():
    def lenta(texto):
        raise PlazoVencido()

    t = _traductor(lenta)
    t.plazo_segmento = 5.0
    r = t.traducir("El contratista entregará el informe.")
    assert (r.estado, r.texto) == ("tiempo", "El contratista entregará el informe.")
    assert t.mt.limite is None and not t._cache          # no se cachea: depende de la carga


def test_plazo_se_arma_y_se_apaga_por_segmento():
    plazos = []

    def fn(texto):
        plazos.append(t.mt.limite)
        return [texto]

    t = _traductor(fn)
    t.plazo_segmento = 30.0
    t.traducir("Hola mundo.")
    assert plazos[0] is not None and plazos[0] - time.perf_counter() <= 30.0
    t.plazo_segmento = 0.0
    t.traducir("Otro texto distinto.")
    assert plazos[-1] is None


def test_marian_vigila_el_reloj_dentro_del_bucle():
    m = marian.Marian.__new__(marian.Marian)
    m.limite = time.perf_counter() - 1
    with pytest.raises(PlazoVencido):
        m._vigilar()
    m.limite = None
    m._vigilar()


def test_variable_de_plazo(monkeypatch):
    monkeypatch.delenv(trad_mod.VAR_MAX_SEG, raising=False)
    assert limites._entero_no_negativo(trad_mod.VAR_MAX_SEG, trad_mod.PLAZO_SEGMENTO) == 60
    monkeypatch.setenv(trad_mod.VAR_MAX_SEG, "0")
    assert limites._entero_no_negativo(trad_mod.VAR_MAX_SEG, trad_mod.PLAZO_SEGMENTO) == 0
    monkeypatch.setenv(trad_mod.VAR_MAX_SEG, "12")
    assert limites._entero_no_negativo(trad_mod.VAR_MAX_SEG, trad_mod.PLAZO_SEGMENTO) == 12
