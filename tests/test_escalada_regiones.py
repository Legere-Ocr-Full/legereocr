"""Geometria de la escalada por regiones (sin modelos)."""

from __future__ import annotations

import pytest

from legereocr import escalada_regiones as er
from legereocr.api import _escalada_modo, _trasladar_linea
from legereocr.tipos import Linea, Palabra


def _filas(n, h=40, sep=60, ancho=1000):
    return [(100.0, 100.0 + i * sep, float(ancho - 100), 100.0 + i * sep + h) for i in range(n)]


def test_sin_malas_no_hay_regiones():
    assert er.regiones_de_lineas(_filas(5), [], 1000, 1000) == []


def test_una_linea_mala_region_acotada_y_con_lineas_enteras():
    cajas = _filas(10)
    regs = er.regiones_de_lineas(cajas, [4], 1000, 1000, margen_v=1.0, margen_h=1.0)
    assert len(regs) == 1
    r = regs[0]
    # contiene entera la linea mala y las vecinas que el margen corta
    for c in cajas:
        corta = c[0] < r[2] and r[0] < c[2] and c[1] < r[3] and r[1] < c[3]
        if corta:
            assert c[0] >= r[0] and c[1] >= r[1] and c[2] <= r[2] and c[3] <= r[3]
    assert er.fraccion_area(regs, 1000, 1000) < 0.5


def test_regiones_lejanas_quedan_separadas_y_las_cercanas_se_funden():
    cajas = _filas(30, sep=60)
    lejos = er.regiones_de_lineas(cajas, [2, 25], 1000, 2000)
    assert len(lejos) == 2
    cerca = er.regiones_de_lineas(cajas, [10, 11], 1000, 2000)
    assert len(cerca) == 1


def test_region_minima():
    regs = er.regiones_de_lineas([(500.0, 500.0, 520.0, 510.0)], [0], 2000, 2000, minimo=192)
    r = regs[0]
    assert r[2] - r[0] >= 192 and r[3] - r[1] >= 192


def test_indices_dentro_por_centro():
    cajas = [(0.0, 0.0, 10.0, 10.0), (100.0, 100.0, 110.0, 110.0)]
    assert er.indices_dentro(cajas, (0.0, 0.0, 50.0, 50.0)) == [0]


def test_trasladar_linea_mueve_caja_y_palabras():
    ln = Linea(texto="a b", caja=(1.0, 2.0, 11.0, 12.0), confianza=0.9,
               palabras=[Palabra("a", (1.0, 2.0, 5.0, 12.0), 0.9)])
    r = _trasladar_linea(ln, 100, 200)
    assert r.caja == (101.0, 202.0, 111.0, 212.0)
    assert r.palabras[0].caja == (101.0, 202.0, 105.0, 212.0)
    assert ln.caja == (1.0, 2.0, 11.0, 12.0)      # no muta la original


def test_modo_por_entorno(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.delenv("LEGERE_ESCALAR_MODO", raising=False)
    assert _escalada_modo(SimpleNamespace()) == "pagina"
    assert _escalada_modo(SimpleNamespace(escalar_modo="regiones")) == "regiones"
    monkeypatch.setenv("LEGERE_ESCALAR_MODO", "regiones")
    assert _escalada_modo(SimpleNamespace()) == "regiones"
    monkeypatch.setenv("LEGERE_ESCALAR_MODO", "basura")
    assert _escalada_modo(SimpleNamespace()) == "pagina"


# ---------------------------- flujo con motores falsos ----------------------------

import numpy as np  # noqa: E402

import legereocr.api as api  # noqa: E402
from legereocr import Legere  # noqa: E402
from legereocr.api import _escalada_compuerta, _escalada_dispara, _IntentoOcr  # noqa: E402
from types import SimpleNamespace  # noqa: E402


def _ln(texto, caja, conf=0.95):
    return Linea(texto=texto, caja=caja, confianza=conf, palabras=[])


def _intento(lineas, n_dudosas=0, n_baja=0):
    return _IntentoOcr(todas=lineas, n_dudosas=n_dudosas, n_volteadas=0, reocr={"n_reocr_rescatadas": 0},
                       limite_det=960, resumen={"prop_conf_baja": n_baja / max(1, len(lineas)), "n_conf_baja": n_baja,
                                                "confianza_media": 0.9})


def test_compuerta_solape_dispara_solo_con_solape_y_lineas_flojas(monkeypatch):
    monkeypatch.delenv("LEGERE_ESCALAR_COMPUERTA", raising=False)
    monkeypatch.delenv("LEGERE_ESCALAR_SOLAPE", raising=False)
    perfil = SimpleNamespace(escalar_compuerta="solape", escalar_solape=0.3)
    pisadas = [_ln("a", (0, 0, 100, 40)), _ln("b", (0, 20, 100, 60)), _ln("c", (0, 200, 100, 240))]
    limpias = [_ln("a", (0, 0, 100, 40)), _ln("b", (0, 100, 100, 140))]
    assert _escalada_dispara(perfil, _intento(pisadas, n_baja=1), 0.3, 0.07)[0] is True
    assert _escalada_dispara(perfil, _intento(pisadas, n_baja=0), 0.0, 0.07)[0] is False      # sin lineas flojas
    assert _escalada_dispara(perfil, _intento(limpias, n_baja=1), 0.5, 0.07)[0] is False      # sin solape
    # compuerta por confianza (defecto): decide prop_conf_baja
    assert _escalada_dispara(SimpleNamespace(), _intento(limpias, n_baja=1), 0.5, 0.07)[0] is True


def test_compuerta_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_ESCALAR_COMPUERTA", "solape")
    monkeypatch.setenv("LEGERE_ESCALAR_SOLAPE", "0.45")
    assert _escalada_compuerta(SimpleNamespace()) == ("solape", 0.45)
    monkeypatch.setenv("LEGERE_ESCALAR_COMPUERTA", "basura")
    monkeypatch.setenv("LEGERE_ESCALAR_SOLAPE", "7")
    assert _escalada_compuerta(SimpleNamespace()) == ("confianza", 0.3)


class _Cruda:
    indice = 0
    exif_camara = False

    def cargar_imagen(self):
        return np.full((400, 600, 3), 255, np.uint8)

    def liberar_imagen(self):
        pass


def test_regiones_reemplazan_solo_lo_que_rodea_a_la_dudosa(monkeypatch):
    monkeypatch.setenv("LEGERE_FOTOMETRIA_RESCATE", "0")
    monkeypatch.setenv("LEGERE_ESCALAR_MODO", "regiones")
    monkeypatch.setattr(api, "giro_verificado_activo", lambda: False)
    lg = Legere(perfil="equilibrado", nivel2=False, escalar=True)
    monkeypatch.setattr(lg, "_asegurar_motores", lambda: (SimpleNamespace(), SimpleNamespace(),
                                                          SimpleNamespace(pagina=lambda img: 0)))
    monkeypatch.setattr(lg, "_asegurar_detector_escalada", lambda: ("det", "perfil"))
    recortes = []

    def nucleo(img, dpi, hotwords=None, *, detector_perfil=None):
        if detector_perfil is None:     # pasada base: dos lineas buenas lejanas y una dudosa abajo
            return _intento([_ln("arriba intacta", (10, 10, 300, 40)), _ln("zzz", (10, 300, 300, 330), 0.3)],
                            n_dudosas=1, n_baja=1)
        recortes.append(img.shape)
        return _intento([_ln("abajo bien leida", (5, 20, 200, 50))])

    monkeypatch.setattr(lg, "_ocr_nucleo", nucleo)
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    textos = [ln.texto for ln in pagina.lineas]
    assert "arriba intacta" in textos and "abajo bien leida" in textos and "zzz" not in textos
    assert len(recortes) == 1 and recortes[0][0] < 400          # se repitió un recorte, no la página entera
    d = pagina.diagnostico
    assert d["escalada_modo"] == "regiones" and d["escalada_gano"] is True and d["escalada_regiones_ganadas"] == 1
    nueva = next(ln for ln in pagina.lineas if ln.texto == "abajo bien leida")
    assert nueva.caja[1] > 200                                  # trasladada a coordenadas de página
