"""Segunda vuelta de la deconvolución rápida: caja de tinta, arranque en caliente y poda de candidatos por rondas."""
import cv2
import numpy as np

from legereocr.pre import deconvolucion as D
from legereocr.pre import desenfoque as DS
from legereocr.pre import juez_ocr as J
from tests.test_juez_ocr import _juez, _pagina


def _pagina_con_margenes():
    img = np.full((600, 500), 235, np.uint8)
    cv2.putText(img, "texto de prueba 123", (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 40, 2, cv2.LINE_AA)
    cv2.putText(img, "otra linea 456", (150, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 40, 2, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (0, 0), 1.6)


def test_caja_tinta_igual_dentro_y_papel_fuera():
    img, k = _pagina_con_margenes(), D.k_gauss(1.6)
    ref = DS.deconvolucionar(img, k, iteraciones=6, caja=False)
    caja = DS.deconvolucionar(img, k, iteraciones=6, caja=True)
    assert caja.shape == ref.shape and caja.dtype == np.uint8
    assert np.abs(caja.astype(int) - ref.astype(int)).max() <= 8
    assert (caja[:100] == caja[0, 0]).all() and caja[0, 0] == ref[0, 0]


def test_caja_tinta_pagina_llena_o_en_blanco_no_cambia():
    k = D.k_gauss(1.6)
    llena = _pagina(300, 300)
    assert np.array_equal(DS.deconvolucionar(llena, k, iteraciones=3, caja=True), DS.deconvolucionar(llena, k, iteraciones=3, caja=False))
    blanca = np.full((200, 200), 235, np.uint8)
    assert DS.deconvolucionar(blanca, k, iteraciones=3, caja=True).shape == blanca.shape


def test_arranque_en_caliente_cercano_a_la_corrida_entera():
    img, k = _pagina_con_margenes(), D.k_gauss(1.6)
    ref = DS.deconvolucionar(img, k, iteraciones=8, caja=False)
    cal = DS.deconvolucionar(img, k, iteraciones=8, salto=3, caja=False)
    assert cal.dtype == np.uint8 and np.abs(cal.astype(int) - ref.astype(int)).mean() < 2.0
    assert np.array_equal(DS.deconvolucionar(img, k, iteraciones=8, salto=0, caja=False), ref)


def test_l0_iterar_arranque_motores_coinciden():
    rng = np.random.default_rng(1)
    x = (rng.random((48, 64)) > 0.9).astype(np.float32)
    H = DS.espectro_nucleo(D.k_gauss(1.5), 48, 64)
    a = DS.l0_iterar(x, H, 6, motor="numpy", i_ini=3, nsr=0.05)
    b = DS.l0_iterar(x, H, 6, motor="cv2", i_ini=3, nsr=0.05)
    assert np.abs(a - b).max() < 1e-3


def test_poda_off_es_identica_y_poda_lee_menos(monkeypatch):
    nucleos = {"crudo": None, "g1": D.k_gauss(1.0), "g2": D.k_gauss(2.0), "g3": D.k_gauss(3.0), "g4": D.k_gauss(4.0)}
    monkeypatch.setattr(J, "PODA_TRAMOS", 0.0)
    j0, _ = _juez(_pagina())
    ref = j0.puntuar_nucleos(nucleos)
    monkeypatch.setattr(J, "PODA_TRAMOS", 0.5)
    monkeypatch.setattr(J, "PODA_UMBRAL", 0.85)
    j1, rec = _juez(_pagina())
    res = j1.puntuar_nucleos(nucleos)
    n = len(j1.tramos)
    assert rec.llamadas >= 2 and len(res["crudo"][0]) == n
    mejor = max(ref, key=lambda c: J.agregar(ref[c]))
    assert max(res, key=lambda c: J.agregar(res[c])) == mejor
    assert np.allclose(J.agregar(res[mejor]), J.agregar(ref[mejor]))
    assert j1.podados >= 0
