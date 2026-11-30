"""Deconvolución de texto desenfocado (pre/desenfoque.py): compuerta, PSF y restauración sobre texto sintético."""
import cv2
import numpy as np
import pytest

from legereocr.pre import desenfoque


def _pagina(blur=0.0):
    img = np.full((1500, 1980), 235, np.uint8)
    for i, y in enumerate(range(80, 1460, 45)):
        cv2.putText(img, "Contrato 202600000926 objeto servicio municipal %d" % i, (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, 40, 2, cv2.LINE_AA)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img


def test_apagado_por_defecto(monkeypatch):
    monkeypatch.delenv(desenfoque.VAR_DESENFOQUE, raising=False)
    assert not desenfoque.activo()
    monkeypatch.setenv(desenfoque.VAR_DESENFOQUE, "1")
    assert desenfoque.activo()


def test_compuerta_separa_nitida_de_borrosa():
    nitida, borrosa = _pagina(), _pagina(2.5)
    assert desenfoque.medir_borrosidad(nitida)["medios"] <= desenfoque.MEDIOS_UMBRAL
    assert desenfoque.medir_borrosidad(borrosa)["medios"] > desenfoque.MEDIOS_UMBRAL


def test_pagina_nitida_sale_intacta():
    img = _pagina()
    salida, info = desenfoque.aplicar(img)
    assert salida is img
    assert info["tipo"] in ("nitida", "letra_fuera_de_calibracion")


def test_poca_luz_sale_intacta():
    img = (_pagina(2.5).astype(np.float32) * 0.08).astype(np.uint8) + 3
    salida, info = desenfoque.aplicar(img)
    assert salida is img and info["tipo"] == "poca_luz"


def test_deconvolucion_con_psf_conocida_acerca_a_la_nitida():
    nitida = _pagina()
    k = np.zeros((41, 41), np.float32)
    k[20, 20] = 1
    k = cv2.GaussianBlur(k, (0, 0), 2.0)
    k /= k.sum()
    borrosa = cv2.filter2D(nitida, -1, k, borderType=cv2.BORDER_REFLECT)
    sal = desenfoque.deconvolucionar(borrosa, k)
    assert sal.shape == borrosa.shape and sal.dtype == np.uint8
    err = lambda a: float(np.mean((a.astype(np.float32) - nitida) ** 2))   # noqa: E731
    assert err(sal) < err(borrosa)
    assert sal.min() >= 0 and sal.max() <= 255


def test_es_borrosa_firma_y_no_modifica():
    nitida, borrosa = _pagina(), _pagina(2.5)
    copia = nitida.copy()
    b, puntaje, diag = desenfoque.es_borrosa(nitida)
    assert b is False and isinstance(puntaje, float) and diag["motivo"] == "nitida"
    assert np.array_equal(nitida, copia)
    b2, p2, d2 = desenfoque.es_borrosa(borrosa)
    assert b2 is True and p2 > puntaje and d2["motivo"] == "borrosa"
