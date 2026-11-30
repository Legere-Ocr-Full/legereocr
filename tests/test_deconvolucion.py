"""Deconvolución guiada por el OCR (``legereocr.pre.deconvolucion``): piezas numéricas, compuerta, topes y contrato de
``deconvolver`` con motores falsos (sin modelos: rápida). Contrato con el OCR real: ``benchmark/restauracion/deconv_integrar``."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from legereocr.pre import deconvolucion as D


def _pagina(alto=900, ancho=700) -> np.ndarray:
    img = np.full((alto, ancho), 235, np.uint8)
    rng = np.random.default_rng(3)
    for i in range(14):
        txt = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz0123456789 "), 28))
        cv2.putText(img, txt, (20, 50 + i * 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 40, 2, cv2.LINE_AA)
    return img


def _borrosa(img, sigma=2.6) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


class _Detector:
    def detectar(self, img, limite_lado=None):
        alto, ancho = img.shape[:2]
        return [np.float32([[0, y], [ancho, y], [ancho, y + 40], [0, y + 40]]) for y in range(10, alto - 50, 60)]


class _Reconocedor:
    """Lee mejor lo más nítido: confianza = nitidez normalizada del recorte (Laplaciano)."""

    def reconocer(self, img, cajas, recortes=None, devolver_logits=False):
        out = []
        for r in recortes:
            g = r if r.ndim == 2 else cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
            nit = float(cv2.Laplacian(g, cv2.CV_32F).var())
            out.append(SimpleNamespace(texto="x" * 20, confianza=min(nit / (nit + 500.0), 0.99)))
        return out


MOTORES = (_Detector(), _Reconocedor())


def test_nucleos_suman_uno():
    for k in (D.k_gauss(2.0), D.k_disco(3), D.k_linea(10, 30)):
        assert k.shape == (D.KSIZE, D.KSIZE) and abs(float(k.sum()) - 1.0) < 1e-4 and k.min() >= 0
    assert D.construir_k(("l", 8, 45)).shape == (D.KSIZE, D.KSIZE)
    assert D.nombre_spec(None) == "crudo" and D.nombre_spec(("l", 10, 15)) == "l_10_15"


def test_solver_tv_recupera_con_la_psf_verdadera():
    nitida = _pagina(400, 400)
    k = D.k_gauss(2.0)
    obs = cv2.filter2D(nitida, -1, k)
    w_obs = D.a_w(obs)
    x = D.SolverTV(w_obs).resolver(k, 12)
    ref = D.a_w(nitida)
    assert np.mean(np.abs(x - ref)) < 0.6 * np.mean(np.abs(w_obs - ref))


def test_compuerta_cierra_en_nitida_y_abre_en_borrosa():
    assert not D.compuerta(D.a_w(_pagina()))["abre"]
    assert D.compuerta(D.a_w(_borrosa(_pagina())))["abre"]


def test_auto_deja_la_nitida_intacta_y_misma_referencia():
    img = _pagina()
    sal, psf, diag = D.deconvolver(img, MOTORES, modo="auto")
    assert sal is img and psf is None and diag["omitida"] == "compuerta" and not diag["deconv"]


def test_deconvolver_mejora_una_borrosa_y_conserva_forma():
    img = _borrosa(_pagina())
    sal, psf, diag = D.deconvolver(img, MOTORES, modo="1")
    assert diag["deconv"] and psf is not None and sal.shape == img.shape and sal.dtype == np.uint8
    assert abs(float(psf.sum()) - 1.0) < 1e-3
    assert cv2.Laplacian(sal, cv2.CV_32F).var() > cv2.Laplacian(img, cv2.CV_32F).var()


def test_entrada_bgr_sale_bgr():
    img = cv2.cvtColor(_borrosa(_pagina()), cv2.COLOR_GRAY2BGR)
    sal, psf, diag = D.deconvolver(img, MOTORES, modo="1")
    assert sal.shape == img.shape and sal.ndim == 3


def test_tope_de_tamano(monkeypatch):
    monkeypatch.setenv("LEGERE_DECONV_MAX_PIXELES", "1000")
    img = _borrosa(_pagina())
    sal, psf, diag = D.deconvolver(img, MOTORES, modo="1")
    assert sal is img and psf is None and diag["omitida"] == "tamano"


def test_entradas_invalidas_vuelven_tal_cual():
    for img in (np.zeros((900, 700), np.float32), np.zeros((10, 10), np.uint8), np.zeros((900, 700, 5), np.uint8)):
        sal, psf, diag = D.deconvolver(img, MOTORES, modo="1")
        assert sal is img and psf is None and diag["omitida"] == "entrada"


def test_plazo_agotado_no_rompe(monkeypatch):
    monkeypatch.setenv("LEGERE_DECONV_TIEMPO_S", "0.000001")
    img = _borrosa(_pagina())
    sal, psf, diag = D.deconvolver(img, MOTORES, modo="1")
    assert sal.shape == img.shape


def test_modo_por_variable_unificada(monkeypatch):
    from legereocr.pre import desenfoque
    casos = (("", "0", "0", False), ("0", "0", "0", False), ("1", "l0", "0", True), ("l0", "l0", "0", True),
             ("tv_jpsf", "tv_jpsf", "1", False), ("juez", "juez", "1", False), ("auto", "auto", "auto", True), ("hibrido", "auto", "auto", True),
             ("basura", "0", "0", False))
    for v, metodo, modo, l0 in casos:
        monkeypatch.setenv("LEGERE_DESENFOQUE", v)
        assert desenfoque.metodo() == metodo and D.modo_deconv() == modo and desenfoque.activo() == l0, v


def test_pre_deconvolver_es_imagen_a_imagen():
    leg = SimpleNamespace(_asegurar_motores=lambda: (MOTORES[0], MOTORES[1], None))
    f = D.pre_deconvolver(leg, modo="auto")
    nitida = _pagina()
    assert f(nitida) is nitida
    borrosa = _borrosa(nitida)
    assert f(borrosa).shape == borrosa.shape


def test_psf_escalada_para_imagen_grande():
    k = D._escalar_k(D.k_gauss(2.0), 0.5)
    assert k.shape[0] % 2 == 1 and k.shape[0] > D.KSIZE and abs(float(k.sum()) - 1.0) < 1e-4
