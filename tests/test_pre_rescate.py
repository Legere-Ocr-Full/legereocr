"""Rescate fotométrico (``pre/rescate.py``): disparo, candidatas y criterio de elección. Sintético, sin modelos."""
import cv2
import numpy as np

from legereocr.pre import rescate, diagnosticar
from legereocr.tipos import Linea


def _texto(img, *args, **kw):
    """``cv2.putText`` sobre un arreglo flotante (OpenCV 5 solo dibuja sobre uint8): dibuja en uint8 y devuelve a ``img``."""
    u = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    cv2.putText(u, *args, **kw)
    img[...] = u


def _pagina(papel=235, tinta=225, ruido=1.0, semilla=1):
    rng = np.random.default_rng(semilla)
    img = np.full((400, 600), float(papel), np.float32)
    for y in range(60, 360, 40):
        _texto(img, "TEXTO DE PRUEBA 12345", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, float(tinta), 2)
    return np.clip(img + rng.normal(0, ruido, img.shape), 0, 255).astype(np.uint8)


def test_pagina_sana_no_entra_al_rescate():
    img = _pagina(papel=240, tinta=20)
    assert not rescate.necesita_rescate(diagnosticar(img))


def test_tinta_tenue_y_subexpuesta_entran():
    assert rescate.necesita_rescate(diagnosticar(_pagina(papel=235, tinta=221)))
    assert rescate.necesita_rescate(diagnosticar(_pagina(papel=30, tinta=2)))


def test_candidatas_son_bgr_distintas_y_amplifican_rango_minimo():
    img = _pagina(papel=235, tinta=231, ruido=0.6)             # rango 4: bajo el piso de niveles por zona
    cands = rescate.candidatas(img)
    assert cands and all(c.ndim == 3 and c.shape[:2] == img.shape for _, c in cands)
    nombres = [n for n, _ in cands]
    assert len(nombres) == len(set(nombres))
    rango = lambda c: float(np.percentile(c, 90) - np.percentile(c, 1))
    assert max(rango(c) for _, c in cands) > 4 * rango(img)


def test_canal_principal_separa_papel_y_tinta_isoluminantes():
    papel, tinta = (130, 200, 130), (30, 151, 230)             # BGR; misma luminosidad en gris
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = papel
    cv2.putText(img, "ABC ABC", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.5, tinta, 8)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    comp = rescate.canal_principal(img)
    assert comp.dtype == np.uint8 and np.median(comp) > 127
    assert float(np.percentile(comp, 99) - np.percentile(comp, 0.5)) > 5 * float(np.percentile(gris, 99) - np.percentile(gris, 0.5))


def test_confianza_total_pondera_por_largo():
    caja = (0.0, 0.0, 1.0, 1.0)
    largas = [Linea(texto="a" * 40, caja=caja, confianza=0.9, palabras=[])]
    cortas = [Linea(texto="a" * 4, caja=caja, confianza=0.99, palabras=[]), Linea(texto="", caja=caja, confianza=1.0, palabras=[])]
    assert rescate.confianza_total(largas) > rescate.PUNTAJE_MIN > rescate.confianza_total(cortas)


def test_rescate_fotometrico_es_opt_in(monkeypatch):
    from legereocr import api
    monkeypatch.delenv("LEGERE_FOTOMETRIA_RESCATE", raising=False)
    assert not api._fotometria_rescate_activo()
    monkeypatch.setenv("LEGERE_FOTOMETRIA_RESCATE", "1")
    assert api._fotometria_rescate_activo()
