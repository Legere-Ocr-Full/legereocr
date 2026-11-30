"""Caché exacta del rec del motor Tesela (``motores/cache_rec.py``): no repetir trabajo sobre lo que no cambia."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from legereocr.motores import extension_nativa

from legereocr.motores import cache_rec
from legereocr.motores.cache_rec import CacheRec, clave_linea
from legereocr.motores.reconocimiento import Reconocedor

CLASES = 12


def _recorte(semilla: int, ancho: int = 200) -> np.ndarray:
    return np.random.default_rng(semilla).integers(0, 255, (48, ancho, 3), dtype=np.uint8)


def test_clave_depende_de_modelo_ancho_y_pixeles():
    r = _recorte(1)
    base = clave_linea("m1", r, 200)
    assert base == clave_linea("m1", r.copy(), 200)
    assert base != clave_linea("m2", r, 200)
    assert base != clave_linea("m1", r, 208)
    r2 = r.copy()
    r2[3, 5, 1] ^= 1
    assert base != clave_linea("m1", r2, 200)
    # un recorte no contiguo (rot90) con los mismos píxeles da la misma clave que su copia contigua
    v = np.rot90(_recorte(2, 48))
    assert clave_linea("m1", v, 48) == clave_linea("m1", np.ascontiguousarray(v), 48)


def test_lru_respeta_el_tope_y_descarta_el_menos_usado():
    c = CacheRec(3 * 400)
    a = np.zeros(100, np.float32)       # 400 B
    for k in (b"a", b"b", b"c"):
        c.poner(k, a)
    assert c.obtener(b"a") is not None     # a pasa a ser la más reciente
    c.poner(b"d", a)                       # descarta b
    assert c.obtener(b"b") is None and c.obtener(b"a") is not None and c.obtener(b"d") is not None
    assert c.bytes <= c.tope and c.descartes == 1
    assert not c.obtener(b"a").flags.writeable
    c.poner(b"enorme", np.zeros(1000, np.float32))   # más grande que el tope: no se guarda
    assert c.obtener(b"enorme") is None


def test_apagada_no_guarda():
    c = CacheRec(0)
    assert not c.activa
    c.poner(b"x", np.zeros(4, np.float32))
    assert c.obtener(b"x") is None and len(c) == 0


class _RecFalso:
    """Imita ``tesela.Rec``: salida determinista por línea (softmax de una función del tensor)."""

    def __init__(self):
        self.llamadas = 0
        self.lineas = 0

    def correr(self, tensores):
        self.llamadas += 1
        self.lineas += len(tensores)
        salidas = []
        for t in tensores:
            pasos = t.shape[-1] // 8
            semilla = int(np.abs(t).sum() * 1000) % (2**31)
            z = np.random.default_rng(semilla).standard_normal((1, pasos, CLASES)).astype(np.float32)
            e = np.exp(z - z.max(-1, keepdims=True))
            salidas.append(e / e.sum(-1, keepdims=True))
        return salidas


def _reconocedor(monkeypatch, mb: int):
    monkeypatch.setenv("LEGERE_CACHE_REC_MB", str(mb))
    cache_rec.reiniciar_global()
    r = Reconocedor.__new__(Reconocedor)
    r._columnas = None
    r._rtl = False
    r._tabla = [""] + [chr(97 + i) for i in range(CLASES - 1)]
    r._sha_modelo = "sha-falso"
    return r


def _leer(r, rec, recortes, anchos):
    cajas = [np.array([[0, 0], [rc.shape[1], 0], [rc.shape[1], 48], [0, 48]], np.float32) for rc in recortes]
    return r._leer_anchos(rec, cajas, recortes, anchos, True)


def _igual(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert (x.texto, x.confianza, x.caja, x.posiciones_x) == (y.texto, y.confianza, y.caja, y.posiciones_x)
        assert [(p.texto, p.caja, p.confianza) for p in x.palabras] == [(p.texto, p.caja, p.confianza) for p in y.palabras]
        assert np.array_equal(x.ctc.probs, y.ctc.probs)


def test_acierto_da_exactamente_lo_mismo_que_sin_cache(monkeypatch):
    recortes = [_recorte(1), _recorte(2, 320), _recorte(1), _recorte(3, 96)]     # la 0 y la 2 son idénticas
    anchos = [208, 320, 208, 96]
    sin = _reconocedor(monkeypatch, 0)
    rec0 = _RecFalso()
    esperado = _leer(sin, rec0, recortes, anchos)
    assert rec0.lineas == 4

    con = _reconocedor(monkeypatch, 16)
    rec1 = _RecFalso()
    primera = _leer(con, rec1, recortes, anchos)
    assert rec1.lineas == 3                     # la repetida dentro de la misma llamada se corre una sola vez
    _igual(esperado, primera)
    segunda = _leer(con, rec1, recortes, anchos)
    assert rec1.lineas == 3                     # todo acierto: el motor no corre nada
    _igual(esperado, segunda)
    est = cache_rec.cache_global().estadisticas()
    assert est["aciertos"] >= 4 and est["bytes"] > 0
    # otro ancho de lienzo para el mismo recorte es otra entrada
    _leer(con, rec1, [recortes[0]], [256])
    assert rec1.lineas == 4


def test_el_modelo_distinto_no_comparte_entradas(monkeypatch):
    r = _reconocedor(monkeypatch, 16)
    rec = _RecFalso()
    _leer(r, rec, [_recorte(5)], [208])
    r._sha_modelo = "otro-modelo"
    _leer(r, rec, [_recorte(5)], [208])
    assert rec.lineas == 2


MODELO = (Path(os.environ.get("LEGERE_MODELOS_DIR") or Path(__file__).resolve().parents[1] / "modelos")
          / "latin_PP-OCRv5_rec_mobile.onnx")
HAY_MODULO = extension_nativa.disponible()


@pytest.mark.skipif(not HAY_MODULO or not MODELO.is_file(), reason="sin el módulo tesela o sin el modelo")
@pytest.mark.slow
def test_motor_real_con_y_sin_cache_son_identicos(monkeypatch):
    from legereocr.perfiles import resolver_perfil
    hw = {"hilos_logicos": 8, "nucleos_fisicos": 4, "ram_disponible_mb": 16000, "ram_total_mb": 32000, "vnni": False}
    monkeypatch.setenv("LEGERE_MOTOR", "propio")
    perfil = resolver_perfil("equilibrado", hw=hw)
    recortes = [_recorte(i, 160 + 40 * (i % 3)) for i in (1, 2, 1, 3, 2)]
    cajas = [np.array([[0, 0], [r.shape[1], 0], [r.shape[1], 48], [0, 48]], np.float32) for r in recortes]
    resultados = []
    for mb in (0, 32, 32):
        monkeypatch.setenv("LEGERE_CACHE_REC_MB", str(mb))
        cache_rec.reiniciar_global()
        rec = Reconocedor(MODELO, perfil=perfil)
        try:
            resultados.append(rec.reconocer(None, cajas, recortes=recortes, devolver_logits=True))
        finally:
            rec._cerrar()
    _igual(resultados[0], resultados[1])
    _igual(resultados[0], resultados[2])
