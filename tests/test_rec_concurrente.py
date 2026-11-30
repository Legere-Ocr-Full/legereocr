"""Lotes del reconocedor de UNA página en paralelo (``Perfil.rec_conc`` / ``LEGERE_REC_CONC``).

Sin modelos: sesión ONNX falsa y determinista. Lo que se exige es que el resultado NO dependa del número
de lotes simultáneos, que el orden de entrada se conserve, que la cota de ayudantes sea global y que un
error de un lote llegue al llamador.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from legereocr import paralelo
from legereocr.motores.reconocimiento import Reconocedor
from legereocr.paralelo import ejecutar_con_ayuda
from legereocr.perfiles import resolver_perfil


def test_resultados_en_orden_de_entrada():
    tareas = [(lambda i=i: (time.sleep(0.01 * (7 - i)), i)[1]) for i in range(8)]
    assert ejecutar_con_ayuda(tareas, 4) == list(range(8))


def test_concurrencia_uno_corre_en_serie_en_el_hilo_llamador():
    hilos = set()
    ejecutar_con_ayuda([lambda: hilos.add(threading.get_ident()) for _ in range(5)], 1)
    assert hilos == {threading.get_ident()}


def test_nunca_supera_la_concurrencia_pedida():
    activos, pico, cerrojo = 0, 0, threading.Lock()

    def tarea():
        nonlocal activos, pico
        with cerrojo:
            activos += 1
            pico = max(pico, activos)
        time.sleep(0.03)
        with cerrojo:
            activos -= 1

    ejecutar_con_ayuda([tarea for _ in range(12)], 3)
    assert 2 <= pico <= 3


def test_cota_de_ayudantes_es_global_entre_paginas():
    """Dos páginas a la vez con concurrencia 3: 2 llamadores + a lo sumo 2 ayudantes, no 2 x 3."""
    activos, pico, cerrojo = 0, 0, threading.Lock()

    def tarea():
        nonlocal activos, pico
        with cerrojo:
            activos += 1
            pico = max(pico, activos)
        time.sleep(0.05)
        with cerrojo:
            activos -= 1

    hilos = [threading.Thread(target=ejecutar_con_ayuda, args=([tarea for _ in range(10)], 3)) for _ in range(2)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert pico <= 4
    assert paralelo._ayudantes_activos == 0


def test_error_de_un_lote_se_propaga():
    def mala():
        raise RuntimeError("lote roto")

    with pytest.raises(RuntimeError, match="lote roto"):
        ejecutar_con_ayuda([lambda: 1, mala, lambda: 3, lambda: 4], 3)
    assert paralelo._ayudantes_activos == 0


def test_error_espera_al_lote_en_vuelo_y_no_arranca_mas():
    """Ningún ayudante escribe en ``resultados`` después del retorno: se espera al lote en vuelo."""
    liberar, cerrojo, estado = threading.Event(), threading.Lock(), {"n": 0, "fin": None}

    def tarea():
        with cerrojo:
            k = estado["n"]
            estado["n"] += 1
        if k == 0:                      # el primero (de cualquier hilo) queda en vuelo
            liberar.wait(5)
            estado["fin"] = time.perf_counter()
        elif k == 1:
            raise ValueError("lote roto")

    salida = {}

    def correr():
        try:
            ejecutar_con_ayuda([tarea] * 10, 2)
        except ValueError:
            salida["t"] = time.perf_counter()

    hilo = threading.Thread(target=correr)
    hilo.start()
    hilo.join(0.3)
    assert hilo.is_alive()              # no retorna con un lote todavía corriendo
    liberar.set()
    hilo.join(5)
    assert salida["t"] >= estado["fin"] and estado["n"] == 2


def test_interrupcion_del_llamador_fuera_de_una_tarea_corta_a_los_ayudantes(monkeypatch):
    """KeyboardInterrupt entre el submit del ayudante y ``bombear``: el ayudante no vacía la página entera."""
    real, futuros, liberar, cerrojo, hechas = paralelo._pool_de_ayuda(), [], threading.Event(), threading.Lock(), [0]

    class PoolQueInterrumpe:
        def submit(self, fn):
            futuros.append(real.submit(fn))
            raise KeyboardInterrupt

    def tarea():
        liberar.wait(5)
        with cerrojo:
            hechas[0] += 1

    monkeypatch.setattr(paralelo, "_pool_de_ayuda", lambda: PoolQueInterrumpe())
    with pytest.raises(KeyboardInterrupt):
        ejecutar_con_ayuda([tarea] * 20, 2)
    liberar.set()
    futuros[0].result(10)
    assert hechas[0] <= 1               # a lo sumo el lote que ya estaba en vuelo (antes: las 20)
    assert paralelo._ayudantes_activos == 0


def test_perfil_lee_rec_conc_del_entorno(monkeypatch):
    hw = {"hilos_logicos": 24, "nucleos_fisicos": 12, "ram_total_mb": 65536, "ram_disponible_mb": 58000,
          "avx2": True, "avx512": True, "vnni": True, "nombre_cpu": "simulado", "metodo_nucleos": "simulado"}
    monkeypatch.delenv("LEGERE_REC_CONC", raising=False)
    base = resolver_perfil("equilibrado", hw)
    assert base.rec_conc == 2
    monkeypatch.setenv("LEGERE_REC_CONC", "3")
    assert resolver_perfil("equilibrado", hw).rec_conc == 3


class _SesionFalsa:
    """Salida (B, T, C) que depende solo de cada muestra: lo mismo con cualquier agrupación de lotes."""

    def __init__(self):
        self.llamadas = 0
        self._l = threading.Lock()

    def run(self, _salidas, entradas):
        with self._l:
            self.llamadas += 1
        x = next(iter(entradas.values()))
        time.sleep(0.01)
        b, _, _, w = x.shape
        t = max(1, w // 8)
        salida = np.full((b, t, 4), 0.01, dtype=np.float32)
        for k in range(b):
            for paso in range(t):
                col = x[k, :, :, min(w - 1, paso * 8)]
                salida[k, paso, int(abs(col.sum() * 1000)) % 4] = 0.97
        return [salida]


def _reconocedor(conc: int, lote: int = 3):
    r = object.__new__(Reconocedor)
    r._permitidos, r._columnas, r._sustituciones, r._rtl = None, None, None, False
    r._perfil = SimpleNamespace(rec_conc=conc, rec_batch=lote)
    r._lote = lote
    r._candado = threading.Lock()
    r._sesion = _SesionFalsa()
    r._nombre_entrada = "x"
    r._tabla = ["", "a", "b", "c"]
    r._cerrado = False
    return r


def _recortes(n=14):
    rng = np.random.default_rng(7)
    return [rng.integers(0, 255, (20, 40 + 23 * k, 3), dtype=np.uint8) for k in range(n)]


def test_reconocer_igual_con_cualquier_concurrencia():
    recortes = _recortes()
    cajas = [np.array([[0, 10 * i], [r.shape[1], 10 * i], [r.shape[1], 10 * i + 20], [0, 10 * i + 20]], dtype=np.float32)
             for i, r in enumerate(recortes)]
    ref = _reconocedor(1).reconocer(None, cajas, recortes=recortes)
    con = _reconocedor(4)
    otras = con.reconocer(None, cajas, recortes=recortes)
    assert con._sesion.llamadas > 1
    assert [(l.texto, l.confianza, l.caja) for l in ref] == [(l.texto, l.confianza, l.caja) for l in otras]
    assert any(l.texto for l in ref)
