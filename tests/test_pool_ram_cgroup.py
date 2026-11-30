"""el mínimo de RAM libre del pool no puede superar lo que un cgroup deja alcanzar.

Antes, con 1200 MiB de mínimo, en un cgroup de 1.5 GiB o menos cada página esperaba el tope completo (30 s) por una
memoria que nunca iba a llegar. Todo con ``hardware`` simulado: sin cgroup real."""
from __future__ import annotations

import logging
import time

from legereocr import hardware, paralelo
from legereocr.motores import pagina_nativa
from legereocr.paralelo import PoolPaginas

MIB = 1 << 20


def _simular(monkeypatch, disponible_mb, topes=()):
    llamadas = []

    def disponible():
        llamadas.append(1)
        return disponible_mb

    monkeypatch.setattr(hardware, "ram_disponible_mb", disponible)
    monkeypatch.setattr(pagina_nativa, "topes_memoria_proceso",
                        lambda: [(origen, tope, lambda: 0) for origen, tope in topes])
    return llamadas


def test_tope_chico_y_nada_en_vuelo_no_espera(monkeypatch):
    llamadas = _simular(monkeypatch, 300, [("cgroup", 1024 * MIB)])
    pool = PoolPaginas(1, ram_minima_mb=1200, espera_ram_max_s=5.0, intervalo_sondeo_s=0.005)
    inicio = time.monotonic()
    pool._esperar_ram(0)
    assert time.monotonic() - inicio < 0.5
    assert not llamadas        # ni siquiera mide: nadie de este pool va a soltar memoria


def test_tope_chico_con_vuelo_topa_el_minimo_al_40_por_ciento(monkeypatch, caplog):
    _simular(monkeypatch, 500, [("cgroup", 1024 * MIB)])           # 0.4 x 1024 = 409 MiB
    pool = PoolPaginas(2, ram_minima_mb=1200, espera_ram_max_s=5.0, intervalo_sondeo_s=0.005)
    inicio = time.monotonic()
    pool._esperar_ram(1)
    assert time.monotonic() - inicio < 0.5

    _simular(monkeypatch, 300, [("cgroup", 1024 * MIB)])
    pool = PoolPaginas(2, ram_minima_mb=1200, espera_ram_max_s=0.05, intervalo_sondeo_s=0.005)
    with caplog.at_level(logging.WARNING, logger="legereocr.paralelo"):
        pool._esperar_ram(1)
    assert any("300 MB libres < 409 MB" in r.getMessage() for r in caplog.records)


def test_mapear_con_tope_chico_no_se_come_los_30_segundos(monkeypatch):
    _simular(monkeypatch, 300, [("cgroup", 1536 * MIB)])
    pool = PoolPaginas(1, ram_minima_mb=1200, espera_ram_max_s=30.0, intervalo_sondeo_s=0.005)
    inicio = time.monotonic()
    assert list(pool.mapear(range(4), lambda x: x * 2)) == [0, 2, 4, 6]
    assert time.monotonic() - inicio < 3.0


def test_sin_tope_la_espera_queda_intacta(monkeypatch):
    llamadas = _simular(monkeypatch, 100)
    pool = PoolPaginas(1, ram_minima_mb=1200, espera_ram_max_s=0.05, intervalo_sondeo_s=0.005)
    for en_vuelo in (0, 1):
        llamadas.clear()
        inicio = time.monotonic()
        pool._esperar_ram(en_vuelo)
        assert time.monotonic() - inicio >= 0.05
        assert len(llamadas) > 2


def test_tope_que_no_mata_no_cuenta(monkeypatch):
    llamadas = _simular(monkeypatch, 100, [("rlimit_as", 1024 * MIB), ("job", 1024 * MIB)])
    assert paralelo._tope_que_mata_mb() == 0
    pool = PoolPaginas(1, ram_minima_mb=1200, espera_ram_max_s=0.05, intervalo_sondeo_s=0.005)
    inicio = time.monotonic()
    pool._esperar_ram(0)
    assert time.monotonic() - inicio >= 0.05
    assert len(llamadas) > 2


def test_tope_grande_no_baja_el_minimo(monkeypatch, caplog):
    _simular(monkeypatch, 100, [("cgroup", 16 * 1024 * MIB), ("cgroup", 8 * 1024 * MIB)])
    pool = PoolPaginas(1, ram_minima_mb=1200, espera_ram_max_s=0.02, intervalo_sondeo_s=0.005)
    with caplog.at_level(logging.WARNING, logger="legereocr.paralelo"):
        pool._esperar_ram(1)
    assert any("100 MB libres < 1200 MB" in r.getMessage() for r in caplog.records)


def test_minimo_cero_no_mide_el_tope(monkeypatch):
    _simular(monkeypatch, 5, [("cgroup", 1024 * MIB)])
    PoolPaginas(1, ram_minima_mb=0)._esperar_ram(0)
