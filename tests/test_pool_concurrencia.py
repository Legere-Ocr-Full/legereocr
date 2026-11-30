"""Concurrencia de ``PoolPaginas.mapear`` con marcadores sin plaza y de ``iterar_lote`` (verificación oct-21).

Cada prueba fija un escenario con eventos y barreras (sin esperas por tiempo): abandono con páginas en vuelo, cierre
desde un hilo del propio pool, orden con terminación inversa, ``BaseException`` en marcador o worker, RAM al tope y
dos llamadores a la vez sobre el mismo pool.
"""
from __future__ import annotations

import threading

import pytest
from PIL import Image

from legereocr import Legere, ModelosFaltantesError, paralelo
from legereocr.paralelo import PoolPaginas
from legereocr.tipos import Linea, Pagina, Transformacion

FIN = "fin"
ESPERA = 5


def _sin_plaza(item):
    return item[1] == FIN


def _flujo(n, leidos=None):
    for i in range(n):
        for tipo in ("pagina", FIN):
            if leidos is not None:
                leidos.append((i, tipo))
            yield i, tipo


def _juntar(hilos):
    for h in hilos:
        h.join(ESPERA)
    return [h.name for h in hilos if h.is_alive()]


def test_abandono_con_paginas_en_vuelo_no_cuelga_ni_deja_hilos():
    leidos, llamadas, hilos = [], [], set()
    soltar, p1_corriendo = threading.Event(), threading.Event()

    def procesar(item):
        llamadas.append(item)
        if item[1] == "pagina":
            hilos.add(threading.current_thread())
        if item == (1, "pagina"):
            p1_corriendo.set()
            assert soltar.wait(ESPERA)
        return item

    gen = PoolPaginas(2, ram_minima_mb=0).mapear(_flujo(50, leidos), procesar, sin_plaza=_sin_plaza)
    assert next(gen) == (0, "pagina")
    assert p1_corriendo.wait(ESPERA)
    gen.close()                     # con la página 1 bloqueada: un shutdown(wait=True) colgaría aquí
    assert not soltar.is_set()
    soltar.set()
    assert _juntar(hilos) == []
    assert leidos == [(0, "pagina"), (0, FIN), (1, "pagina")]     # nada se admitió tras el cierre
    assert sorted(llamadas) == sorted(leidos)                      # ni se procesó dos veces


def test_cierre_por_el_gc_desde_un_hilo_del_propio_pool():
    """El docstring de ``mapear`` lo promete: el cierre puede llegar desde un hilo del pool y no debe colgar."""
    caja, hilos = {}, set()
    consumidor_listo, cerrado_en_worker = threading.Event(), threading.Event()

    def procesar(item):
        if item[1] == "pagina":
            hilos.add(threading.current_thread())
        if item == (1, "pagina"):
            assert consumidor_listo.wait(ESPERA)
            del caja["gen"]             # última referencia: el generador se finaliza en ESTE hilo del pool
            cerrado_en_worker.set()
        return item

    caja["gen"] = PoolPaginas(2, ram_minima_mb=0).mapear(_flujo(10), procesar, sin_plaza=_sin_plaza)
    assert next(caja["gen"]) == (0, "pagina")
    consumidor_listo.set()
    assert cerrado_en_worker.wait(ESPERA)
    assert _juntar(hilos) == []


def test_orden_con_las_paginas_terminando_al_reves():
    """3 workers, la página 2 termina primero y la 0 al final: exige las tres en vuelo a la vez y orden de entrada."""
    hechos = {i: threading.Event() for i in range(3)}

    def procesar(item):
        i, tipo = item
        if tipo == "pagina" and i < 2:
            assert hechos[i + 1].wait(ESPERA), f"la página {i + 1} no estaba en vuelo junto a la {i}"
        if tipo == "pagina":
            hechos[i].set()
        return item

    salida = list(PoolPaginas(3, ram_minima_mb=0).mapear(_flujo(3), procesar, sin_plaza=_sin_plaza))
    assert salida == list(_flujo(3))


class _Fatal(BaseException):
    pass


@pytest.mark.parametrize("donde", [(0, FIN), (0, "pagina")])
def test_base_exception_en_marcador_o_worker_se_propaga_sin_dejar_hilos(donde):
    leidos, hilos = [], set()

    def procesar(item):
        if item[1] == "pagina":
            hilos.add(threading.current_thread())
        if item == donde:
            raise _Fatal()
        return item

    with pytest.raises(_Fatal):
        list(PoolPaginas(2, ram_minima_mb=0).mapear(_flujo(20, leidos), procesar, sin_plaza=_sin_plaza))
    assert all(not h.is_alive() for h in hilos)       # shutdown(wait=True): nada queda corriendo
    assert len(leidos) <= 2 * 2 + 2


def test_ram_al_tope_los_marcadores_no_esperan_y_lo_listo_sale_antes(monkeypatch):
    sondeos = []
    monkeypatch.setattr(paralelo.hardware, "ram_disponible_mb", lambda: sondeos.append(1) or 0)
    pool = PoolPaginas(1, ram_minima_mb=100, espera_ram_max_s=0.02, intervalo_sondeo_s=0.005)

    def solo_marcadores():
        for i in range(30):
            yield i, FIN
    assert list(pool.mapear(solo_marcadores(), lambda it: it, sin_plaza=_sin_plaza)) == list(solo_marcadores())
    assert sondeos == []

    leidos = []
    gen = pool.mapear(_flujo(3, leidos), lambda it: it, sin_plaza=_sin_plaza)
    assert next(gen) == (0, "pagina")
    assert leidos == [(0, "pagina")]      # entregó la página 0 antes de esperar RAM por la siguiente
    assert list(gen) == list(_flujo(3))[1:]


def test_dos_llamadores_a_la_vez_sobre_el_mismo_pool_no_se_mezclan():
    pool = PoolPaginas(2, ram_minima_mb=0)
    barrera = threading.Barrier(2, timeout=ESPERA)
    salidas, errores = {}, []

    def llamador(nombre):
        def procesar(item):
            if item == (0, "pagina"):
                barrera.wait()          # las dos llamadas tienen páginas en vuelo al mismo tiempo
            return (nombre, *item)
        try:
            salidas[nombre] = list(pool.mapear(_flujo(8), procesar, sin_plaza=_sin_plaza))
        except BaseException as exc:  # noqa: BLE001
            errores.append(exc)
    hilos = [threading.Thread(target=llamador, args=(n,)) for n in ("a", "b")]
    for h in hilos:
        h.start()
    assert _juntar(hilos) == [] and not errores
    for n in ("a", "b"):
        assert salidas[n] == [(n, *it) for it in _flujo(8)]


# ------------------------------------------------------------------ iterar_lote

def _png(ruta, n):
    Image.new("RGB", (60 + n, 40), "white").save(ruta)
    return str(ruta)


@pytest.fixture
def legere(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_RELACIONES", "0")
    lg = Legere(perfil="equilibrado", modelos_dir=tmp_path, workers=3)
    yield lg
    lg.cerrar()


def _pagina(cruda):
    linea = Linea(texto="x", caja=(0, 0, 10, 10), confianza=0.9, palabras=[])
    return Pagina(indice=cruda.indice, ancho=cruda.imagen.shape[1], alto=cruda.imagen.shape[0],
                  lineas=[linea], transformacion=Transformacion(), diagnostico={})


def test_error_de_entorno_en_el_lote_no_espera_lo_en_vuelo_ni_admite_mas(legere, tmp_path, monkeypatch):
    rutas = [_png(tmp_path / f"e{n}.png", n) for n in range(12)]
    soltar, procesadas, hilos = threading.Event(), [], set()
    en_vuelo = threading.Barrier(3, timeout=ESPERA)

    def procesar(cruda, **_):
        ancho = cruda.imagen.shape[1]
        procesadas.append(ancho)
        hilos.add(threading.current_thread())
        if ancho == 60:
            en_vuelo.wait()            # las páginas 1 y 2 ya corren
            raise ModelosFaltantesError("faltan")
        if ancho in (61, 62):
            en_vuelo.wait()
        assert soltar.wait(ESPERA)
        return _pagina(cruda)

    monkeypatch.setattr(legere, "_procesar_pagina", procesar)
    with pytest.raises(ModelosFaltantesError):
        legere.analizar_lote(rutas)     # sale con las páginas 1 y 2 aún bloqueadas: no las espera
    soltar.set()
    assert _juntar(hilos) == []
    assert sorted(procesadas) == [60, 61, 62]


def test_abandonar_iterar_lote_a_medias_no_cuelga(legere, tmp_path, monkeypatch):
    rutas = [_png(tmp_path / f"a{n}.png", n) for n in range(12)]
    soltar, p3_corriendo, procesadas, hilos = threading.Event(), threading.Event(), [], set()

    def procesar(cruda, **_):
        ancho = cruda.imagen.shape[1]
        procesadas.append(ancho)
        hilos.add(threading.current_thread())
        if ancho == 63:
            p3_corriendo.set()
        if ancho != 60:
            assert soltar.wait(ESPERA)
        return _pagina(cruda)

    monkeypatch.setattr(legere, "_procesar_pagina", procesar)
    gen = legere.iterar_lote(rutas)
    assert next(gen).ruta == rutas[0]
    assert p3_corriendo.wait(ESPERA)    # la página 3 entró al sacar la 0: corre (no está en cola) al cerrar
    gen.close()
    soltar.set()
    assert _juntar(hilos) == []
    assert sorted(procesadas) == [60, 61, 62, 63]
