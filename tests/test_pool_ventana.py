"""Ventana de ``PoolPaginas.mapear``: los marcadores (fin de archivo del lote) no ocupan plaza de los workers."""
from __future__ import annotations

import threading

from legereocr.paralelo import PoolPaginas

FIN = "fin"


def _flujo_imagenes(n):
    """Como ``lote._aplanar`` con imágenes sueltas: página, marcador, página, marcador..."""
    for i in range(n):
        yield i, "pagina"
        yield i, FIN


def _sin_plaza(item):
    return item[1] == FIN


def test_dos_workers_procesan_dos_imagenes_sueltas_a_la_vez():
    """Con 2 workers, dos páginas de archivos distintos deben estar en vuelo juntas: la barrera de 2 lo exige."""
    barrera = threading.Barrier(2, timeout=5)

    def procesar(item):
        if item[1] == "pagina":
            barrera.wait()
        return item

    salida = list(PoolPaginas(2, ram_minima_mb=0).mapear(_flujo_imagenes(6), procesar, sin_plaza=_sin_plaza))
    assert not [r for r in salida if isinstance(r, Exception)]
    assert salida == list(_flujo_imagenes(6))


def test_sin_marcador_declarado_conserva_el_comportamiento_de_siempre():
    salida = list(PoolPaginas(3, ram_minima_mb=0).mapear(_flujo_imagenes(4), lambda it: it))
    assert salida == list(_flujo_imagenes(4))


def test_los_marcadores_conservan_el_orden_y_corren_en_el_llamador():
    hilos = {}

    def procesar(item):
        hilos[item] = threading.current_thread().name
        return item

    salida = list(PoolPaginas(3, ram_minima_mb=0).mapear(_flujo_imagenes(5), procesar, sin_plaza=_sin_plaza))
    assert salida == list(_flujo_imagenes(5))
    assert all(not hilos[(i, FIN)].startswith("legere-pagina") for i in range(5))
    assert all(hilos[(i, "pagina")].startswith("legere-pagina") for i in range(5))


def test_un_lote_de_solo_marcadores_no_se_consume_entero_de_golpe():
    """Miles de archivos que fallan al abrir (solo marcadores): la ventana retiene una cota, no todo el lote."""
    leidos = 0

    def fuente():
        nonlocal leidos
        for i in range(10_000):
            leidos += 1
            yield i, FIN

    gen = PoolPaginas(2, ram_minima_mb=0).mapear(fuente(), lambda it: it, sin_plaza=_sin_plaza)
    assert next(gen) == (0, FIN)
    assert leidos <= 2 * 2 + 2
    assert sum(1 for _ in gen) == 9_999


def test_la_excepcion_de_un_marcador_sale_en_su_posicion():
    def procesar(item):
        if item == (1, FIN):
            raise ValueError("marcador roto")
        return item

    salida = list(PoolPaginas(2, ram_minima_mb=0).mapear(_flujo_imagenes(3), procesar, sin_plaza=_sin_plaza))
    assert isinstance(salida[3], ValueError)
    assert [r for k, r in enumerate(salida) if k != 3] == [it for k, it in enumerate(_flujo_imagenes(3)) if k != 3]
