"""Sesión e inferencia únicas de PP-DocLayoutV3 compartidas (motores.layout_v3), sin modelo."""

import threading
import time

import numpy as np

from legereocr.motores import layout_v3
from legereocr.motores.layout_v3 import LayoutV3
from legereocr.post.orden_red import CLASES_V3, detectar_regiones
from legereocr.tablas.detector import DetectorLayoutDETR

_FILAS = np.array([[22, 0.95, 10, 20, 50, 60, 3], [21, 0.20, 0, 0, 5, 5, 1],
                   [CLASES_V3.index("table"), 0.30, 5, 5, 90, 80, 2], [0, 0.90, 60, 20, 90, 60, 1]], np.float32)


class _Sesion:
    def __init__(self, demora=0.0):
        self.llamadas = 0
        self.demora = demora

    def run(self, _salidas, entradas):
        self.llamadas += 1
        assert entradas["image"].shape == (1, 3, 800, 800)
        time.sleep(self.demora)
        return [_FILAS.copy(), np.array([4], np.int32)]


def _img(valor=255):
    return np.full((100, 200, 3), valor, np.uint8)


def test_una_inferencia_para_varios_consumidores_y_mismo_resultado():
    sesion = _Sesion()
    v3 = LayoutV3("modelos", sesion=sesion)
    regiones_orden = detectar_regiones(_img(), v3)                     # umbral 0.4 del orden
    tablas = DetectorLayoutDETR("x.onnx", None, CLASES_V3, fuente=v3).regiones_tabla(_img(), 0.25)
    assert sesion.llamadas == 1
    assert [r.clase for r in regiones_orden] == [CLASES_V3[0], CLASES_V3[22]]    # orden de lectura 1, 3
    assert len(tablas) == 1 and tablas[0].clase == "table" and tablas[0].confianza == np.float32(0.30)
    # idéntico a correr la sesión cruda
    assert detectar_regiones(_img(), _Sesion()) == regiones_orden


def test_imagen_distinta_no_comparte_cache_y_el_lru_acota():
    sesion = _Sesion()
    v3 = LayoutV3("modelos", sesion=sesion)
    for k in range(layout_v3.PAGINAS_EN_CACHE + 3):
        v3.filas(_img(k))
    assert sesion.llamadas == layout_v3.PAGINAS_EN_CACHE + 3
    v3.filas(_img(layout_v3.PAGINAS_EN_CACHE + 2))      # la más reciente sigue en caché
    assert sesion.llamadas == layout_v3.PAGINAS_EN_CACHE + 3
    v3.filas(_img(0))                                    # la más vieja salió
    assert sesion.llamadas == layout_v3.PAGINAS_EN_CACHE + 4


def test_hilos_concurrentes_sobre_la_misma_pagina_corren_la_red_una_vez():
    sesion = _Sesion(demora=0.15)
    v3 = LayoutV3("modelos", sesion=sesion)
    img = _img()
    resultados, barrera = [], threading.Barrier(8)

    def trabajo():
        barrera.wait()
        resultados.append(v3.filas(img))

    hilos = [threading.Thread(target=trabajo) for _ in range(8)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert sesion.llamadas == 1 and len(resultados) == 8
    assert all(np.array_equal(r, resultados[0]) for r in resultados)


def test_fallo_del_lider_no_cuelga_a_los_demas():
    class _Rota(_Sesion):
        def run(self, *a):
            self.llamadas += 1
            if self.llamadas == 1:
                time.sleep(0.1)
                raise RuntimeError("falla")
            return super().run(*a)

    v3 = LayoutV3("modelos", sesion=_Rota())
    img, salida = _img(), []

    def trabajo():
        try:
            salida.append(v3.filas(img))
        except RuntimeError:
            salida.append(None)

    hilos = [threading.Thread(target=trabajo) for _ in range(3)]
    [h.start() for h in hilos]
    [h.join(timeout=5) for h in hilos]
    assert len(salida) == 3 and any(s is not None for s in salida)


def test_registro_comparte_por_perfil_y_soltar_lo_quita(tmp_path):
    perfil = object()
    a = layout_v3.obtener(tmp_path, perfil)
    assert layout_v3.obtener(tmp_path, perfil) is a
    assert layout_v3.obtener(tmp_path, object()) is not a
    assert layout_v3.soltar(id(perfil)) == 1
    assert layout_v3.obtener(tmp_path, perfil) is not a
    layout_v3.soltar(id(perfil))


def test_sin_modelo_no_disponible(tmp_path):
    assert layout_v3.LayoutV3(tmp_path).disponible() is False


def test_ciclo_de_vida_cerrar_suelta_solo_la_de_su_perfil(tmp_path):
    from legereocr import api

    p1, p2 = object(), object()
    a, b = layout_v3.obtener(tmp_path, p1), layout_v3.obtener(tmp_path, p2)
    b._sesion, b._sesion_lista = _Sesion(), True
    a._sesion, a._sesion_lista = _Sesion(), True
    a.filas(_img())
    api._soltar_tablas_de(id(p1))                      # lo que hacen Legere.cerrar() y su finalizador
    assert layout_v3.obtener(tmp_path, p1) is not a    # la de p1 salió del registro
    assert layout_v3.obtener(tmp_path, p2) is b        # la de la otra instancia sigue viva
    assert len(b.filas(_img())) == 4
    try:
        a.filas(_img(7))                               # la suelta no resucita: error claro, sin sesión nueva
    except RuntimeError:
        pass
    else:
        raise AssertionError("una instancia soltada no debe volver a inferir")
    layout_v3.soltar(id(p1))
    layout_v3.soltar(id(p2))


def test_obtener_y_soltar_concurrentes_no_corrompen_el_registro(tmp_path):
    perfil = object()
    errores = []

    def ciclo():
        try:
            for _ in range(200):
                layout_v3.obtener(tmp_path, perfil)
                layout_v3.soltar(id(perfil))
        except Exception as exc:       # noqa: BLE001
            errores.append(exc)

    hilos = [threading.Thread(target=ciclo) for _ in range(6)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    layout_v3.soltar(id(perfil))
    assert not errores
