"""Cola del servicio: un arranque fallido no tumba lo encolado mientras otro trabajador todavía arranca.

Escenario (ráfaga de cancelaciones con 2 trabajadores): el cliente cancela los dos trabajos en curso, las dos ranuras
matan su proceso y recargan modelos a la vez; si el arranque de una falla, antes fallaban con 503 TODOS los trabajos
en cola de todos los clientes aunque la otra ranura estuviera a punto de quedar lista.
"""
from __future__ import annotations

import shutil
import threading

import pytest

pytest.importorskip("starlette")

from legereocr.servicio.cola import Gestor, Trabajo  # noqa: E402
from legereocr.servicio.config import Configuracion  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402

PROC = f"{falsos.__name__}:procesar"
INI = f"{falsos.__name__}:iniciar"


class _Vivo:
    def is_alive(self):
        return True

    def kill(self):
        pass

    def join(self, *_):
        pass


class _Tuberia:
    def send(self, _):
        pass

    def close(self):
        pass


@pytest.fixture
def gestor2(tmp_path):
    g = Gestor(Configuracion(tmp=str(tmp_path), trabajadores=2), procesador=PROC, iniciador=INI)
    g._admite = True
    yield g
    with g._cond:
        g._cerrado = True
        g._cond.notify_all()
    for r in g._ranuras:
        if r.hilo.is_alive():
            r.hilo.join(5)
    shutil.rmtree(g.raiz, ignore_errors=True)


def _encolar(g: Gestor, n: int) -> list[Trabajo]:
    trabajos = []
    for _ in range(n):
        ident, carpeta = g.nueva_carpeta()
        t = Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "e.png")
        g._trabajos[ident] = t
        g._cola.append(t)
        trabajos.append(t)
    return trabajos


def _vigilar_fallos(g: Gestor, monkeypatch) -> tuple[threading.Event, threading.Event]:
    """Eventos: alguna ranura evaluó ``_fallar_si_nadie_arranca``; y esa evaluación falló lo encolado."""
    evaluado, fallo = threading.Event(), threading.Event()
    original = g._fallar_si_nadie_arranca

    def vigilado():
        hubo = original()
        if hubo:
            fallo.set()
        evaluado.set()
        return hubo
    monkeypatch.setattr(g, "_fallar_si_nadie_arranca", vigilado)
    return evaluado, fallo


def test_fallo_de_arranque_con_otro_trabajador_arrancando_no_falla_la_cola(gestor2, monkeypatch):
    g = gestor2
    trabajos = _encolar(g, 3)
    r0, r1 = g._ranuras
    evaluado, fallo = _vigilar_fallos(g, monkeypatch)
    r1_arrancando, soltar_r1, tomado = threading.Event(), threading.Event(), []
    tomado_ev = threading.Event()

    def arranque_lento():          # r1 recarga modelos tras una cancelación
        r1_arrancando.set()
        assert soltar_r1.wait(5)
        r1.proceso, r1.conn, r1.listo = _Vivo(), _Tuberia(), True
        return True

    def ejecutar(t):
        tomado.append(t)
        tomado_ev.set()
        with g._cond:
            g._cerrado = True
            g._cond.notify_all()

    monkeypatch.setattr(r0, "_arrancar", lambda: False)     # fallo pasajero de r0
    monkeypatch.setattr(r1, "_arrancar", arranque_lento)
    monkeypatch.setattr(r1, "_ejecutar_seguro", ejecutar)
    r1.hilo.start()
    assert r1_arrancando.wait(5)
    r0.hilo.start()
    assert evaluado.wait(5)
    estados = [t.estado for t in trabajos]
    soltar_r1.set()
    assert not fallo.is_set(), f"la cola falló con r1 aún arrancando: {estados}"
    assert estados == ["en_cola"] * 3
    assert tomado_ev.wait(5) and tomado[0] is trabajos[0]


def test_si_todos_los_trabajadores_fallan_lo_encolado_falla(gestor2, monkeypatch):
    """La garantía de siempre: sin ningún trabajador posible, la cola no espera para siempre."""
    g = gestor2
    trabajos = _encolar(g, 2)
    _, fallo = _vigilar_fallos(g, monkeypatch)
    for r in g._ranuras:
        monkeypatch.setattr(r, "_arrancar", lambda: False)
        r.hilo.start()
    assert fallo.wait(5)
    assert [t.estado for t in trabajos] == ["fallido", "fallido"]
    assert all(t.error["http"] == 503 for t in trabajos)


def test_rafaga_de_cancelaciones_del_mismo_trabajo_publica_una_vez(gestor2):
    """16 hilos cancelan a la vez el mismo trabajo en cola: sin excepción, un solo estado final, cupo devuelto."""
    g = gestor2
    objetivo, *otros = _encolar(g, 4)
    barrera = threading.Barrier(16, timeout=5)
    errores, devueltos = [], []

    def cancelar():
        try:
            barrera.wait()
            devueltos.append(g.cancelar(objetivo.id))
        except Exception as exc:  # noqa: BLE001
            errores.append(exc)
    hilos = [threading.Thread(target=cancelar) for _ in range(16)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(5)
    assert not errores
    assert objetivo.estado == "cancelado" and objetivo not in g._cola
    assert g.metricas.contadores.get("trabajos_cancelado_total") == 1
    assert all(d is None or d is objetivo for d in devueltos)
    with g._cond:
        assert g._activos() == len(otros)


def test_excepcion_al_crear_el_proceso_no_mata_la_ranura(tmp_path, monkeypatch):
    """``proceso.start()`` puede lanzar (OSError: archivo de paginación lleno). Antes el hilo de la ranura moría y,
    con un solo trabajador, lo encolado quedaba ``en_cola`` para siempre ocupando cupo."""
    g = Gestor(Configuracion(tmp=str(tmp_path), trabajadores=1), procesador=PROC, iniciador=INI)
    g._admite = True
    trabajos = _encolar(g, 2)
    _, fallo = _vigilar_fallos(g, monkeypatch)
    r = g._ranuras[0]

    def revienta():
        raise OSError("sin memoria virtual para crear el proceso")
    monkeypatch.setattr(r, "_arrancar", revienta)
    r.hilo.start()
    try:
        assert fallo.wait(5), "la ranura murió sin fallar lo encolado"
        assert r.hilo.is_alive()
        assert [t.estado for t in trabajos] == ["fallido", "fallido"]
    finally:
        with g._cond:
            g._cerrado = True
            g._cond.notify_all()
        r.hilo.join(5)
        shutil.rmtree(g.raiz, ignore_errors=True)
