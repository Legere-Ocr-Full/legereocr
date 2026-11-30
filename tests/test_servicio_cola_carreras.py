"""Carreras y fallos parciales de la cola del servicio (``legereocr/servicio/cola.py``), sin procesos.

Cada prueba fija el orden de los hilos con eventos (o simula el fallo exacto): falla con el código anterior a la
revisión de oct-2026 y pasa con el actual.
"""
from __future__ import annotations

import shutil
import threading

import pytest

pytest.importorskip("starlette")

from legereocr.servicio import cola as modulo_cola  # noqa: E402
from legereocr.servicio.cola import Gestor, Metricas, Trabajo  # noqa: E402
from legereocr.servicio.config import Configuracion  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402

PROC = f"{falsos.__name__}:procesar"
INI = f"{falsos.__name__}:iniciar"


@pytest.fixture
def gestor(tmp_path):
    g = Gestor(Configuracion(tmp=str(tmp_path)), procesador=PROC, iniciador=INI)
    yield g
    shutil.rmtree(g.raiz, ignore_errors=True)


def _trabajo(g: Gestor, estado: str = "en_curso", con_resultado: bool = True) -> Trabajo:
    ident, carpeta = g.nueva_carpeta()
    if con_resultado:
        (carpeta / "resultado.json").write_text("{}", encoding="utf-8")
    t = Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "e.png", estado=estado)
    g._trabajos[ident] = t
    return t


class _ProcesoMuerto:
    exitcode = 1

    def is_alive(self):
        return False

    def kill(self):
        pass

    def join(self, *_):
        pass


class _TuberiaRota:
    """Lo que hace ``PipeConnection`` en Windows cuando el hijo ya murió: ``poll`` lanza (WinError 109)."""

    def send(self, _):
        pass

    def poll(self, *_):
        raise BrokenPipeError(109, "The pipe has been ended")

    def recv(self):
        raise EOFError

    def close(self):
        pass


def test_tuberia_rota_en_poll_no_mata_la_ranura(gestor):
    """Antes BrokenPipeError salía de ``_ejecutar``: moría el hilo de la ranura y el trabajo quedaba en curso."""
    t = _trabajo(gestor)
    ranura = gestor._ranuras[0]
    ranura.proceso, ranura.conn = _ProcesoMuerto(), _TuberiaRota()
    ranura._ejecutar(t)
    assert t.estado == "fallido" and t.error["codigo"] == "trabajador_caido"
    assert gestor.metricas.contadores.get("muertes_total") == 1


def test_error_inesperado_en_la_ranura_cierra_el_trabajo(gestor, monkeypatch):
    t = _trabajo(gestor)
    ranura = gestor._ranuras[0]
    avisado = threading.Event()
    gestor.al_terminar(t, avisado.set)

    def revienta(_t):
        raise RuntimeError("fallo interno simulado")

    monkeypatch.setattr(ranura, "_ejecutar", revienta)
    ranura._ejecutar_seguro(t)                      # no lanza: el hilo de la ranura sigue
    assert t.estado == "fallido" and t.error["http"] == 500 and avisado.is_set()
    assert "simulado" not in t.error["mensaje"]     # sin detalles internos hacia el cliente


def test_limpieza_que_lanza_publica_el_estado_y_avisa(gestor, monkeypatch):
    """Antes ``cerrando`` quedaba puesto y el trabajo ``en_curso`` para siempre (cupo perdido, aviso perdido)."""
    t = _trabajo(gestor)
    avisado = threading.Event()
    gestor.al_terminar(t, avisado.set)

    def borrar_denegado(_carpeta):
        raise PermissionError(13, "acceso denegado")

    monkeypatch.setattr(modulo_cola, "_borrar", borrar_denegado)
    gestor._terminar(t, "fallido", error={"codigo": "x", "mensaje": "y", "http": 422})
    assert t.estado == "fallido" and avisado.is_set() and t.dir in gestor._por_borrar
    assert gestor.resumen()["en_curso"] == 0


def test_limpieza_que_lanza_con_resultado_no_lo_publica_como_terminado(gestor, monkeypatch):
    t = _trabajo(gestor)

    def revienta(_t, _conservar):
        raise OSError("disco")

    monkeypatch.setattr(gestor, "_limpiar_carpeta", revienta)
    gestor._terminar(t, "terminado", resultado={"archivo": "resultado.json", "paginas": 1})
    assert t.estado == "fallido" and t.resultado is None and t.dir in gestor._por_borrar


@pytest.mark.parametrize("resultado", [
    {"archivo": "../fuera.txt", "paginas": 1},
    {"archivo": "..", "paginas": 1},
    {"archivo": "C:fuera.txt", "paginas": 1},
    {"archivo": "a\\b.txt", "paginas": 1},
    {"archivo": "resultado.json:flujo", "paginas": 1},
    {"archivo": None, "paginas": 1},
    {"archivo": "resultado.json", "paginas": "muchas"},
    {"archivo": "resultado.json", "paginas": True},
    ["resultado.json"],
])
def test_resultado_malformado_del_trabajador_falla_sin_romper(gestor, resultado):
    """Antes ``int(paginas)`` lanzaba DESPUÉS de tomar los avisos (se perdían) y un ``archivo`` con ruta
    llegaba a ``t.dir / archivo`` en la descarga."""
    t = _trabajo(gestor)
    avisado = threading.Event()
    gestor.al_terminar(t, avisado.set)
    gestor._terminar(t, "terminado", resultado=resultado)
    assert t.estado == "fallido" and t.error["codigo"] == "resultado_invalido" and t.resultado is None
    assert avisado.is_set() and gestor.resumen()["en_curso"] == 0


@pytest.mark.parametrize("error", [None, "texto", {"codigo": 3, "mensaje": ["x"], "http": "500"},
                                   {"codigo": "c", "mensaje": "m", "http": 200}, {"http": True}])
def test_error_malformado_del_trabajador_se_sanea(gestor, error):
    t = _trabajo(gestor, con_resultado=False)
    gestor._terminar(t, "fallido", error=error)
    if error is None:
        assert t.error is None
    else:
        assert isinstance(t.error["codigo"], str) and isinstance(t.error["mensaje"], str)
        assert t.error["http"] == 500
        assert t.vista()["error"]["codigo"] == t.error["codigo"]


def test_cancelar_un_encolado_que_el_apagado_ya_saco_de_la_cola(gestor, monkeypatch):
    """Carrera: ``_fallar_si_nadie_arranca`` (o ``cerrar``) vacía la cola y, antes de que su ``_terminar``
    publique, el cliente cancela. Antes ``_cola.remove`` lanzaba ValueError (500 al cliente)."""
    t = _trabajo(gestor, estado="en_cola", con_resultado=False)
    gestor._cola.append(t)
    entro, seguir = threading.Event(), threading.Event()
    terminar = gestor._terminar

    def terminar_lento(tr, *a, **k):
        entro.set()
        assert seguir.wait(5)
        return terminar(tr, *a, **k)

    monkeypatch.setattr(gestor, "_terminar", terminar_lento)
    gestor._ranuras[0].fallos_arranque = 1      # como en ``_bucle``: se llama tras un arranque fallido
    hilo = threading.Thread(target=gestor._fallar_si_nadie_arranca)
    hilo.start()
    assert entro.wait(5)
    try:
        assert gestor.cancelar(t.id) is t            # ya no está en la cola, pero sigue 'en_cola'
    finally:
        seguir.set()
        hilo.join(5)
    assert t.estado == "fallido"


def test_doble_terminacion_publica_una_sola_vez(gestor):
    t = _trabajo(gestor)
    avisos = []
    gestor.al_terminar(t, lambda: avisos.append(1))
    barrera = threading.Barrier(8)

    def cerrar(i):
        barrera.wait()
        gestor._terminar(t, "terminado" if i % 2 else "fallido",
                         resultado={"archivo": "resultado.json", "paginas": 1}, error={"codigo": "x"})

    hilos = [threading.Thread(target=cerrar, args=(i,)) for i in range(8)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(5)
    c = gestor.metricas.contadores
    assert avisos == [1] and c.get("trabajos_terminado_total", 0) + c.get("trabajos_fallido_total", 0) == 1


def test_metricas_sin_sumas_perdidas_entre_hilos():
    """Las ranuras suman sin el candado del gestor. Se fuerza el entrelazado: otro hilo suma justo entre la
    lectura y la escritura del contador. Antes quedaba 1 (una suma perdida); con el candado, 2."""
    m = Metricas()
    otro: list[threading.Thread] = []

    class Intruso(dict):
        def get(self, clave, defecto=None):
            valor = super().get(clave, defecto)
            if not otro:
                h = threading.Thread(target=m.sumar, args=(clave,))
                otro.append(h)
                h.start()
                h.join(0.3)                          # sin candado termina aquí dentro; con candado espera
            return valor

    m.contadores = Intruso()
    m.sumar("muertes_total")
    otro[0].join(5)
    assert m.contadores["muertes_total"] == 2
