"""Re-ataque de la cola del servicio (oct-2026): la frontera con el proceso trabajador.

El trabajador analiza documentos hostiles con parsers en C; lo que manda al gestor se trata como no confiable. Cada
prueba falla con el código anterior al re-ataque.
"""
from __future__ import annotations

import multiprocessing as mp
import pickle
import shutil
import threading

import pytest

pytest.importorskip("starlette")

from legereocr.servicio import cola as modulo_cola  # noqa: E402
from legereocr.servicio.cola import Gestor, Ranura, Trabajo  # noqa: E402
from legereocr.servicio.config import Configuracion  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402

PROC = f"{falsos.__name__}:procesar"
INI = f"{falsos.__name__}:iniciar"
_EJECUTADO: list = []


def _marcar(*_):
    _EJECUTADO.append(1)
    return "x"


class _Bomba:
    """Lo que mandaría un trabajador comprometido: al deserializar, llama una función arbitraria."""

    def __reduce__(self):
        return (_marcar, ())


class _ProcesoVivo:
    exitcode = None

    def is_alive(self):
        return True

    def kill(self):
        pass

    def join(self, *_):
        pass


@pytest.fixture
def gestor(tmp_path):
    g = Gestor(Configuracion(tmp=str(tmp_path)), procesador=PROC, iniciador=INI)
    yield g
    shutil.rmtree(g.raiz, ignore_errors=True)


def _trabajo(g: Gestor) -> Trabajo:
    ident, carpeta = g.nueva_carpeta()
    (carpeta / "resultado.json").write_text("{}", encoding="utf-8")
    t = Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "e.png", estado="en_curso")
    g._trabajos[ident] = t
    return t


@pytest.mark.parametrize("archivo", ["NUL", "con", "CONIN$", "conout$", "nul.json", "COM1.txt", "LPT¹",
                                     "AUX .md", "resultado.json.", "resultado.json ", 'a"b.json'])
def test_nombre_de_dispositivo_o_que_windows_altera_es_invalido(gestor, archivo):
    """``carpeta\\NUL``, ``carpeta\\CON`` y ``carpeta\\CONIN$`` abren el dispositivo (medido): la descarga leería
    la consola del servicio. Un punto o espacio final lo quita Windows (otro archivo)."""
    t = _trabajo(gestor)
    gestor._terminar(t, "terminado", resultado={"archivo": archivo, "mime": "application/json", "paginas": 1})
    assert t.estado == "fallido" and t.error["codigo"] == "resultado_invalido"


def test_nombre_normal_sigue_valido(gestor):
    t = _trabajo(gestor)
    gestor._terminar(t, "terminado", resultado={"archivo": "resultado.json", "mime": "application/json",
                                                "paginas": 3})
    assert t.estado == "terminado" and gestor.metricas.paginas == 3


@pytest.mark.parametrize("resultado", [
    {"archivo": "resultado.json", "paginas": 10 ** 5000},          # str() lanza: /metricas rota para siempre
    {"archivo": "resultado.json", "paginas": 1, "mime": "text/plain\r\nX-Inyectada: 1"},
    {"archivo": "resultado.json", "paginas": 1, "mime": 7},
])
def test_paginas_o_mime_que_rompen_la_respuesta_son_invalidos(gestor, resultado):
    t = _trabajo(gestor)
    gestor._terminar(t, "terminado", resultado=resultado)
    assert t.estado == "fallido" and t.resultado is None
    str(gestor.metricas.paginas)                                    # lo que hace /metricas


def _tuberia():
    padre, hijo = mp.Pipe(duplex=True)
    return padre, hijo


def test_recibir_no_ejecuta_codigo_del_trabajador():
    _EJECUTADO.clear()
    padre, hijo = _tuberia()
    try:
        hijo.send_bytes(pickle.dumps(("resultado", {"archivo": _Bomba()})))
        with pytest.raises(pickle.UnpicklingError):
            modulo_cola._recibir(padre)
        assert _EJECUTADO == []
        hijo.send(("resultado", {"archivo": "r.json", "paginas": 2, "segundos": 0.5, "x": [None, True]}))
        assert modulo_cola._recibir(padre) == ("resultado", {"archivo": "r.json", "paginas": 2, "segundos": 0.5,
                                                              "x": [None, True]})
    finally:
        padre.close()
        hijo.close()


def test_resultado_con_pickle_malicioso_falla_el_trabajo_sin_ejecutarlo(gestor):
    """Antes ``conn.recv()`` deserializaba sin restricciones: el ``__reduce__`` corría en el gestor."""
    _EJECUTADO.clear()
    padre, hijo = _tuberia()
    r = Ranura(gestor, 0)
    r.proceso, r.conn = _ProcesoVivo(), padre
    t = _trabajo(gestor)
    try:
        hijo.send_bytes(pickle.dumps(("resultado", {"archivo": _Bomba(), "paginas": 1})))
        r._ejecutar_seguro(t)
    finally:
        hijo.close()
    assert _EJECUTADO == []
    assert t.estado == "fallido" and t.error["http"] == 500 and r.conn is None


def test_mensaje_enorme_del_trabajador_no_se_reserva_en_el_gestor(gestor):
    """Un "resultado" de más de 1 MiB: se corta en la cabecera (no se reserva) y el trabajador se recicla."""
    padre, hijo = _tuberia()
    r = Ranura(gestor, 0)
    r.proceso, r.conn = _ProcesoVivo(), padre
    t = _trabajo(gestor)

    def mandar():
        try:
            hijo.send(("resultado", {"archivo": "resultado.json", "relleno": "x" * (8 << 20)}))
        except OSError:
            pass                                      # el gestor cerró la tubería: es lo esperado
    hilo = threading.Thread(target=mandar, daemon=True)
    hilo.start()
    try:
        r._ejecutar_seguro(t)
    finally:
        hijo.close()
        hilo.join(10)
    assert t.estado == "fallido" and t.error["codigo"] == "trabajador_caido" and r.conn is None


def test_listo_malformado_no_mata_la_ranura(gestor, monkeypatch):
    """Antes ``info.get`` sobre un ``info`` que no es dict lanzaba fuera de ``_ejecutar_seguro``: moría el hilo."""
    padre, hijo = _tuberia()

    class _Nada:
        def close(self):
            pass

    class _Ctx:
        def Pipe(self, duplex=True):
            return (padre, _Nada()) if duplex else (_Nada(), _Nada())   # el de un sentido: cancelaciones

        def Process(self, **_):
            p = _ProcesoVivo()
            p.start = lambda: None
            return p
    monkeypatch.setattr(modulo_cola.mp, "get_context", lambda _: _Ctx())
    r = Ranura(gestor, 0)
    try:
        hijo.send(("listo", ["no", "es", "dict"]))
        assert r._arrancar() is True and r.listo and r.pid is None
    finally:
        padre.close()
        hijo.close()
