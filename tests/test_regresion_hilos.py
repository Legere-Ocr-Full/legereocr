"""Hilos: estado compartido entre hilos del MISMO proceso (usuario con varios hilos, pool interno).

Las carreras se fuerzan con eventos en el punto exacto de la ventana; nada depende de la suerte del planificador.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from legereocr.salidas import fuentes_id, maqueta

_PLAZO = 5.0


def _simular(ok: bool) -> None:
    """Corre la simulación de cortes REAL con renglones cuyo resultado se conoce: dos renglones de 2 y 1 palabras;
    con salto duro el corte voraz reproduce [2, 1] (ok); sin salto y con mucho ancho junta las 3 palabras (no ok)."""
    r = [maqueta.Renglon([maqueta.Tramo("uno dos", 12.0)], salto=ok), maqueta.Renglon([maqueta.Tramo("tres", 12.0)])]
    maqueta._ajustar_renglones(r, 2, 10_000.0, 0.0)


def _lineas():
    return [SimpleNamespace(tam=13.0, escala=1.0), SimpleNamespace(tam=12.0, escala=1.0)]


def test_ajuste_fit_dos_hilos_no_se_cruzan_el_resultado_de_la_simulacion(monkeypatch):
    """``_parrafo_de_lineas`` vaciaba la lista GLOBAL ``_AJ_OK``, simulaba y leía ``[-1]``: si otro hilo simulaba en
    medio, A leía el resultado de B. Aquí A nunca reproduce el corte (en serie baja de tamaño y acaba en el respaldo
    sin ``pal``) y B siempre lo reproduce; con la carrera A se quedaba con su PRIMER intento."""
    monkeypatch.setattr(fuentes_id, "AJUSTES", {"fit": 1.0, "pal": 1.0})
    a_simulo, b_simulo = threading.Event(), threading.Event()
    llamadas: dict[str, list] = {"A": [], "B": []}

    def falso(lineas, ext, rt, ctx, tope):
        quien = threading.current_thread().name
        llamadas[quien].append((tope, maqueta._ajuste("pal")))
        if quien == "A":
            _simular(False)
            if len(llamadas["A"]) == 1:             # primer intento de A: B simula ANTES de que A lea el resultado
                a_simulo.set()
                assert b_simulo.wait(_PLAZO)
        else:
            assert a_simulo.wait(_PLAZO)
            _simular(True)
            b_simulo.set()
        return (tope, maqueta._ajuste("pal"))

    monkeypatch.setattr(maqueta, "_parrafo_de_lineas_", falso)
    res: dict = {}
    hilos = [threading.Thread(target=lambda q=q: res.__setitem__(q, maqueta._parrafo_de_lineas(_lineas(), None, None, None)),
                              name=q) for q in ("A", "B")]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(_PLAZO * 2)
    assert res["B"] == (None, 1.0)
    # en serie A acaba en el respaldo (sin ``pal``) tras probar 12.5 pt
    assert res["A"] == (None, 0.0), llamadas["A"]
    assert [t for t, _ in llamadas["A"]] == [None, 12.5, None]


def test_ajuste_fit_respaldo_concurrente_no_deja_pal_en_cero(monkeypatch):
    """El respaldo ponía ``AJUSTES["pal"] = 0.0`` en el dict GLOBAL y lo restauraba en ``finally``. Mientras, otro hilo
    (1) leía 0.0 y maquetaba sin ``pal`` aunque estaba activo, y (2) si entraba a su propio respaldo guardaba ese 0.0 y
    lo restauraba DESPUÉS: ``pal`` quedaba apagado para todo el proceso."""
    monkeypatch.setattr(fuentes_id, "AJUSTES", {"fit": 1.0, "pal": 1.0})
    b_empezo, a_en_respaldo, b_en_respaldo, a_salio = (threading.Event() for _ in range(4))
    vistos: dict[str, list] = {"A": [], "B": []}

    def falso(lineas, ext, rt, ctx, tope):
        quien = threading.current_thread().name
        pal = maqueta._ajuste("pal")
        vistos[quien].append((tope, pal))
        _simular(False)
        if quien == "A" and len(vistos["A"]) == 1:
            assert b_empezo.wait(_PLAZO)            # B ya pasó la compuerta ``fit and pal`` con ``pal`` activo
        elif quien == "A" and not pal:              # A en su respaldo: espera a que B entre al suyo
            a_en_respaldo.set()
            assert b_en_respaldo.wait(_PLAZO)
        elif quien == "B" and len(vistos["B"]) == 1:
            b_empezo.set()
            assert a_en_respaldo.wait(_PLAZO)       # B sigue mientras A está en su respaldo
        elif quien == "B" and not pal and tope is None:
            b_en_respaldo.set()
            assert a_salio.wait(_PLAZO)             # A restaura primero; B, después
        return (tope, pal)

    monkeypatch.setattr(maqueta, "_parrafo_de_lineas_", falso)
    res: dict = {}

    def correr(q):
        res[q] = maqueta._parrafo_de_lineas(_lineas(), None, None, None)
        if q == "A":
            a_salio.set()

    hilos = [threading.Thread(target=correr, args=(q,), name=q) for q in ("A", "B")]
    hilos[0].start()
    hilos[1].start()
    for h in hilos:
        h.join(_PLAZO * 3)
    assert fuentes_id.AJUSTES.get("pal") == 1.0, fuentes_id.AJUSTES
    # B probó su intento de 12.5 pt CON ``pal`` (como en serie), no con el 0.0 del respaldo de A
    assert vistos["B"][:2] == [(None, 1.0), (12.5, 1.0)], vistos["B"]
    assert res["A"] == res["B"] == (None, 0.0)


# ----------------------------------------------------------------- MCP: cancelación que llega con el trabajo ya hecho

def test_mcp_cancelacion_tardia_no_borra_el_resultado_que_se_esta_leyendo(tmp_path, monkeypatch):
    """La cancelación de un ``tools/call`` cuyo trabajo YA terminó pero cuyo hilo aún no lo leyó (ventana entre el aviso
    de fin y ``_en_vuelo.pop``) llamaba ``Gestor.cancelar``, que con un trabajo terminado lo OLVIDA y borra su carpeta:
    el hilo leía un archivo borrado y respondía -32603 «error interno» (y lo registraba como error) a una llamada que
    había salido bien. Ahora la llamada responde su resultado y la carpeta se borra una sola vez, al final."""
    import os
    from pathlib import Path

    from legereocr.servicio.cola import Gestor
    from legereocr.servicio.config import Configuracion
    from legereocr.servicio.mcp_stdio import ServidorMcp
    from tests import servicio_falsos as falsos

    dentro = tmp_path / "docs"
    dentro.mkdir()
    (dentro / "rapido.png").write_bytes(falsos.cuerpo("DORMIR:0.1"))
    g = Gestor(Configuracion(trabajadores=1, cola=8, plazo=30, tmp=str(tmp_path / "srv"), precalentar=False),
               procesador=f"{falsos.__name__}:procesar", iniciador=f"{falsos.__name__}:iniciar")
    assert g.iniciar(esperar=60)
    try:
        srv = ServidorMcp(g, [Path(os.path.realpath(dentro))])
        original = g.al_terminar

        def al_terminar(t, aviso):
            def tarde():
                # el cliente cancela justo cuando el trabajo acaba: llega antes de que el hilo de la llamada despierte
                srv.manejar({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 7}})
                aviso()
            original(t, tarde)

        monkeypatch.setattr(g, "al_terminar", al_terminar)
        r = srv.manejar({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                         "params": {"name": "ocr", "arguments": {"ruta": "rapido.png"}}})
        assert "error" not in r, r
        assert r["result"]["isError"] is False, r
        assert not srv._en_vuelo and g.resumen()["guardados"] == 0
    finally:
        g.cerrar(gracia=1)
