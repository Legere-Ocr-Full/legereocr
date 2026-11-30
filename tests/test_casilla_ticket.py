"""Casilla del Word con rótulo (LEGERE_CASILLAS_ROTULO=1, opt-in)."""
from types import SimpleNamespace as NS

from legereocr.salidas import maqueta as M


def _pagina():
    ln = NS(texto="Fumador", caja=(60, 100, 200, 130), palabras=[NS(texto="Fumador", caja=(60, 100, 200, 130))])
    return NS(lineas=[ln])


def _cas(caja):
    return [{"caja": caja, "forma": "cuadrada", "estado": "marcada", "marca": "x"}]


def test_sin_variable_no_filtra(monkeypatch):
    monkeypatch.delenv("LEGERE_CASILLAS_ROTULO", raising=False)
    assert len(M._normalizar_casillas(_cas((900, 900, 930, 930)), [], _pagina())) == 1


def test_con_variable_casilla_real_se_conserva(monkeypatch):
    monkeypatch.setenv("LEGERE_CASILLAS_ROTULO", "1")
    assert len(M._normalizar_casillas(_cas((20, 100, 50, 130)), [], _pagina())) == 1


def test_con_variable_casilla_sin_texto_se_descarta(monkeypatch):
    monkeypatch.setenv("LEGERE_CASILLAS_ROTULO", "1")
    assert M._normalizar_casillas(_cas((900, 900, 930, 930)), [], _pagina()) == []


def test_con_variable_casilla_gigante_se_descarta(monkeypatch):
    monkeypatch.setenv("LEGERE_CASILLAS_ROTULO", "1")
    assert M._normalizar_casillas(_cas((20, 60, 100, 160)), [], _pagina()) == []
