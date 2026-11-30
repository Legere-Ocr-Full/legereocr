"""Glosario del dominio opt-in: ``glosario="dominio"`` lo pide; con dominio y sin glosario, queda vacío."""
from __future__ import annotations

import pytest

from legereocr import Legere


class _Capturado(Exception):
    pass


@pytest.fixture
def glosario_pedido(monkeypatch):
    """Sustituye ``Traductor`` por uno que anota el glosario recibido y corta antes del OCR."""
    visto: dict = {}

    class _Falso:
        def __init__(self, de, a, **kw):
            visto["glosario"] = kw["glosario"]
            raise _Capturado()

    monkeypatch.setattr("legereocr.traduccion.Traductor", _Falso)
    return visto


def _pedir(glosario, glosario_pedido, **kw):
    with pytest.raises(_Capturado):
        Legere(**kw).traducir("x.pdf", a="es", glosario=glosario)
    return glosario_pedido["glosario"]


def test_con_dominio_y_sin_glosario_el_glosario_queda_vacio(glosario_pedido):
    assert len(_pedir(None, glosario_pedido, dominio="es-legal").entradas) == 0


def test_glosario_dominio_se_pide_explicito_con_cualquiera_de_los_dos_nombres(glosario_pedido):
    assert len(_pedir("dominio", glosario_pedido, dominio="es-legal").entradas) > 100
    assert len(_pedir("Domain", glosario_pedido, dominio="es-legal").entradas) > 100


def test_dict_del_usuario_va_solo_aunque_haya_dominio(glosario_pedido):
    g = _pedir({"supervisor": ("interventor", "m")}, glosario_pedido, dominio="es-legal")
    assert len(g.entradas) == 1


def test_glosario_dominio_sin_dominio_o_valor_raro_falla_claro(glosario_pedido):
    with pytest.raises(ValueError, match="dominio"):
        Legere().traducir("x.pdf", a="es", glosario="dominio")
    with pytest.raises(ValueError, match="glosario"):
        Legere(dominio="es-legal").traducir("x.pdf", a="es", glosario="otro")
