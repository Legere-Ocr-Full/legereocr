"""Serialización: JSON estricto, sustitutos sueltos, numeros extremos y traductor."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest

from legereocr.servicio.cola import Gestor
from legereocr.servicio.config import Configuracion
from legereocr.servicio.mcp_stdio import ServidorMcp
from tests import servicio_falsos as falsos


def _estricto(texto: str):
    def malo(c):
        raise ValueError("constante no estandar: " + c)
    return json.loads(texto, parse_constant=malo)


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    base = tmp_path_factory.mktemp("mcpc3")
    dentro = base / "docs"
    dentro.mkdir()
    g = Gestor(Configuracion(trabajadores=1, cola=2, plazo=3, tmp=str(base), precalentar=False),
               procesador=f"{falsos.__name__}:procesar", iniciador=f"{falsos.__name__}:iniciar")
    assert g.iniciar(esperar=60)
    yield ServidorMcp(g, [Path(os.path.realpath(dentro))])
    g.cerrar(gracia=1)


def _bucle(srv, lineas: list[bytes]):
    salida = io.BytesIO()
    srv.atender(io.BytesIO(b"".join(lineas)), salida)
    return salida.getvalue()


def test_mcp_id_con_sustituto_suelto_no_tumba_el_bucle(srv):
    datos = _bucle(srv, [b'{"jsonrpc":"2.0","id":"\\ud800","method":"ping"}\n',
                         b'{"jsonrpc":"2.0","id":7,"method":"ping"}\n'])
    respuestas = [_estricto(l.decode("utf-8")) for l in datos.splitlines()]
    assert respuestas[-1]["id"] == 7


def test_mcp_metodo_con_sustituto_suelto_no_tumba_el_bucle(srv):
    datos = _bucle(srv, [b'{"jsonrpc":"2.0","id":1,"method":"\\ud800x"}\n',
                         b'{"jsonrpc":"2.0","id":7,"method":"ping"}\n'])
    respuestas = [_estricto(l.decode("utf-8")) for l in datos.splitlines()]
    assert respuestas[-1]["id"] == 7


@pytest.mark.parametrize("ident", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_mcp_id_no_finito_sale_como_json_estricto(srv, ident):
    datos = _bucle(srv, [b'{"jsonrpc":"2.0","id":' + ident.encode() + b',"method":"ping"}\n'])
    for linea in datos.splitlines():
        _estricto(linea.decode("utf-8"))


def test_no_finito_en_el_cuerpo_conserva_el_id_del_cliente():
    import json as _json
    from legereocr.servicio.mcp_stdio import _serializar
    salida = _json.loads(_serializar({"jsonrpc": "2.0", "id": 7, "result": {"confianza": float("nan")}}))
    assert salida["id"] == 7 and salida["error"]["code"] == -32603
