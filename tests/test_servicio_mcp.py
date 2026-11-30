"""Servidor MCP (stdio): rutas confinadas a las raíces (``..``, absolutas, enlaces, uniones, TOCTOU),
protocolo JSON-RPC y, con modelos (slow), una sesión real por subproceso."""

import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from legereocr.servicio.cola import Gestor
from legereocr.servicio.config import ConfigError, Configuracion, raices_mcp
from legereocr.servicio.mcp_stdio import (ArgumentosInvalidos, RutaNoPermitida, ServidorMcp, copiar_validado,
                                          resolver_ruta)
from tests import servicio_falsos as falsos


@pytest.fixture
def raiz(tmp_path):
    dentro = tmp_path / "permitida"
    (dentro / "sub").mkdir(parents=True)
    (dentro / "sub" / "doc.png").write_bytes(falsos.cuerpo("ECO"))
    fuera = tmp_path / "secreta"
    fuera.mkdir()
    (fuera / "clave.png").write_bytes(falsos.cuerpo("SECRETO"))
    return dentro, fuera


def test_rutas_dentro_y_fuera(raiz):
    dentro, fuera = raiz
    raices = [Path(os.path.realpath(dentro))]
    assert resolver_ruta(str(dentro / "sub" / "doc.png"), raices).name == "doc.png"
    assert resolver_ruta("sub/doc.png", raices).name == "doc.png"            # relativa a la primera raíz
    for mala in (str(dentro / ".." / "secreta" / "clave.png"), "../secreta/clave.png", str(fuera / "clave.png"),
                 "sub/../../secreta/clave.png", str(dentro / "sub"), str(dentro / "no.png"), "a\x00b", "",
                 None, 5, "\\\\servidor\\recurso\\doc.png", str(dentro) + "x" + os.sep + "doc.png"):
        with pytest.raises(RutaNoPermitida):
            resolver_ruta(mala, raices)


@pytest.mark.skipif(sys.platform != "win32", reason="SMB por rutas UNC solo en Windows")
def test_ruta_unc_se_rechaza_sin_tocar_la_red(raiz, monkeypatch):
    """realpath(\\\\host\\x) conectaría por SMB (fuga del hash NTLM): se rechaza antes, sin abrir nada."""
    dentro, _ = raiz
    abiertas = []
    original = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p, *a, **k: abiertas.append(str(p)) or original(p, *a, **k))
    raices = [Path(original(dentro))]
    for unc in ("\\\\atacante.invalid\\recurso\\x.png", "//atacante.invalid/recurso/x.png",
                "\\\\?\\UNC\\atacante.invalid\\r\\x.png", "\\\\.\\pipe\\legere", "/\\atacante.invalid\\r\\x.png"):
        with pytest.raises(RutaNoPermitida):
            resolver_ruta(unc, raices)
    assert abiertas == []
    assert resolver_ruta("sub/doc.png", raices).name == "doc.png"      # lo relativo sigue resolviendo


def test_prefijo_de_nombre_no_es_estar_dentro(tmp_path):
    (tmp_path / "datos").mkdir()
    (tmp_path / "datos2").mkdir()
    (tmp_path / "datos2" / "x.png").write_bytes(falsos.cuerpo("X"))
    with pytest.raises(RutaNoPermitida):
        resolver_ruta(str(tmp_path / "datos2" / "x.png"), [tmp_path / "datos"])


@pytest.mark.skipif(sys.platform != "win32", reason="uniones (junctions) solo en Windows")
def test_union_que_apunta_fuera_se_rechaza(raiz):
    import _winapi
    dentro, fuera = raiz
    _winapi.CreateJunction(str(fuera), str(dentro / "atajo"))
    with pytest.raises(RutaNoPermitida):
        resolver_ruta(str(dentro / "atajo" / "clave.png"), [Path(os.path.realpath(dentro))])


def test_enlace_simbolico_que_apunta_fuera_se_rechaza(raiz):
    dentro, fuera = raiz
    try:
        os.symlink(fuera / "clave.png", dentro / "enlace.png")
    except (OSError, NotImplementedError):
        pytest.skip("sin permiso para crear enlaces simbólicos")
    with pytest.raises(RutaNoPermitida):
        resolver_ruta(str(dentro / "enlace.png"), [Path(os.path.realpath(dentro))])


def test_descriptor_fuera_de_raiz_se_rechaza_toctou(raiz, tmp_path):
    """Simula el resultado de cambiar un componente entre validar y abrir: lo que se abre está fuera."""
    dentro, fuera = raiz
    destino = tmp_path / "trabajo"
    destino.mkdir()
    with pytest.raises(RutaNoPermitida):
        copiar_validado(fuera / "clave.png", [Path(os.path.realpath(dentro))], destino, 2 ** 20)
    assert not list(destino.iterdir())
    copia = copiar_validado(dentro / "sub" / "doc.png", [Path(os.path.realpath(dentro))], destino, 2 ** 20)
    assert copia.name == "entrada.png" and copia.read_bytes() == falsos.cuerpo("ECO")
    with pytest.raises(ArgumentosInvalidos):
        copiar_validado(dentro / "sub" / "doc.png", [Path(os.path.realpath(dentro))], destino, 10)


def test_raices_mal_configuradas(tmp_path):
    with pytest.raises(ConfigError):
        raices_mcp([str(tmp_path / "no-existe")])
    assert raices_mcp([str(tmp_path)]) == [Path(os.path.realpath(tmp_path))]


@pytest.fixture(scope="module")
def servidor(tmp_path_factory):
    base = tmp_path_factory.mktemp("mcp")
    dentro = base / "docs"
    dentro.mkdir()
    (dentro / "a.png").write_bytes(falsos.cuerpo("ECO-MCP"))
    (dentro / "lento.png").write_bytes(falsos.cuerpo("DORMIR:30"))
    (base / "fuera.png").write_bytes(falsos.cuerpo("SECRETO"))
    g = Gestor(Configuracion(trabajadores=1, cola=2, plazo=3, tmp=str(base), precalentar=False),
               procesador=f"{falsos.__name__}:procesar", iniciador=f"{falsos.__name__}:iniciar")
    assert g.iniciar(esperar=60)
    yield ServidorMcp(g, [Path(os.path.realpath(dentro))]), dentro, base
    g.cerrar(gracia=1)


def _llamar(srv, nombre, argumentos, ident=1):
    return srv.manejar({"jsonrpc": "2.0", "id": ident, "method": "tools/call",
                        "params": {"name": nombre, "arguments": argumentos}})


def test_protocolo_basico(servidor):
    srv, _, _ = servidor
    r = srv.manejar({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                     "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                "clientInfo": {"name": "prueba", "version": "1"}}})
    assert r["result"]["protocolVersion"] == "2025-06-18" and "tools" in r["result"]["capabilities"]
    assert srv.manejar({"jsonrpc": "2.0", "id": 9, "method": "initialize",
                        "params": {"protocolVersion": "1999-01-01"}})["result"]["protocolVersion"] == "2025-06-18"
    assert srv.manejar({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    nombres = {h["name"] for h in srv.manejar({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
    assert nombres == {"ocr", "markdown", "ubicar"}
    assert srv.manejar({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}
    assert srv.manejar({"jsonrpc": "2.0", "id": 3, "method": "rm -rf"})["error"]["code"] == -32601
    assert srv.manejar({"id": 4, "method": "ping"})["error"]["code"] == -32600
    assert _llamar(srv, "shell", {})["error"]["code"] == -32602
    assert _llamar(srv, "ocr", {"ruta": "a.png", "extra": 1})["error"]["code"] == -32602
    assert _llamar(srv, "ubicar", {"ruta": "a.png"})["error"]["code"] == -32602


def test_herramienta_ocr_y_rutas(servidor):
    srv, dentro, base = servidor
    r = _llamar(srv, "ocr", {"ruta": str(dentro / "a.png")})["result"]
    assert r["isError"] is False
    datos = json.loads(r["content"][0]["text"])
    assert datos["sha256"] == hashlib.sha256(falsos.cuerpo("ECO-MCP")).hexdigest() and datos["tipo"] == "texto"
    r = _llamar(srv, "markdown", {"ruta": "../fuera.png"})["result"]
    assert r["isError"] and "ruta no permitida" in r["content"][0]["text"]
    assert "SECRETO" not in json.dumps(r)
    r = _llamar(srv, "ubicar", {"ruta": "a.png", "valor": "202600000926", "umbral": 0.9})["result"]
    assert json.loads(r["content"][0]["text"])["params"] == {"valor": "202600000926", "umbral": 0.9}
    r = _llamar(srv, "ocr", {"ruta": "lento.png"})["result"]          # mismos plazos que el servicio
    assert r["isError"] and "plazo_agotado" in r["content"][0]["text"]
    assert srv.gestor.resumen()["guardados"] == 0                       # nada queda en la carpeta temporal


def test_bucle_stdio_errores_de_transporte(servidor):
    srv, _, _ = servidor
    entrada = io.BytesIO(b"{no json\n" + b'[{"jsonrpc":"2.0","id":1,"method":"ping"}]\n'
                         + b"x" * (1024 * 1024 + 10) + b"\n\n"
                         + b'{"jsonrpc":"2.0","id":7,"method":"ping"}\n')
    salida = io.BytesIO()
    srv.atender(entrada, salida)
    respuestas = [json.loads(linea) for linea in salida.getvalue().splitlines()]
    assert [r.get("error", {}).get("code") for r in respuestas] == [-32700, -32600, -32600, None]
    assert respuestas[-1] == {"jsonrpc": "2.0", "id": 7, "result": {}}


@pytest.mark.slow
def test_mcp_e2e_subproceso_con_modelos(tmp_path):
    from tests.test_servicio import _imagen_texto
    (tmp_path / "doc.png").write_bytes(_imagen_texto())
    errores = open(tmp_path / "stderr.txt", "wb")
    proc = subprocess.Popen([sys.executable, "-m", "legereocr.servicio.mcp_stdio", "--raiz", str(tmp_path)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errores)
    try:
        def enviar(m):
            proc.stdin.write(json.dumps(m).encode() + b"\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())   # cada línea de stdout es JSON-RPC válido
        enviar({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}}})
        r = enviar({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "ocr", "arguments": {"ruta": "doc.png"}}})
        assert r["result"]["isError"] is False and "202600000926" in r["result"]["content"][0]["text"], r
        r = enviar({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "ocr", "arguments": {"ruta": sys.executable}}})
        assert r["result"]["isError"] is True
    finally:
        proc.stdin.close()
        t0 = time.monotonic()
        proc.wait(60)
        errores.close()
        assert time.monotonic() - t0 < 60
