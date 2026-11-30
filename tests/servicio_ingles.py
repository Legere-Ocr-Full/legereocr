"""Ayuda para correr las pruebas de seguridad y de servicio EXISTENTES por las rutas, parámetros y
herramientas en inglés (API en inglés) sin tocarlas.

``rutas_en_ingles`` es una fixture ``autouse``: reescribe, en el momento de enviar, cada petición HTTP
(``http.client`` y sockets crudos) hacia su ruta y sus parámetros en inglés, y cada ``tools/call`` de MCP hacia
la herramienta y los argumentos en inglés. Las pruebas importadas siguen afirmando lo MISMO (las respuestas
conservan sus claves en español por defecto), así que un alias que se saltara un límite, el token, la tasa
o la idempotencia haría fallar la prueba original.
"""

from __future__ import annotations

import http.client
import json
import re
import socket

import pytest

from legereocr import _ingles as T

_CAMINOS = (("/v1/trabajos", "/v1/jobs"), ("/v1/sincrono/", "/v1/sync/"), ("/v1/lotes", "/v1/batches"))
_VALORES_MODO = {es: en for en, es in T.VALORES_MODO.items()}


def ruta_en(ruta: str) -> str:
    """``/v1/trabajos/ID/resultado?tipo=ocr&paginas=1`` -> ``/v1/jobs/ID/result?kind=ocr&pages=1``."""
    camino, sep, consulta = ruta.partition("?")
    for es, en in _CAMINOS:
        if camino.startswith(es):
            camino = en + camino[len(es):]
            break
    if camino.endswith("/resultado"):
        camino = camino[:-len("/resultado")] + "/result"
    camino = {"/salud": "/health", "/metricas": "/metrics"}.get(camino, camino)
    if not sep:
        return camino
    pares = []
    for par in consulta.split("&"):
        clave, eq, valor = par.partition("=")
        clave = T.HTTP_PARAMETROS.get(clave, clave)
        if clave == "kind":
            valor = T.HTTP_TIPOS.get(valor, valor)
        elif clave == "mode":
            valor = _VALORES_MODO.get(valor, valor)
        pares.append(clave + eq + valor)
    return camino + "?" + "&".join(pares)


def cuerpo_en(cuerpo: bytes) -> bytes:
    """Cuerpo JSON de un lote con sus campos en inglés (si no es JSON de lote, intacto)."""
    try:
        datos = json.loads(cuerpo)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return cuerpo
    if not isinstance(datos, dict):
        return cuerpo
    nuevo = {T.HTTP_LOTE.get(k, k): v for k, v in datos.items()}
    if isinstance(nuevo.get("kind"), str):
        nuevo["kind"] = T.HTTP_TIPOS.get(nuevo["kind"], nuevo["kind"])
    if isinstance(nuevo.get("documents"), list):
        nuevo["documents"] = [{T.HTTP_LOTE.get(k, k): v for k, v in d.items()} if isinstance(d, dict) else d
                              for d in nuevo["documents"]]
    if isinstance(nuevo.get("parameters"), dict):
        nuevo["parameters"] = {T.HTTP_PARAMETROS.get(k, k): v for k, v in nuevo["parameters"].items()}
    return json.dumps(nuevo).encode("utf-8")


_PETICION = re.compile(rb"^(GET|POST|DELETE|PUT|HEAD) (\S+) (HTTP/1\.[01])")


def _linea_cruda(datos):
    if not isinstance(datos, (bytes, bytearray)):
        return datos
    m = _PETICION.match(datos)
    if not m:
        return datos   # respuestas ("HTTP/...") y trozos de cuerpo: intactos
    nueva = ruta_en(m.group(2).decode("latin-1")).encode("latin-1")
    return bytes(datos[:m.start(2)]) + nueva + bytes(datos[m.end(2):])


def llamada_mcp_en(mensaje):
    """``tools/call`` con la herramienta y los argumentos en inglés (lo demás, intacto)."""
    if not (isinstance(mensaje, dict) and mensaje.get("method") == "tools/call"
            and isinstance(mensaje.get("params"), dict)):
        return mensaje
    params = dict(mensaje["params"])
    params["name"] = T.MCP_HERRAMIENTAS.get(params.get("name"), params.get("name")) \
        if isinstance(params.get("name"), str) else params.get("name")
    if isinstance(params.get("arguments"), dict):
        params["arguments"] = {T.MCP_ARGUMENTOS.get(k, k) if isinstance(k, str) else k: v
                               for k, v in params["arguments"].items()}
    return {**mensaje, "params": params}


@pytest.fixture(autouse=True)
def rutas_en_ingles(monkeypatch):
    put = http.client.HTTPConnection.putrequest
    pedir = http.client.HTTPConnection.request

    def putrequest(self, method, url, *a, **k):
        return put(self, method, ruta_en(url), *a, **k)

    def request(self, method, url, body=None, headers=None, **k):
        headers = headers or {}
        if isinstance(body, (bytes, bytearray)) and any(
                n.lower() == "content-type" and "json" in str(v) for n, v in headers.items()):
            body = cuerpo_en(bytes(body))
        return pedir(self, method, url, body=body, headers=headers, **k)

    monkeypatch.setattr(http.client.HTTPConnection, "putrequest", putrequest)
    monkeypatch.setattr(http.client.HTTPConnection, "request", request)
    envio, todo = socket.socket.send, socket.socket.sendall
    monkeypatch.setattr(socket.socket, "send", lambda self, datos, *a: envio(self, _linea_cruda(datos), *a))
    monkeypatch.setattr(socket.socket, "sendall", lambda self, datos, *a: todo(self, _linea_cruda(datos), *a))
    try:
        from legereocr.servicio.mcp_stdio import ServidorMcp
    except ImportError:   # pragma: no cover
        return
    manejar = ServidorMcp.manejar
    monkeypatch.setattr(ServidorMcp, "manejar", lambda self, m: manejar(self, llamada_mcp_en(m)))
