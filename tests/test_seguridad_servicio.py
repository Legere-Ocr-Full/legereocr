"""Auditoría A4: servicio HTTP y MCP. Cada corrección con su ataque y su uso legítimo.

Todo en 127.0.0.1 con puerto 0; procesadores falsos (``tests/servicio_falsos.py``) en procesos reales.
"""

import io
import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from legereocr.servicio import mcp_stdio  # noqa: E402
from legereocr.servicio.app import LOTES_SIMULTANEOS, Proteccion, clave_cliente  # noqa: E402
from legereocr.servicio.config import Configuracion  # noqa: E402
from legereocr.servicio.mcp_stdio import RutaNoPermitida, ServidorMcp, copiar_validado, resolver_ruta  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402
from tests.test_servicio import TOKEN, Servidor  # noqa: E402

WIN = sys.platform == "win32"


def _crudo(s: Servidor, datos: bytes, plazo: float = 3.0, medio_cierre: bool = True) -> tuple[bytes, bool]:
    """Manda bytes tal cual; devuelve lo recibido y si el servidor cerró la conexión."""
    c = socket.create_connection(("127.0.0.1", s.cfg.puerto), timeout=plazo)
    try:
        c.sendall(datos)
        # Media-cierre del lado de ESCRITURA tras mandar TODO el ataque: el servidor ve EOF y
        # cierra con FIN en vez de RST. Sin esto, al rechazar la petición (p. ej. framing CL+TE)
        # cierra con el cuerpo grande sin leer -> RST, y en Windows el RST DESCARTA lo que aún
        # estaba en el buffer de recepción del cliente: llegaban las cabeceras del 400 pero no su
        # cuerpo, y la prueba fallaba de forma intermitente solo con la suite cargada (carrera de
        # tiempos). No debilita el ataque: los bytes maliciosos ya se enviaron completos.
        # Las peticiones legítimas no lo usan: con Python 3.10 en Windows el EOF llega antes de la
        # respuesta, el servidor da la conexión por perdida y no contesta (ya piden `Connection: close`).
        try:
            if medio_cierre:
                c.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        recibido, cerrada = b"", False
        try:
            while True:
                b = c.recv(65536)
                if not b:
                    cerrada = True
                    break
                recibido += b
        except socket.timeout:
            pass
        except ConnectionResetError:   # cerrar con cuerpo sin leer manda RST
            cerrada = True
        return recibido, cerrada
    finally:
        c.close()


def _post(s: Servidor, extra: str, cuerpo: bytes, ruta: str = "/v1/trabajos?tipo=ocr") -> bytes:
    return (f"POST {ruta} HTTP/1.1\r\nHost: 127.0.0.1:{s.cfg.puerto}\r\nAuthorization: Bearer {TOKEN}\r\n"
            f"{extra}\r\n").encode() + cuerpo


def _chunked(cuerpo: bytes) -> bytes:
    return f"{len(cuerpo):x}\r\n".encode() + cuerpo + b"\r\n0\r\n\r\n"


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = Servidor(tmp_path_factory.mktemp("a4"), token=TOKEN, trabajadores=1, cola=6, plazo=4, tasa=0,
                 reciclar_trabajos=0, max_cuerpo=8 * 2 ** 20)
    yield s
    s.cerrar()


# ----------------------------------------------------------------- framing (request smuggling)

def test_content_length_y_transfer_encoding_a_la_vez_400_y_cierre(srv):
    """Ataque: h11 enmarcaba por chunked e ignoraba el largo (202); un proxy que use el largo vería otra petición
    escondida en el cuerpo, y la reserva de disco se hacía con el largo falso (3 bytes para 3 MB)."""
    cuerpo = falsos.cuerpo("ECO", b"\0" * 300_000)
    oculta = f"GET /metricas HTTP/1.1\r\nHost: 127.0.0.1:{srv.cfg.puerto}\r\n\r\n".encode()
    # Cuerpo CORTO para el ataque: el servidor rechaza por las cabeceras (CL+TE) sin leer el cuerpo
    # y cierra con `Connection: close`; si quedaran 300 KB sin leer, Windows cerraría con RST y el
    # RST descartaría el cuerpo del 400 ya en el buffer del cliente (fallo intermitente). Un cuerpo
    # corto lo drena asyncio al parsear las cabeceras, el cierre es FIN y el 400 llega entero. El
    # ataque no se debilita: sigue habiendo CL:3 con un cuerpo chunked mucho mayor y la petición
    # escondida tras el terminador. Los casos legítimos de abajo sí mandan el cuerpo real (300 KB).
    atq = falsos.cuerpo("ECO", b"\0" * 2000)
    r, cerrada = _crudo(srv, _post(srv, "Content-Type: application/octet-stream\r\nContent-Length: 3\r\n"
                                        "Transfer-Encoding: chunked\r\n", _chunked(atq) + oculta))
    assert r.startswith(b"HTTP/1.1 400") and b"cuerpo_invalido" in r
    assert r.count(b"HTTP/1.1 ") == 1 and cerrada                 # la petición escondida no se atiende
    # uso legítimo: solo chunked, o solo largo
    r, _ = _crudo(srv, _post(srv, "Content-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\n"
                                  "Connection: close\r\n", _chunked(cuerpo)), medio_cierre=False)
    assert r.startswith(b"HTTP/1.1 202")
    r, _ = _crudo(srv, _post(srv, f"Content-Type: application/octet-stream\r\nContent-Length: {len(cuerpo)}\r\n"
                                  "Connection: close\r\n", cuerpo), medio_cierre=False)
    assert r.startswith(b"HTTP/1.1 202")


# ----------------------------------------------------------------- restos en disco

def _carpeta(s: Servidor, ident: str) -> Path:
    return s.gestor.raiz / ident


def _en_disco(s: Servidor) -> int:
    return sum(p.stat().st_size for p in s.gestor.raiz.rglob("*") if p.is_file() and p.name != ".pid")


def _esperar(cond, plazo=20.0):
    limite = time.monotonic() + plazo
    while time.monotonic() < limite:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_trabajo_cancelado_vencido_o_fallido_no_deja_restos(srv):
    """Ataque: cancelar, dejar vencer o hacer fallar un trabajo a mitad de su salida dejaba esa salida y los
    temporales hasta ``retencion`` sin contarlos (medido: 15.7 MB en disco, 53 bytes contados)."""
    ids = {}
    st, _, b = srv.pedir("POST", "/v1/trabajos?tipo=pdf", falsos.cuerpo("PARCIAL:2:30"), token=TOKEN)
    ids["cancelado"] = json.loads(b)["id"]
    assert _esperar(lambda: (_carpeta(srv, ids["cancelado"]) / "temporal.bin").exists())
    srv.pedir("DELETE", f"/v1/trabajos/{ids['cancelado']}", token=TOKEN)
    st, _, b = srv.pedir("POST", "/v1/trabajos?tipo=pdf", falsos.cuerpo("FALLA_CON_RESTOS"), token=TOKEN)
    ids["fallido"] = json.loads(b)["id"]
    st, _, b = srv.pedir("POST", "/v1/trabajos?tipo=pdf", falsos.cuerpo("PARCIAL:2:30"), token=TOKEN)
    ids["vencido"] = json.loads(b)["id"]                          # plazo=4 s
    estados = {k: srv.esperar_estado(v, token=TOKEN, plazo=60)["estado"] for k, v in ids.items()}
    assert estados == {"cancelado": "cancelado", "fallido": "fallido", "vencido": "fallido"}
    assert _esperar(lambda: not any(_carpeta(srv, i).exists() for i in ids.values()), 10)
    # el estado y el error siguen consultables
    st, _, b = srv.pedir("GET", f"/v1/trabajos/{ids['vencido']}/resultado", token=TOKEN)
    assert st == 504 and json.loads(b)["error"]["codigo"] == "plazo_agotado"
    assert _en_disco(srv) == srv.gestor.resumen()["bytes_en_uso"]


def test_trabajo_terminado_conserva_solo_su_resultado(srv):
    """Uso legítimo: el resultado se sirve igual; lo demás que dejó el trabajador se borra y no se cuenta."""
    st, _, b = srv.pedir("POST", "/v1/trabajos?tipo=ocr", falsos.cuerpo("RESTOS"), token=TOKEN)
    ident = json.loads(b)["id"]
    assert srv.esperar_estado(ident, token=TOKEN)["estado"] == "terminado"
    assert sorted(p.name for p in _carpeta(srv, ident).iterdir()) == ["resultado.json"]
    st, _, r = srv.pedir("GET", f"/v1/trabajos/{ident}/resultado", token=TOKEN)
    assert st == 200 and json.loads(r)["orden"] == "RESTOS"
    assert _en_disco(srv) == srv.gestor.resumen()["bytes_en_uso"]


# ----------------------------------------------------------------- lotes en memoria

def test_lotes_simultaneos_acotados_y_json_anidado_400(srv):
    """Ataque: cada lote vive entero en RAM antes de reservar (cuerpo + JSON + base64); N conexiones con lotes
    de max_cuerpo sumaban N veces eso. Un JSON anidado daba 500 (RecursionError) con traza en el log."""
    lento = []
    try:
        for _ in range(LOTES_SIMULTANEOS):            # lotes que no terminan de subir: ocupan su cupo
            c = socket.create_connection(("127.0.0.1", srv.cfg.puerto), timeout=10)
            c.sendall(_post(srv, "Content-Type: application/json\r\nContent-Length: 100000\r\n", b'{"documentos"',
                            "/v1/lotes"))
            lento.append(c)
        time.sleep(0.5)
        st, h, b = srv.pedir("POST", "/v1/lotes", b"{}", {"Content-Type": "application/json"}, token=TOKEN)
        assert st == 429 and json.loads(b)["error"]["codigo"] == "cola_llena" and "retry-after" in h
    finally:
        for c in lento:
            c.close()
    time.sleep(0.5)
    st, _, b = srv.pedir("POST", "/v1/lotes", b"[" * 100_000, {"Content-Type": "application/json"}, token=TOKEN)
    assert st == 400 and json.loads(b)["error"]["codigo"] == "json_invalido"
    # uso legítimo: un lote normal tras liberarse los cupos
    import base64
    datos = {"tipo": "ocr", "documentos": [{"contenido": base64.b64encode(falsos.cuerpo("ECO")).decode()}]}
    st, _, b = srv.pedir("POST", "/v1/lotes", json.dumps(datos).encode(), {"Content-Type": "application/json"},
                         token=TOKEN)
    assert st == 202 and len(json.loads(b)["trabajos"]) == 1


# ----------------------------------------------------------------- limitador de tasa

def test_tasa_ipv6_cuenta_por_prefijo_64():
    """Ataque: 100 direcciones del mismo /64 con tasa=5 pasaban las 100 (cada dirección tenía su cubeta)."""
    p = Proteccion(lambda *a: None, Configuracion(tasa=5))
    assert sum(p._permitir(f"2001:db8:0:1::{i:x}") for i in range(100)) == 5
    assert p._permitir("2001:db8:0:2::1")                        # otro /64: otra cubeta
    assert clave_cliente("::ffff:198.51.100.7") == "198.51.100.7"
    # uso legítimo: dos IPv4 distintas no se estorban
    assert sum(p._permitir("198.51.100.1") for _ in range(5)) == 5 and p._permitir("198.51.100.2")


def test_tasa_poda_amortizada_con_muchos_clientes():
    """Ataque: con más de 10 000 clientes activos la poda recorría todo el diccionario en CADA petición
    (5.4 ms por petición con 40 000: el bucle de eventos se saturaba). Ahora es O(1) amortizada y acotada."""
    reloj = [1000.0]
    p = Proteccion(lambda *a: None, Configuracion(tasa=300))
    p._reloj = lambda: reloj[0]
    p.MAX_CUBETAS = 30_000
    for i in range(40_000):
        p._permitir(f"10.{i >> 16 & 255}.{i >> 8 & 255}.{i & 255}")
    assert len(p._cubetas) <= p.MAX_CUBETAS
    t0 = time.perf_counter()
    for i in range(2000):
        p._permitir(f"11.0.{i >> 8}.{i & 255}")
    assert time.perf_counter() - t0 < 0.5                           # antes: ~10 s
    # uso legítimo: el que se pasa de la tasa sigue frenado; una cubeta quieta 60 s se poda
    q = Proteccion(lambda *a: None, Configuracion(tasa=3))
    q._reloj = lambda: reloj[0]
    assert [q._permitir("192.0.2.9") for _ in range(4)] == [True, True, True, False]
    reloj[0] += 61
    q._permitir("192.0.2.10")
    q._permitir("192.0.2.11")
    assert "192.0.2.9" not in q._cubetas and q._permitir("192.0.2.9")


# ----------------------------------------------------------------- MCP

@pytest.fixture
def raiz(tmp_path):
    dentro = tmp_path / "permitida"
    (dentro / "sub").mkdir(parents=True)
    (dentro / "sub" / "doc.png").write_bytes(falsos.cuerpo("ECO"))
    return Path(os.path.realpath(dentro))


@pytest.mark.skipif(not WIN, reason="uniones de Windows")
def test_mcp_union_aparecida_entre_validar_y_abrir_no_se_atraviesa(raiz, tmp_path):
    """Ataque (TOCTOU): tras validar, un componente se cambia por una unión. ``os.open`` la atravesaba (con un
    enlace hacia UNC, Windows conectaba por SMB antes del rechazo); ahora el componente se ve y no se sigue.
    El destino no existe: si se atravesara, el error sería FileNotFoundError y no RutaNoPermitida."""
    import _winapi
    real = resolver_ruta("sub/doc.png", [raiz])
    (raiz / "sub").rename(raiz / "sub_original")
    (tmp_path / "no_existe").mkdir()
    _winapi.CreateJunction(str(tmp_path / "no_existe"), str(raiz / "sub"))
    (tmp_path / "no_existe").rmdir()                                 # unión colgante
    destino = tmp_path / "trabajo"
    destino.mkdir()
    try:
        with pytest.raises(RutaNoPermitida):
            copiar_validado(real, [raiz], destino, 2 ** 20)
        assert not list(destino.iterdir())
    finally:
        os.rmdir(raiz / "sub")
        (raiz / "sub_original").rename(raiz / "sub")
    # uso legítimo: sin cambios, se copia
    assert copiar_validado(real, [raiz], destino, 2 ** 20).read_bytes() == falsos.cuerpo("ECO")


@pytest.mark.skipif(not WIN, reason="nombres de Windows")
def test_mcp_flujos_alternos_y_dispositivos_rechazados(raiz):
    """Flujos alternos (contenido oculto al listar la raíz) y nombres de dispositivo no se abren."""
    with open(str(raiz / "sub" / "doc.png") + ":oculto", "wb") as f:
        f.write(falsos.cuerpo("OCULTO"))
    for ruta in ("sub/doc.png:oculto", "sub/doc.png::$DATA", "sub/doc.png:oculto:$DATA", "CON", "NUL",
                 "sub/COM1", "sub/con.png", r"\\.\CON", r"\\?\%s\sub\doc.png" % raiz, r"\\.\%s\sub\doc.png" % raiz):
        with pytest.raises(RutaNoPermitida):
            resolver_ruta(ruta, [raiz])
    assert resolver_ruta("sub/doc.png", [raiz]).name == "doc.png"


def test_mcp_mensajes_malformados_no_tumban_el_bucle(raiz):
    """Ataque: ``notifications/cancelled`` con ``params`` que no es objeto (o ``requestId`` lista) lanzaba una
    excepción que terminaba el servidor; un ``id`` lista dejaba el trabajo admitido y huérfano."""
    lineas = [
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": [1]},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": [1]}},
        {"jsonrpc": "2.0", "id": [1], "method": "tools/call", "params": {"name": "ocr", "arguments": {"ruta": "x"}}},
        {"jsonrpc": "2.0", "id": {"a": 1}, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 7}},   # legítima
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
    ]
    entrada = io.BytesIO(b"".join(json.dumps(m).encode() + b"\n" for m in lineas))
    salida = io.BytesIO()
    ServidorMcp(None, [raiz]).atender(entrada, salida)
    respuestas = [json.loads(x) for x in salida.getvalue().splitlines()]   # las notificaciones no responden
    assert sorted(r["error"]["code"] for r in respuestas if "error" in r) == [-32600, -32600]
    assert [r for r in respuestas if "result" in r] == [{"jsonrpc": "2.0", "id": 2, "result": {}}]
    assert len(respuestas) == 3


# ----------------------------------------------------------------- despliegue

def test_avisos_de_despliegue():
    """Lo que la documentación pide (token, TLS por proxy, cuenta sin privilegios) y el código no puede imponer se
    avisa al arrancar; antes solo se avisaba la falta de token."""
    from legereocr.servicio.config import avisos_despliegue
    expuesto = Configuracion(host="0.0.0.0", token="x" * 32, hosts=("*",))
    avisos = " | ".join(avisos_despliegue(expuesto, privilegiado=True))
    assert "sin TLS" in avisos and "DNS rebinding" in avisos and "administrador/root" in avisos
    assert "x" * 32 not in avisos                                  # el token nunca sale en un aviso
    assert any("sin token" in a for a in avisos_despliegue(Configuracion(), privilegiado=False))
    # uso legítimo: local, con token y sin privilegios, ningún aviso
    assert avisos_despliegue(Configuracion(token="y" * 32), privilegiado=False) == []


def _union_cruda(enlace: Path, destino_nt: str) -> None:
    """Unión (IO_REPARSE_TAG_MOUNT_POINT) con cualquier destino NT; ``mklink /J`` no deja apuntar a UNC."""
    import ctypes
    import struct
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                    ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    enlace.mkdir()
    sub = destino_nt.encode("utf-16-le")
    datos = struct.pack("<HHHH", 0, len(sub), len(sub) + 2, 0) + sub + b"\0\0\0\0"
    buf = struct.pack("<IHH", 0xA0000003, len(datos), 0) + datos
    h = k32.CreateFileW(str(enlace), 0x40000000, 0, None, 3, 0x02000000 | 0x00200000, None)
    try:
        assert k32.DeviceIoControl(h, 0x000900A4, buf, len(buf), None, 0, ctypes.byref(wintypes.DWORD()), None)
    finally:
        k32.CloseHandle(h)


@pytest.mark.skipif(not WIN, reason="uniones de Windows")
def test_mcp_union_hacia_unc_se_rechaza_sin_resolverla(raiz, monkeypatch):
    r"""Una unión se crea sin privilegio y ``islink`` no la ve. Windows Server 2022 no atraviesa una con destino
    ``\??\UNC\`` (error 4392), pero el MCP no depende de esa regla: la rechaza antes de ``realpath``.
    192.0.2.1 es TEST-NET-1: nada sale a la red aunque fallara."""
    import _winapi
    _union_cruda(raiz / "u", r"\??\UNC\192.0.2.1\recurso")
    llamadas = []
    real = os.path.realpath
    monkeypatch.setattr(mcp_stdio.os.path, "realpath", lambda p, *a, **k: llamadas.append(str(p)) or real(p, *a, **k))
    with pytest.raises(RutaNoPermitida):
        resolver_ruta("u/doc.pdf", [raiz])
    assert llamadas == []
    # uso legítimo: una unión hacia otra carpeta de la misma raíz se resuelve
    _winapi.CreateJunction(str(raiz / "sub"), str(raiz / "atajo"))
    assert resolver_ruta("atajo/doc.png", [raiz]) == raiz / "sub" / "doc.png"
