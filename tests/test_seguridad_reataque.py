"""Fase 2 de la auditoría de seguridad (seguridad): variantes que reabrieron una corrección de la fase 1.

Cada caso trae el ataque (falla sin la corrección) y el uso legítimo (sigue igual).
"""
from __future__ import annotations

import csv
import io

import pytest

from legereocr.tablas import Tabla

_DISPARADORES = ("=", "+", "-", "@")


def _tabla(*celdas: str) -> Tabla:
    encabezados = [f"c{i}" for i in range(len(celdas))]
    return Tabla(region=(0, 0, 1, 1), confianza_region=1.0, n_filas=1, n_columnas=len(celdas), celdas=[],
                 encabezados=encabezados, registros=[dict(zip(encabezados, celdas))])


# --- A3-2, variante TAB: un CSV leído separado por TAB (Excel con un CSV en UTF-16, el que deja «>» en
# PowerShell 5.1) parte la celda en cada TAB, que csv.writer no pone entre comillas.

csv.register_dialect("excel-punto-y-coma", delimiter=";")


@pytest.mark.parametrize("celda", ["x\t=1+1", "x\t\t=1+1", "x\t-2+3", "x\t@SUMA(A1)", "\t=1+1", "x;\t=1+1",
                                   'x\t"=1+1', 'x;""+1', 'x\n"-1'])
def test_csv_formula_tras_tab_no_inicia_celda(celda):
    texto = _tabla("a", celda).csv()
    for dialecto in ("excel", "excel-tab", "excel-punto-y-coma"):
        campos = [c for fila in csv.reader(io.StringIO(texto, newline=""), dialect=dialecto) for c in fila]
        assert not [c for c in campos if c.startswith(_DISPARADORES)], (celda, dialecto)


def test_csv_tab_legitimo_intacto():
    tabla = _tabla("a\tb", "total\t1.500", "x;=2+2")
    texto = tabla.csv()
    assert "a\tb" in texto and "total\t1.500" in texto   # un TAB sin disparador detrás no cambia
    assert "x;'=2+2" in texto                           # el caso «;» de A3-2 sigue igual
    assert tabla.registros[0]["c0"] == "a\tb"            # el valor original no se toca
    assert "=1+1" in _tabla("x\t=1+1").csv(sanear_formulas=False)


# --- A3-5, variante: además del WARNING de pdf_buscable, cinco registros DEBUG de api.py llevaban hasta 40
# caracteres de cada línea reconocida. Con LEGERE_SERVICIO_LOG=DEBUG, el trabajador del servicio registraba
# contenido de los documentos (SEGURIDAD.md promete que no). Guarda estática para todo el paquete.

import ast  # noqa: E402
from pathlib import Path  # noqa: E402

_NIVELES = {"debug", "info", "warning", "error", "exception", "critical", "log"}
_REGISTRADORES = {"_log", "log", "logger", "_logger", "logging"}


def _registros_con_texto(fuente: str) -> list[int]:
    """Líneas de llamadas de logging que pasan un atributo ``.texto`` como argumento fuera de ``len()``."""
    hallados = []

    def con_texto(nodo) -> bool:
        if isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name) and nodo.func.id == "len":
            return False
        if isinstance(nodo, ast.Attribute) and nodo.attr == "texto":
            return True
        return any(con_texto(h) for h in ast.iter_child_nodes(nodo))

    for nodo in ast.walk(ast.parse(fuente)):
        if (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Attribute) and nodo.func.attr in _NIVELES
                and isinstance(nodo.func.value, ast.Name) and nodo.func.value.id in _REGISTRADORES
                and any(con_texto(a) for a in nodo.args[1:])):
            hallados.append(nodo.lineno)
    return hallados


def test_ningun_registro_lleva_texto_del_documento():
    raiz = Path(__file__).resolve().parents[1] / "legereocr"
    hallados = {str(p.relative_to(raiz)): lineas for p in sorted(raiz.rglob("*.py"))
                if (lineas := _registros_con_texto(p.read_text(encoding="utf-8")))}
    assert not hallados, hallados


def test_registro_de_largos_sigue_permitido_y_los_eventos_siguen():
    assert _registros_con_texto('_log.debug("x %d", len(linea.texto))') == []
    assert _registros_con_texto('_log.debug("x %r", linea.texto[:40])') != []
    fuente = (Path(__file__).resolve().parents[1] / "legereocr" / "api.py").read_text(encoding="utf-8")
    for evento in ("volteo 180 descartado", "beam cambió la línea", "re-OCR descartado", "re-OCR mejora",
                   "re-OCR sin ganancia"):
        assert evento in fuente


# --- A4-10, variante: una línea de JSON muy anidado (dentro del tope de 1 MiB) lanzaba RecursionError, que no
# es ValueError, fuera de todo try: el servidor MCP terminaba y lo que venía detrás quedaba sin respuesta.

import json  # noqa: E402

from legereocr.servicio.mcp_stdio import MAX_LINEA, ServidorMcp  # noqa: E402


def _atender(tmp_path, *lineas: bytes) -> list[dict]:
    entrada, salida = io.BytesIO(b"".join(lineas)), io.BytesIO()
    ServidorMcp(None, [tmp_path]).atender(entrada, salida)
    return [json.loads(r) for r in salida.getvalue().splitlines()]


_PING = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode() + b"\n"


@pytest.mark.parametrize("apertura", [b"[", b'{"a":'])
def test_mcp_json_anidado_no_tumba_el_bucle(tmp_path, apertura):
    linea = apertura * (200_000 // len(apertura)) + b"\n"
    assert len(linea) <= MAX_LINEA
    respuestas = _atender(tmp_path, linea, _PING)
    assert respuestas[0]["error"]["code"] == -32700
    assert respuestas[1]["id"] == 7 and "result" in respuestas[1]


def test_mcp_json_anidado_legitimo_se_atiende(tmp_path):
    poco_anidado = json.dumps({"jsonrpc": "2.0", "id": 8, "method": "ping", "params": {"a": [[[1]]]}}).encode()
    respuestas = _atender(tmp_path, poco_anidado + b"\n", _PING)
    assert [r["id"] for r in respuestas] == [8, 7] and all("result" in r for r in respuestas)


# --- A4-05, efecto colateral: con la clave por /64, los clientes IPv4 que llegan traducidos por NAT64/SIIT
# (64:ff9b::a.b.c.d) compartían una sola cubeta y uno agotaba el cupo de todos. La rotación dentro de un /64
# sigue contando como un cliente.

import ipaddress  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from legereocr.servicio.app import Proteccion, clave_cliente  # noqa: E402


def _limitador(tasa: int) -> Proteccion:
    p = Proteccion.__new__(Proteccion)
    p.cfg, p._cubetas, p._reloj = SimpleNamespace(tasa=tasa), {}, lambda: 0.0
    return p


def _nat64(ipv4: str) -> str:
    return str(ipaddress.IPv6Address(int(ipaddress.IPv6Address("64:ff9b::")) + int(ipaddress.IPv4Address(ipv4))))


def test_tasa_nat64_cuenta_por_cliente_ipv4():
    p = _limitador(5)
    clientes = [_nat64(f"198.51.100.{i}") for i in range(1, 21)]
    assert all(p._permitir(c) for c in clientes)                     # 20 clientes distintos, 1 petición cada uno
    assert clave_cliente(_nat64("198.51.100.7")) == "198.51.100.7"
    atacante = _nat64("203.0.113.9")
    assert sum(p._permitir(atacante) for _ in range(50)) == 5         # el mismo cliente sigue limitado


def test_tasa_ipv6_y_ipv4_siguen_igual():
    base = ipaddress.IPv6Address("2001:db8:aaaa::")
    p = _limitador(5)
    assert sum(p._permitir(str(base + i)) for i in range(100)) == 5    # rotación dentro del /64
    assert clave_cliente("2001:db8::1") == "2001:db8::/64"
    assert clave_cliente("::ffff:192.0.2.1") == "192.0.2.1" and clave_cliente("192.0.2.1") == "192.0.2.1"
