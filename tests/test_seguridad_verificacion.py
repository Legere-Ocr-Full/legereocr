"""Verificación independiente del grupo Seguridad (18-oct-2026): ataques que las pruebas propias no cubrían.

Cada prueba reproduce un ataque real con archivos construidos (sintéticos) y fija la corrección:

* manifiesto: quitar la firma HMAC y recalcular la huella no debe pasar como íntegro cuando se da la clave;
  claves JSON duplicadas (dos lectores verían manifiestos distintos con la misma huella); clave vacía.
* firmas digitales: un ``/ByteRange`` que deja fuera de la firma más bytes que el ``/Contents`` no es válido.
* servicio HTTP: una conexión que no termina sus cabeceras (slowloris) no retiene un cupo para siempre.
* MCP: un enlace simbólico dentro de la raíz que apunta a una ruta UNC no se sigue (fuga NTLM).
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time

import pytest

from legereocr import manifiesto
from legereocr.manifiesto import ManifiestoError, crear, escribir, verificar

FECHA = "2026-10-18T12:00:00Z"


@pytest.fixture()
def caso(tmp_path):
    origen = tmp_path / "origen.pdf"
    origen.write_bytes(b"%PDF-1.7\n% sintetico 202600000926\n")
    salida = tmp_path / "salida.json"
    salida.write_text('{"texto": "sintetico"}', encoding="utf-8")
    return origen, salida


# ------------------------------------------------------------------ manifiesto


def test_manifiesto_firma_quitada_con_clave_no_es_integro(caso):
    """Ataque: alterar el manifiesto firmado, borrar «firma» y recalcular la huella (no requiere la clave)."""
    origen, salida = caso
    clave = b"clave de prueba sintetica"
    ruta = escribir(crear(origen, [salida], base=salida.parent, fecha=FECHA, clave=clave), salida.parent / "m.json")
    assert verificar(ruta, origen=origen, clave=clave).ok
    # el atacante cambia la salida, actualiza su sha256, quita la firma y recalcula la huella
    salida.write_text('{"texto": "alterado"}', encoding="utf-8")
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    datos["salidas"][0]["sha256"] = hashlib.sha256(salida.read_bytes()).hexdigest()
    datos["salidas"][0]["bytes"] = salida.stat().st_size
    datos.pop("firma")
    datos["huella"] = manifiesto.huella_de(datos)
    ruta.write_text(manifiesto.serializar(datos), encoding="utf-8")
    v = verificar(ruta, origen=origen, clave=clave)
    assert v.huella_ok and v.firma == "ausente"
    assert not v.ok                                   # antes: ok=True e «INTEGRO» con --clave
    # sin clave sigue siendo lo documentado: la huella sola no protege contra quien la recalcula
    assert verificar(ruta, origen=origen).ok
    # la firma con un valor que no es texto tampoco se acepta con clave
    datos["firma"] = {"algoritmo": "hmac-sha256", "valor": 1}
    datos["huella"] = manifiesto.huella_de(datos)
    ruta.write_text(manifiesto.serializar(datos), encoding="utf-8")
    assert not verificar(ruta, origen=origen, clave=clave).ok


def test_manifiesto_cli_firma_quitada_da_no_integro(caso, capsys):
    from legereocr import cli
    origen, salida = caso
    clave_ruta = salida.parent / "clave.bin"
    clave_ruta.write_bytes(b"clave de prueba sintetica")
    ruta = escribir(crear(origen, [salida], base=salida.parent, fecha=FECHA, clave=clave_ruta.read_bytes()),
                    salida.parent / "m.json")
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    datos.pop("firma")
    datos["huella"] = manifiesto.huella_de(datos)
    ruta.write_text(manifiesto.serializar(datos), encoding="utf-8")
    codigo = cli.main(["verificar", str(ruta), "--origen", str(origen), "--clave", str(clave_ruta)])
    salida_cli = capsys.readouterr().out
    assert codigo != 0 and "NO ÍNTEGRO" in salida_cli


def test_manifiesto_claves_duplicadas_se_rechazan(caso):
    """Dos lectores JSON (primera clave gana / última gana) verían orígenes distintos con la misma huella."""
    origen, salida = caso
    ruta = escribir(crear(origen, [salida], base=salida.parent, fecha=FECHA), salida.parent / "m.json")
    texto = ruta.read_text(encoding="utf-8")
    falso = '"origen": {"nombre": "otro.pdf", "sha256": "' + "0" * 64 + '", "bytes": 1},'
    ruta.write_text(texto.replace("{", "{" + falso, 1), encoding="utf-8")
    with pytest.raises(ManifiestoError):
        verificar(ruta, origen=origen)


def test_manifiesto_numero_desmesurado_no_revienta(caso):
    origen, salida = caso
    ruta = salida.parent / "m.json"
    ruta.write_text('{"formato": "legere-manifiesto/1", "salidas": [], "bytes": ' + "9" * 5000 + "}",
                    encoding="utf-8")
    with pytest.raises(ManifiestoError):
        verificar(ruta, origen=origen)


def test_manifiesto_clave_vacia_rechazada(tmp_path):
    r = tmp_path / "clave.txt"
    r.write_bytes(b" \r\n\t ")
    with pytest.raises(ManifiestoError):
        manifiesto.leer_clave(r)


# ------------------------------------------------------------------ firmas digitales (envoltura del /ByteRange)


def _ensanchar_hueco(ruta, extra: int) -> None:
    """Reescribe el /ByteRange para que excluya ``extra`` bytes más que el /Contents (mismo largo de texto)."""
    import re
    datos = ruta.read_bytes()
    m = re.search(rb"/ByteRange \[0 (\d{10}) (\d{10}) (\d{10})\]", datos)
    a, b, c = (int(x) for x in m.groups())
    nuevo = b"/ByteRange [0 %010d %010d %010d]" % (a - extra, b, c)
    ruta.write_bytes(datos[:m.start()] + nuevo + datos[m.end():])


def test_byte_range_que_excluye_mas_que_la_firma_no_es_valido(tmp_path):
    """Envoltura de firma (USF/SWA): el hash cubre menos que «todo el archivo salvo el valor de la firma»."""
    from legereocr.ingesta.firmas import detectar_firmas
    from tests.test_firmas_pdf import _pdf_firmado
    ruta = _pdf_firmado(tmp_path / "firmado.pdf")
    bien = detectar_firmas(ruta)["firmas"][0]
    assert bien["byte_range_valido"] is True and bien["bytes_fuera_de_la_firma"] == 0
    _ensanchar_hueco(ruta, 200)
    info = detectar_firmas(ruta)
    f = info["firmas"][0]
    assert info["firmado"] is True
    assert f["byte_range_valido"] is False           # antes: True y «cubre_hasta_el_final» True
    assert f["bytes_fuera_de_la_firma"] == 200
    # ninguna salida afirma validez criptográfica: no hay clave «valida»/«integra» en el diagnóstico
    assert not {"valida", "integra", "firma_valida"} & set(f) and "valida" not in json.dumps(info).replace(
        "byte_range_valido", "")


# ------------------------------------------------------------------ servicio HTTP: slowloris


def _abrir_lentas(puerto: int, n: int) -> list:
    """Conexiones que mandan media cabecera y no la terminan nunca."""
    lentas = []
    for _ in range(n):
        s = socket.create_connection(("127.0.0.1", puerto), timeout=5)
        s.sendall(b"GET /salud HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Lento: ")
        lentas.append(s)
    return lentas


def _cerrada_por_el_servidor(s, plazo: float) -> bool:
    s.settimeout(plazo)
    try:
        return s.recv(1) == b""
    except (ConnectionResetError, ConnectionAbortedError):
        return True
    except socket.timeout:
        return False


def test_slowloris_no_retiene_cupos(tmp_path):
    """Con N conexiones mudas (N = tope de uvicorn) toda petición legítima daba 503, para siempre."""
    pytest.importorskip("starlette")
    pytest.importorskip("uvicorn")
    from tests.test_servicio import Servidor
    srv = Servidor(tmp_path, trabajadores=1, cola=2, tasa=0, conexiones=4, plazo_cabeceras=1)
    lentas = []
    try:
        lentas = _abrir_lentas(srv.cfg.puerto, 4)
        time.sleep(0.3)
        # el servidor corta cada conexión que no completó sus cabeceras en el plazo
        assert all(_cerrada_por_el_servidor(s, 5.0) for s in lentas)
        st, _, _ = srv.pedir("GET", "/salud", timeout=10)
        assert st == 200
        # una conexión legítima con keep-alive sigue funcionando tras el plazo (se rearma por petición)
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", srv.cfg.puerto, timeout=10)
        h = {"Host": f"127.0.0.1:{srv.cfg.puerto}"}
        for _ in range(3):
            c.request("GET", "/salud", headers=h)
            r = c.getresponse()
            r.read()
            assert r.status == 200
            time.sleep(0.6)
        c.close()
    finally:
        for s in lentas:
            s.close()
        srv.cerrar()


def test_plazo_de_cabeceras_configurable(monkeypatch):
    from legereocr.servicio.app import opciones_uvicorn
    from legereocr.servicio.config import Configuracion
    monkeypatch.setenv("LEGERE_SERVICIO_PLAZO_CABECERAS", "7")
    cfg = Configuracion.desde_entorno()
    assert cfg.plazo_cabeceras == 7
    assert opciones_uvicorn(cfg)["http"].plazo_cabeceras == 7


# ------------------------------------------------------------------ MCP: enlace simbólico hacia UNC


@pytest.mark.skipif(sys.platform != "win32", reason="rutas UNC: solo Windows")
def test_mcp_enlace_simbolico_a_unc_no_se_sigue(tmp_path, monkeypatch):
    """Variante de la fuga NTLM ya corregida: la ruta es léxicamente local, pero un enlace dentro de la raíz
    (archivo, carpeta o cadena de enlaces) lleva a \\host\recurso; realpath lo seguiría por SMB."""
    from legereocr.servicio import mcp_stdio
    raiz = tmp_path / "raiz"
    (raiz / "sub").mkdir(parents=True)
    unc = r"\\192.0.2.1\recurso"            # TEST-NET-1: nunca se contacta (realpath está espiado)
    try:
        os.symlink(unc + r"\x.pdf", raiz / "enlace.pdf")
        os.symlink(unc, raiz / "carpeta", target_is_directory=True)
        os.symlink(raiz / "enlace.pdf", raiz / "sub" / "cadena.pdf")       # enlace local -> enlace a UNC
        os.symlink(r"\\?\UNC\192.0.2.1\recurso\y.pdf", raiz / "largo.pdf")
    except OSError:
        pytest.skip("sin permiso para crear enlaces simbólicos")
    (raiz / "bueno.pdf").write_bytes(b"%PDF-1.7\n")
    raices = [raiz.resolve()]                 # antes del espía: Path.resolve usa os.path.realpath y lo anotaría
    llamadas = []
    real = os.path.realpath
    monkeypatch.setattr(mcp_stdio.os.path, "realpath", lambda p, *a, **k: llamadas.append(str(p)) or real(p, *a, **k))
    for ruta in ("enlace.pdf", "carpeta/x.pdf", str(raiz / "carpeta" / "z" / "x.pdf"), "sub/cadena.pdf",
                 "largo.pdf", "sub/../enlace.pdf"):
        with pytest.raises(mcp_stdio.RutaNoPermitida):
            mcp_stdio.resolver_ruta(ruta, raices)
    assert llamadas == []                     # antes: realpath se llamaba con la ruta que lleva a la red
    assert mcp_stdio.resolver_ruta("bueno.pdf", raices).name == "bueno.pdf"


@pytest.mark.skipif(sys.platform != "win32", reason="rutas UNC: solo Windows")
def test_mcp_enlace_a_unc_con_sistema_de_archivos_simulado(tmp_path, monkeypatch):
    """La misma defensa sin privilegio de crear enlaces: islink/readlink simulados, realpath espiado."""
    from legereocr.servicio import mcp_stdio
    raiz = (tmp_path / "raiz")
    raiz.mkdir()
    (raiz / "bueno.pdf").write_bytes(b"%PDF-1.7\n")
    raiz = raiz.resolve()                 # antes de espiar realpath (Path.resolve lo usa)
    r = str(raiz)
    enlaces = {
        r + r"\enlace.pdf": r"\\192.0.2.1\recurso\x.pdf",
        r + r"\carpeta": r"\\192.0.2.1\recurso",
        r + r"\cadena.pdf": r + r"\enlace.pdf",                      # enlace local -> enlace a UNC
        r + r"\largo.pdf": r"\\?\UNC\192.0.2.1\recurso\y.pdf",
        r + r"\dispositivo.pdf": r"\\.\pipe\x",
        r + r"\relativo": r"carpeta",                                 # relativo -> carpeta -> UNC
        r + r"\local.pdf": r"\\?\%s\bueno.pdf" % r,                    # prefijo largo a unidad local: válido
        r + r"\bucle": r + r"\bucle",
    }
    monkeypatch.setattr(mcp_stdio.os.path, "islink", lambda p: os.path.normcase(str(p)) in
                        {os.path.normcase(k) for k in enlaces})
    monkeypatch.setattr(mcp_stdio.os, "readlink", lambda p: next(
        v for k, v in enlaces.items() if os.path.normcase(k) == os.path.normcase(str(p))))
    llamadas = []
    monkeypatch.setattr(mcp_stdio.os.path, "realpath", lambda p, *a, **k: llamadas.append(str(p)) or str(raiz / "bueno.pdf"))
    for ruta in ("enlace.pdf", "carpeta/x.pdf", "carpeta/z/../x.pdf", "cadena.pdf", "largo.pdf",
                 "dispositivo.pdf", "relativo/x.pdf", "bucle/x.pdf"):
        with pytest.raises(mcp_stdio.RutaNoPermitida):
            mcp_stdio.resolver_ruta(ruta, [raiz])
    assert llamadas == []
    assert mcp_stdio.resolver_ruta("local.pdf", [raiz]).name == "bueno.pdf"
    assert mcp_stdio.resolver_ruta("bueno.pdf", [raiz]).name == "bueno.pdf"
