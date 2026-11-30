"""API en inglés (servicio HTTP y MCP): ataques que MEZCLAN los dos idiomas o abusan del opt-in
``X-Legere-Keys: en``. Complementa ``test_seguridad_servicio_ingles.py`` (que recorre las pruebas españolas por los
nombres ingleses): aquí, lo que un alias o la traducción de claves podrían hacer y el camino español no."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from legereocr.servicio import app as app_mod  # noqa: E402
from legereocr.servicio.mcp_stdio import ServidorMcp  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402
from tests.test_servicio import TOKEN, Servidor  # noqa: E402

RUTAS_EN = [("GET", "/metrics"), ("POST", "/v1/jobs?kind=ocr"), ("GET", "/v1/jobs/x"), ("DELETE", "/v1/jobs/x"),
            ("GET", "/v1/jobs/x/result"), ("POST", "/v1/sync/ocr"), ("POST", "/v1/batches"), ("GET", "/v1/batches/x")]


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = Servidor(tmp_path_factory.mktemp("mixto"), trabajadores=1, cola=4, plazo=10, reciclar_trabajos=0,
                 max_cuerpo=2 * 2 ** 20, tasa=0)
    yield s
    s.cerrar()


def _codigo(cuerpo: bytes) -> str:
    return json.loads(cuerpo)["error"]["codigo"]


# ----------------------------------------------------------------- H1: token y tasa por las rutas inglesas
def test_rutas_inglesas_exigen_token_y_comparten_la_tasa_con_las_espanolas(tmp_path):
    s = Servidor(tmp_path, trabajadores=1, token=TOKEN, tasa=16)
    try:
        assert s.pedir("GET", "/health")[0] == 200                      # pública, como /salud
        for metodo, ruta in RUTAS_EN:
            st, h, _ = s.pedir(metodo, ruta, falsos.cuerpo("ECO") if metodo == "POST" else None)
            assert st == 401 and h["www-authenticate"] == "Bearer", ruta
        # una sola cubeta por cliente: alternar idiomas no duplica la tasa
        codigos = [s.pedir("GET", ("/metrics", "/metricas")[i % 2], token=TOKEN)[0] for i in range(12)]
        assert codigos[0] == 200 and codigos[-2:] == [429, 429], codigos
        assert s.pedir("GET", "/health")[0] == 200
    finally:
        s.cerrar()


# ----------------------------------------------------------------- H2: el mismo dato con dos nombres
@pytest.mark.parametrize("ruta", [
    "/v1/jobs?kind=ocr&tipo=ocr",
    "/v1/trabajos?tipo=ocr&pag%69nas=1&pages=2",          # %-codificado: se decodifica antes de comparar
    "/v1/jobs?kind=ocr&name=a&nombre=b",
    "/v1/sync/ubicar?value=a&valor=b",
    "/v1/jobs?kind=ubicar&value=a&value_kind=x&tipo_valor=y",
])
def test_parametro_con_sus_dos_nombres_400(srv, ruta):
    st, _, cuerpo = srv.pedir("POST", ruta, falsos.cuerpo("ECO"))
    assert st == 400 and _codigo(cuerpo) == "parametro_duplicado"


@pytest.mark.parametrize("lote", [
    {"tipo": "ocr", "kind": "ocr", "documents": [{"content": "AA=="}]},
    {"kind": "ocr", "documents": [{"content": "AA==", "contenido": "AA=="}]},
    {"kind": "ocr", "documents": [{"content": "AA=="}], "parameters": {}, "parametros": {}},
    {"kind": "ocr", "documents": [{"content": "AA=="}], "parameters": {"pages": "1", "paginas": "2"}},
])
def test_lote_con_un_campo_en_los_dos_idiomas_400(srv, lote):
    st, _, cuerpo = srv.pedir("POST", "/v1/batches", json.dumps(lote).encode(), {"Content-Type": "application/json"})
    assert st == 400 and _codigo(cuerpo) == "parametro_duplicado"


def test_nombre_repetido_valida_y_usa_el_mismo_valor(srv):
    """``pages=x&pages=2``: el valor validado (el último) es el que llega al trabajo; al revés, 400."""
    st, _, cuerpo = srv.pedir("POST", "/v1/jobs?kind=ocr&pages=1&pages=x", falsos.cuerpo("ECO"))
    assert st == 400 and _codigo(cuerpo) == "parametro_invalido"
    st, _, cuerpo = srv.pedir("POST", "/v1/jobs?kind=ocr&pages=x&pages=2", falsos.cuerpo("ECO"))
    assert st == 202
    ident = json.loads(cuerpo)["id"]
    srv.esperar_estado(ident)
    st, _, cuerpo = srv.pedir("GET", f"/v1/jobs/{ident}/result")
    assert st == 200 and json.loads(cuerpo)["params"]["paginas"] == [2, 2]


# ----------------------------------------------------------------- H4: cabecera X-Legere-Keys hostil
@pytest.mark.parametrize("valor,esperado", [("EN", 404), (" en ", 404), ("es", 404), ("en, es", 400), ("xx", 400),
                                            ("én", 400), ("en" * 3000, 400), ("", 400)])
def test_cabecera_de_claves_hostil_nunca_da_500(srv, valor, esperado):
    st, _, cuerpo = srv.pedir("GET", "/v1/jobs/nada", cabeceras={"X-Legere-Keys": valor})
    assert st == esperado
    assert b"Traceback" not in cuerpo and b"\\\\" not in cuerpo and b"legere-servicio-" not in cuerpo


# ----------------------------------------------------------------- H5: costo de la traducción del resultado
def test_resultados_en_ingles_simultaneos_acotados_429(srv, monkeypatch):
    """Un resultado JSON en inglés se lee entero y se re-arma en memoria (medido: ~6 veces su tamaño y el GIL
    tomado; 16 lecturas de un resultado de 10 MB: +1.1 GB y /salud a 7 s) cuando el español se sirve en trozos.
    Como los lotes, a lo sumo ``TRADUCCIONES_SIMULTANEAS`` a la vez; la siguiente, 429 al instante."""
    st, _, cuerpo = srv.pedir("POST", "/v1/jobs?kind=ocr", falsos.cuerpo("ECO"))
    ident = json.loads(cuerpo)["id"]
    srv.esperar_estado(ident)
    tope = getattr(app_mod, "TRADUCCIONES_SIMULTANEAS", 2)
    soltar, dentro = threading.Event(), []
    original = app_mod._json_en_ingles

    def lento(contenido):
        dentro.append(1)
        soltar.wait(30)
        return original(contenido)

    monkeypatch.setattr(app_mod, "_json_en_ingles", lento)
    ruta, en = f"/v1/jobs/{ident}/result", {"X-Legere-Keys": "en"}
    with ThreadPoolExecutor(tope) as ex:
        try:
            ocupados = [ex.submit(srv.pedir, "GET", ruta, None, en) for _ in range(tope)]
            limite = time.monotonic() + 10
            while len(dentro) < tope and time.monotonic() < limite:
                time.sleep(0.02)
            assert len(dentro) == tope
            assert srv.pedir("GET", ruta, timeout=5)[0] == 200                 # el español no espera a nadie
            st, h, cuerpo = srv.pedir("GET", ruta, cabeceras=en, timeout=5)
            assert st == 429 and h["retry-after"] and json.loads(cuerpo)["error"]["code"] == "cola_llena"
            assert len(dentro) == tope
        finally:
            soltar.set()
        assert [f.result()[0] for f in ocupados] == [200] * tope
    assert srv.pedir("GET", ruta, cabeceras=en)[0] == 200                      # el cupo se devolvió


# ----------------------------------------------------------------- H3: MCP
def _llamar(servidor, nombre, args):
    return servidor.manejar({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                             "params": {"name": nombre, "arguments": args}})


@pytest.mark.parametrize("nombre,args", [
    ("ubicar", {"ruta": "x.png", "valor": "a", "tipo": ["a"]}),
    ("locate", {"path": "x.png", "value": "a", "kind": {"a": 1}}),
    ("locate", {"path": "x.png", "value": "a", "kind": [["number"]]}),
])
def test_mcp_tipo_que_no_es_texto_es_argumento_invalido_no_error_interno(tmp_path, nombre, args):
    """Antes de los nombres en inglés, ``tipo`` lista daba -32602 («tipo inválido»); la traducción de valores lo buscaba en un
    dict y daba TypeError: -32603 «error interno» y un registro de error por petición."""
    r = _llamar(ServidorMcp(None, [tmp_path]), nombre, args)
    assert r["error"]["code"] == -32602


@pytest.mark.parametrize("args", [{"path": "x.png", "ruta": "x.png"}, {"ruta": "x.png", "pages": "1", "paginas": "1"}])
def test_mcp_argumento_con_sus_dos_nombres_se_rechaza_antes_de_la_ruta(tmp_path, args, monkeypatch):
    from legereocr.servicio import mcp_stdio
    monkeypatch.setattr(mcp_stdio, "resolver_ruta", lambda *a: pytest.fail("no debe resolver la ruta"))
    assert _llamar(ServidorMcp(None, [tmp_path]), "ocr", args)["error"]["code"] == -32602


@pytest.mark.parametrize("valor,ingles", [("en", True), (" EN ", True), ("fr", False), ("", False), ("en​", False)])
def test_mcp_idioma_raro_no_rompe_la_lista(tmp_path, monkeypatch, valor, ingles):
    monkeypatch.setenv("LEGERE_MCP_IDIOMA", valor)
    r = ServidorMcp(None, [tmp_path]).manejar({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    nombres = {h["name"] for h in r["result"]["tools"]}
    assert nombres == ({"ocr", "markdown", "locate"} if ingles else {"ocr", "markdown", "ubicar"})
