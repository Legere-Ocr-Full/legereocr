"""API en inglés (CLI, servicio HTTP y MCP): completitud y equivalencia.

Regla: las ENTRADAS (subcomandos, opciones, rutas, parámetros, herramientas) valen en los dos idiomas para
siempre; las SALIDAS visibles por máquinas siguen en español por defecto y el inglés es opt-in. Estas pruebas
no tocan ninguna existente: las de servicio y seguridad se recorren por las rutas en inglés en
``test_servicio_ingles_http.py``, ``test_seguridad_servicio_ingles.py``, ``test_servicio_idempotencia_ingles.py``
y ``test_servicio_mcp_ingles.py``.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import re
from pathlib import Path

import pytest

from legereocr import _ingles as T
from legereocr.cli import construir_parser, main
from tests.test_cli import TEXTOS_PAGINAS, _pdf_nativo


# =============================================================================== tablas
@pytest.mark.parametrize("nombre", ["CLI_SUBCOMANDOS", "CLI_OPCIONES", "HTTP_RUTAS", "HTTP_PARAMETROS", "HTTP_LOTE",
                                    "HTTP_TIPOS", "MCP_HERRAMIENTAS", "MCP_ARGUMENTOS", "CLAVES_JSON",
                                    "VALORES_TIPO_VALOR", "VALORES_RELLENO"])
def test_tablas_de_la_fase_b_son_inyectivas(nombre):
    tabla = getattr(T, nombre)
    assert len(set(tabla.values())) == len(tabla), f"{nombre}: dos nombres españoles dan el mismo inglés"
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in tabla.items())


def test_glosario_de_claves_cubre_los_campos_de_los_tipos():
    for clase, campos in T.CAMPOS.items():
        for es, en in campos.items():
            assert T.CLAVES_JSON[es] == en, f"{clase}.{es} se traduce distinto en el glosario plano"


def test_traducir_claves_ida_y_vuelta_y_contenidos_libres():
    datos = {"paginas": [{"indice": 0, "lineas": [{"texto": "a", "caja": [1, 2, 3, 4]}],
                          "diagnostico": {"codigos": [1], "texto": "no se toca"},
                          "tablas": [{"registros": [{"Valor total": "1"}], "dudosa": False}]}],
             "resultados": {"valor[0]": {"estado": "exacto", "valor": "x"}}}
    en = T.traducir_claves(datos, "en")
    assert list(en) == ["pages", "results"]
    pag = en["pages"][0]
    assert pag["lines"][0]["text"] == "a" and pag["diagnostics"] == {"codigos": [1], "texto": "no se toca"}
    assert pag["tables"][0]["records"] == [{"Valor total": "1"}]      # encabezados de tabla = datos
    assert "valor[0]" in en["results"] and en["results"]["valor[0]"]["status"] == "exacto"   # claves de usuario
    assert T.claves_a_espanol_json(en) == datos
    assert T.traducir_claves(datos, "es") == datos and T.traducir_claves(datos, "es") is not datos
    with pytest.raises(ValueError):
        T.traducir_claves(datos, "fr")


def test_unir_nombres_rechaza_los_dos_a_la_vez():
    assert T.unir_nombres({"pages": "1", "tablas": "1"}, T.HTTP_PARAMETROS) == {"paginas": "1", "tablas": "1"}
    with pytest.raises(ValueError):
        T.unir_nombres({"pages": "1", "paginas": "1"}, T.HTTP_PARAMETROS)


# =============================================================================== CLI
def _subparsers(parser):
    for accion in parser._actions:
        if isinstance(accion, argparse._SubParsersAction):
            return accion
    raise AssertionError("sin subcomandos")


def test_cli_cada_subcomando_tiene_nombre_ingles_y_alias_espanol():
    sub = _subparsers(construir_parser())
    nombres = set(sub.choices)
    for es, en in T.CLI_SUBCOMANDOS.items():
        assert en in nombres and es in nombres, f"falta {en!r} o su alias {es!r}"
        assert sub.choices[en] is sub.choices[es], f"{en} y {es} deben ser el MISMO parser"
    principales = {id(p): n for n, p in sub.choices.items() if n in T.CLI_SUBCOMANDOS.values()}
    assert len(principales) == len(T.CLI_SUBCOMANDOS)
    assert nombres <= set(T.CLI_SUBCOMANDOS) | set(T.CLI_SUBCOMANDOS.values()), "subcomando sin mapear"


def _opciones_largas(parser):
    for accion in parser._actions:
        for opcion in accion.option_strings:
            if opcion.startswith("--"):
                yield accion, opcion


def test_cli_cada_opcion_tiene_su_nombre_en_ingles_en_el_mismo_argumento():
    sub = _subparsers(construir_parser())
    vistos = set()
    for nombre, parser in sub.choices.items():
        for accion, opcion in _opciones_largas(parser):
            if opcion in ("--help", "--version"):
                continue
            vistos.add(opcion)
            es = opcion if opcion in T.CLI_OPCIONES else T.invertir(T.CLI_OPCIONES).get(opcion)
            assert es is not None, f"{nombre}: {opcion} sin mapear en CLI_OPCIONES"
            assert T.CLI_OPCIONES[es] in accion.option_strings and es in accion.option_strings, (
                f"{nombre}: {es} y {T.CLI_OPCIONES[es]} deben ser el mismo argumento")
    assert {"--output", "--salida", "--pages", "--paginas", "--json-keys", "--json-claves"} <= vistos


def test_cli_dest_de_siempre():
    sub = _subparsers(construir_parser())
    excepciones = {"--md", "--csv", "--json", "--json-claves", "--help"}
    for nombre, parser in sub.choices.items():
        for accion, opcion in _opciones_largas(parser):
            es = opcion if opcion in T.CLI_OPCIONES else T.invertir(T.CLI_OPCIONES).get(opcion)
            if opcion in ("--help", "--version") or es in excepciones:
                continue
            assert accion.dest == es.lstrip("-").replace("-", "_"), f"{nombre}: dest de {es} cambió"


def test_cli_ayuda_en_ingles():
    """Los textos de ayuda no llevan caracteres del español (acentos, ñ, ¿ ¡)."""
    sub = _subparsers(construir_parser())
    malos = re.compile("[áéíóúñ¿¡Ñ]")
    for nombre, parser in sub.choices.items():
        textos = [parser.description or ""] + [a.help or "" for a in parser._actions]
        for t in textos:
            assert not malos.search(t), f"{nombre}: ayuda en español: {t[:60]!r}"
    assert not malos.search(construir_parser().description)


def test_cli_perfiles_y_valores_en_los_dos_idiomas(tmp_path):
    p = construir_parser()
    for ingles, esp in (("light", "minimo"), ("balanced", "equilibrado"), ("accurate", "maximo"), ("auto", "auto")):
        assert p.parse_args(["text", "x.pdf", "--profile", ingles]).perfil == esp
        assert p.parse_args(["texto", "x.pdf", "--perfil", esp]).perfil == esp
    a = p.parse_args(["anonymize", "x.pdf", "--fill", "white", "--mode", "faithful", "--detector", "all"])
    assert (a.relleno, a.modo, a.detector) == ("blanco", "fiel", ["todos"])
    assert p.parse_args(["locate", "x.json", "--value", "a", "--kind", "number"]).tipo == "numero"
    assert p.parse_args(["locate", "x.json", "--value", "a"]).json_keys == "es"


def test_cli_opciones_en_los_dos_idiomas_dan_el_mismo_namespace():
    p = construir_parser()
    es = p.parse_args(["ocr", "d.pdf", "--paginas", "1-2", "--tablas", "--resumen", "--json", "o.json",
                       "--firmas-visuales", "--manifiesto-rutas", "--idioma", "ko", "--modelos", "m"])
    en = p.parse_args(["ocr", "d.pdf", "--pages", "1-2", "--tables", "--summary", "--json", "o.json",
                       "--visual-signatures", "--manifest-paths", "--lang", "ko", "--models", "m"])
    assert vars(es).keys() == vars(en).keys()
    assert {k: v for k, v in vars(es).items() if k != "comando"} == {k: v for k, v in vars(en).items() if k != "comando"}


# ------------------------------------------------------------------ equivalencia de la salida
_TIEMPOS = re.compile(rb'"tiempo_ms": [0-9.eE+-]+|"elapsed_ms": [0-9.eE+-]+')


def _fijo(contenido: bytes) -> bytes:
    """El tiempo de ejecución por página es lo único que cambia entre dos corridas iguales."""
    return _TIEMPOS.sub(b'"t": 0', contenido)


@pytest.fixture(scope="module")
def pdf(tmp_path_factory):
    base = tmp_path_factory.mktemp("cli_en")
    return _pdf_nativo(base / "doc.pdf", TEXTOS_PAGINAS), base


def _correr(capsys, *argv):
    capsys.readouterr()
    codigo = main([str(a) for a in argv])
    salida = capsys.readouterr()
    return codigo, salida.out


def _basicos(base, ingles):
    return (["--profile", "light", "--models", base / "sin_modelos"] if ingles
            else ["--perfil", "minimo", "--modelos", base / "sin_modelos"])


@pytest.mark.parametrize("es,en", [("texto", "text"), ("layout", "layout"), ("markdown", "markdown"),
                                   ("estructura", "structure"), ("segmentos", "segments")])
def test_cli_stdout_identico_en_los_dos_idiomas(pdf, capsys, es, en):
    ruta, base = pdf
    c1, o1 = _correr(capsys, es, ruta, *_basicos(base, False))
    c2, o2 = _correr(capsys, en, ruta, *_basicos(base, True))
    assert c1 == c2 == 0 and o1 and _fijo(o1.encode()) == _fijo(o2.encode())


@pytest.mark.parametrize("es,en,sufijo", [("ocr", "ocr", "json"), ("estructura", "structure", "json"),
                                          ("segmentos", "segments", "json"), ("hocr", "hocr", "hocr"),
                                          ("alto", "alto", "xml"), ("markdown", "markdown", "md")])
def test_cli_archivos_identicos_byte_a_byte(pdf, capsys, es, en, sufijo):
    ruta, base = pdf
    a, b = base / f"{es}_es.{sufijo}", base / f"{en}_en.{sufijo}"
    opcion_es = "--json" if sufijo == "json" else "--salida"
    opcion_en = "--json" if sufijo == "json" else "--output"
    if es == "markdown":      # markdown no escribe a archivo: se compara su stdout redirigido
        _, o1 = _correr(capsys, es, ruta, *_basicos(base, False))
        _, o2 = _correr(capsys, en, ruta, *_basicos(base, True))
        assert o1 == o2
        return
    assert _correr(capsys, es, ruta, *_basicos(base, False), opcion_es, a)[0] == 0
    assert _correr(capsys, en, ruta, *_basicos(base, True), opcion_en, b)[0] == 0
    assert _fijo(a.read_bytes()) == _fijo(b.read_bytes()) and a.stat().st_size > 0


def test_cli_json_keys_en_es_el_mismo_json_con_otras_claves(pdf, capsys):
    ruta, base = pdf
    es, en = base / "k_es.json", base / "k_en.json"
    assert _correr(capsys, "ocr", ruta, *_basicos(base, True), "--json", es)[0] == 0
    assert _correr(capsys, "ocr", ruta, *_basicos(base, True), "--json", en, "--json-keys", "en")[0] == 0
    datos_es, datos_en = json.loads(es.read_text("utf-8")), json.loads(en.read_text("utf-8"))
    assert "paginas" in datos_es and "pages" in datos_en and "paginas" not in datos_en
    assert datos_en["pages"][0]["lines"][0]["text"]
    for pag in datos_es["paginas"]:
        pag["tiempo_ms"] = 0
    for pag in datos_en["pages"]:
        pag["elapsed_ms"] = 0
    assert T.traducir_claves(datos_es, "en") == datos_en
    assert T.claves_a_espanol_json(datos_en) == datos_es


def test_cli_json_keys_es_es_el_defecto_y_no_cambia_nada(pdf, capsys):
    ruta, base = pdf
    a, b = base / "d1.json", base / "d2.json"
    _correr(capsys, "structure", ruta, *_basicos(base, True), "--json", a)
    _correr(capsys, "structure", ruta, *_basicos(base, True), "--json", b, "--json-keys", "es")
    assert _fijo(a.read_bytes()) == _fijo(b.read_bytes())


def test_cli_entradas_json_en_ingles_se_aceptan(pdf, capsys):
    """Un JSON escrito con ``--json-keys en`` entra a ``locate`` y ``compare``; los segmentos con ``text``, a ``reinsert``."""
    ruta, base = pdf
    en, es = base / "e_en.json", base / "e_es.json"
    _correr(capsys, "ocr", ruta, *_basicos(base, True), "--json", en, "--json-keys", "en")
    _correr(capsys, "ocr", ruta, *_basicos(base, True), "--json", es)
    c1, u_es = _correr(capsys, "ubicar", es, "--valor", "veinte millones", "--tipo", "texto")
    c2, u_en = _correr(capsys, "locate", en, "--value", "veinte millones", "--kind", "text")
    assert c1 == c2 == 0 and u_es == u_en and json.loads(u_es)["resultados"]["valor"]["estado"] == "exacto"
    c3, u_en2 = _correr(capsys, "locate", en, "--value", "veinte millones", "--json-keys", "en")
    datos = json.loads(u_en2)
    assert datos["results"]["valor"]["status"] == "exacto" and datos["results"]["valor"]["matches"]
    assert T.claves_a_espanol_json(datos) == json.loads(u_es)
    c4, cmp_es = _correr(capsys, "comparar", es, en)
    c5, cmp_en = _correr(capsys, "compare", en, es)
    assert c4 == c5 == 0 and cmp_es.startswith("0 cambios")
    _, c_json = _correr(capsys, "compare", es, en, "--json", "-", "--json-keys", "en")
    assert json.loads(c_json)["summary"]["changes"] == 0


def test_cli_reinsert_acepta_segmentos_con_text(pdf, capsys):
    ruta, base = pdf
    _, seg_es = _correr(capsys, "segments", ruta, *_basicos(base, True))
    _, seg_en = _correr(capsys, "segments", ruta, *_basicos(base, True), "--json-keys", "en")
    segs_es, segs_en = json.loads(seg_es), json.loads(seg_en)
    assert segs_es and "texto" in segs_es[0] and "text" in segs_en[0] and "do_not_translate" in segs_en[0]
    a, b = base / "r_es.md", base / "r_en.md"
    f_es, f_en = base / "t_es.json", base / "t_en.json"
    f_es.write_text(json.dumps([{**s, "texto": "TRAD " + s["texto"]} for s in segs_es]), encoding="utf-8")
    f_en.write_text(json.dumps([{**s, "text": "TRAD " + s["text"]} for s in segs_en]), encoding="utf-8")
    assert _correr(capsys, "reinsertar", ruta, f_es, "-o", a, *_basicos(base, False))[0] == 0
    assert _correr(capsys, "reinsert", ruta, f_en, "--output", b, *_basicos(base, True))[0] == 0
    assert a.read_bytes() == b.read_bytes() and b"TRAD" in b.read_bytes()
    mixto = base / "t_mixto.json"
    mixto.write_text(json.dumps([{"id": segs_es[0]["id"], "texto": "a", "text": "b"}]), encoding="utf-8")
    assert _correr(capsys, "reinsert", ruta, mixto, "--output", base / "x.md", *_basicos(base, True))[0] == 2


def test_cli_ubicar_valor_como_alias_en_los_dos_idiomas_y_ambos_a_la_vez_no_rompen(pdf, capsys):
    ruta, base = pdf
    c, o = _correr(capsys, "locate", ruta, "--value", "veinte", "--valor", "millones", *_basicos(base, True))
    assert c == 0 and set(json.loads(o)["resultados"]) == {"valor[0]", "valor[1]"}   # mismo argumento (append)


# =============================================================================== HTTP
pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from legereocr.servicio.app import _PARAMETROS, crear_app, leer_parametros, Rechazo  # noqa: E402
from legereocr.servicio.config import Configuracion  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402
from tests.test_servicio import TOKEN, Servidor  # noqa: E402


def _rutas(app):
    return {r.path.replace(":str", "") for r in app.app.routes}


def test_http_cada_ruta_tiene_su_nombre_en_ingles(tmp_path):
    app = crear_app(Configuracion(precalentar=False, tmp=str(tmp_path)))
    rutas = _rutas(app)
    for es, en in T.HTTP_RUTAS.items():
        assert es in rutas and en in rutas, f"falta {es} o {en}"
    assert rutas == set(T.HTTP_RUTAS) | set(T.HTTP_RUTAS.values())
    manejadores = {}
    for r in app.app.routes:
        manejadores.setdefault((r.endpoint, tuple(sorted(r.methods))), set()).add(r.path.replace(":str", ""))
    assert all(len(v) == 2 for v in manejadores.values()), "cada manejador atiende exactamente sus dos nombres"


def test_http_cada_parametro_tiene_su_nombre_en_ingles():
    assert _PARAMETROS <= set(T.HTTP_PARAMETROS)
    assert leer_parametros("ocr", {"pages": "1-2", "tables": "true"}) == {"paginas": (1, 2), "tablas": True}
    assert leer_parametros("pdf", {"mode": "faithful", "transcribed": "0"}) == {"modo": "fiel", "transcrito": False}
    assert leer_parametros("locate", {"value": "202600000926", "value_kind": "number", "threshold": "0.9"}) == {
        "valor": "202600000926", "tipo_valor": "numero", "umbral": 0.9}
    assert leer_parametros("text", {}) == {} and leer_parametros("structure", {}) == {}
    with pytest.raises(Rechazo) as e:
        leer_parametros("ocr", {"pages": "1", "paginas": "1"})
    assert e.value.http == 400 and e.value.codigo == "parametro_duplicado"
    with pytest.raises(Rechazo):
        leer_parametros("ocr", {"ruta": "C:/x"})   # lo desconocido sigue rechazado


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = Servidor(tmp_path_factory.mktemp("srv_en"), trabajadores=2, cola=8, plazo=5, reciclar_trabajos=0,
                 max_cuerpo=2 * 2 ** 20, sinc_paginas=5, tasa=0)
    yield s
    s.cerrar()


def _json(r):
    return json.loads(r)


def test_http_misma_respuesta_por_las_dos_rutas_con_keys_es(srv):
    cuerpo = falsos.cuerpo("ECO")
    st1, _, r1 = srv.pedir("POST", "/v1/sincrono/ocr?paginas=1-2&tablas=1", cuerpo)
    st2, _, r2 = srv.pedir("POST", "/v1/sync/ocr?pages=1-2&tables=1", cuerpo)
    d1, d2 = _json(r1), _json(r2)
    assert st1 == st2 == 200 and d1.pop("pid") and d2.pop("pid") and d1 == d2
    assert d1["params"] == {"paginas": [1, 2], "tablas": True} and d1["tipo"] == "ocr"
    assert srv.pedir("GET", "/health")[0] == srv.pedir("GET", "/salud")[0] == 200
    assert _json(srv.pedir("GET", "/health")[2]) == _json(srv.pedir("GET", "/salud")[2]) == {"estado": "ok"}
    m1, m2 = srv.pedir("GET", "/metrics")[2], srv.pedir("GET", "/metricas")[2]
    assert m1.splitlines()[0] == m2.splitlines()[0] and b"legere_servicio_" in m1


def test_http_trabajo_asincrono_por_rutas_en_ingles(srv):
    st, h, r = srv.pedir("POST", "/v1/jobs?kind=text&name=a.png", falsos.cuerpo("ECO"))
    d = _json(r)
    assert st == 202 and h["location"] == f"/v1/trabajos/{d['id']}" and d["tipo"] == "texto" and d["nombre"] == "a.png"
    assert d["enlaces"]["resultado"].endswith("/resultado")
    srv.esperar_estado(d["id"])
    st, _, r = srv.pedir("GET", f"/v1/jobs/{d['id']}/result")
    res = _json(r)
    assert st == 200 and res["tipo"] == "texto" and "kind" not in res          # defecto: claves en español
    assert srv.pedir("GET", f"/v1/trabajos/{d['id']}/resultado")[2] == r        # mismo resultado por las dos rutas
    assert srv.pedir("DELETE", f"/v1/jobs/{d['id']}")[0] == 200
    assert srv.pedir("GET", "/v1/jobs/" + "0" * 32)[0] == 404


EN = {"X-Legere-Keys": "en"}


def test_http_claves_en_ingles_opt_in_con_la_cabecera(srv):
    st, h, r = srv.pedir("POST", "/v1/jobs?kind=ocr", falsos.cuerpo("ECO"), EN)
    d = _json(r)
    assert st == 202 and h["location"] == f"/v1/jobs/{d['id']}" and d["kind"] == "ocr" and "status" in d
    assert d["links"] == {"estado": f"/v1/jobs/{d['id']}", "resultado": f"/v1/jobs/{d['id']}/result"} or \
        d["links"] == {"status": f"/v1/jobs/{d['id']}", "result": f"/v1/jobs/{d['id']}/result"}
    assert d["links"] == {"status": f"/v1/jobs/{d['id']}", "result": f"/v1/jobs/{d['id']}/result"}
    final = srv.esperar_estado(d["id"])
    _, _, r = srv.pedir("GET", f"/v1/jobs/{d['id']}", cabeceras=EN)
    vista = _json(r)
    assert vista["status"] == "terminado" and vista["result"]["pages"] == 1 and "estado" not in vista
    _, _, es = srv.pedir("GET", f"/v1/trabajos/{d['id']}")
    assert T.traducir_claves(_json(es), "en")["status"] == vista["status"]
    _, _, res = srv.pedir("GET", f"/v1/jobs/{d['id']}/result", cabeceras=EN)
    cuerpo = _json(res)
    assert cuerpo["kind"] == "ocr" and "tipo" not in cuerpo
    assert T.claves_a_espanol_json(cuerpo) == _json(srv.pedir("GET", f"/v1/jobs/{d['id']}/result")[2])
    assert final["estado"] == "terminado"


def test_http_errores_en_ingles_opt_in(srv):
    st, _, r = srv.pedir("POST", "/v1/jobs?kind=rm", falsos.cuerpo("ECO"), EN)
    assert st == 400 and _json(r)["error"]["code"] == "tipo_invalido" and "message" in _json(r)["error"]
    st, _, r = srv.pedir("POST", "/v1/jobs?kind=rm", falsos.cuerpo("ECO"))
    assert st == 400 and _json(r)["error"]["codigo"] == "tipo_invalido"
    st, _, r = srv.pedir("GET", "/v1/jobs/" + "0" * 32, cabeceras=EN)
    assert st == 404 and _json(r)["error"]["code"] == "no_existe"
    st, _, r = srv.pedir("GET", "/nada", cabeceras=EN)
    assert st == 404 and "code" in _json(r)["error"]
    st, _, r = srv.pedir("GET", "/health", cabeceras=EN)
    assert st == 200 and _json(r) == {"status": "ok"}
    st, _, r = srv.pedir("GET", "/health", cabeceras={"X-Legere-Keys": "es"})
    assert _json(r) == {"estado": "ok"}
    st, _, r = srv.pedir("GET", "/v1/jobs/" + "0" * 32, cabeceras={"X-Legere-Keys": "fr"})
    assert st == 400 and _json(r)["error"]["codigo"] == "parametro_invalido"


def test_http_los_dos_nombres_a_la_vez_son_400(srv):
    cuerpo = falsos.cuerpo("ECO")
    for ruta in ("/v1/jobs?kind=ocr&tipo=ocr", "/v1/jobs?kind=ocr&pages=1&paginas=1",
                 "/v1/sync/ocr?tables=1&tablas=1", "/v1/trabajos?tipo=ocr&name=a&nombre=a"):
        st, _, r = srv.pedir("POST", ruta, cuerpo)
        assert st == 400 and _json(r)["error"]["codigo"] == "parametro_duplicado", ruta
    assert srv.gestor.resumen()["reservados"] == 0


def _lote(srv, cuerpo, ruta="/v1/batches", cabeceras=None):
    return srv.pedir("POST", ruta, json.dumps(cuerpo).encode(), {"Content-Type": "application/json", **(cabeceras or {})})


def test_http_lote_con_campos_en_ingles(srv):
    docs = [{"name": f"d{i}.png", "content": base64.b64encode(falsos.cuerpo(f"ECO-{i}")).decode()} for i in range(2)]
    st, h, r = _lote(srv, {"kind": "ocr", "documents": docs, "parameters": {"pages": "1"}}, cabeceras=EN)
    d = _json(r)
    assert st == 202 and h["location"].startswith("/v1/batches/") and len(d["jobs"]) == 2 and d["batch"]
    for t in d["jobs"]:
        srv.esperar_estado(t["id"])
    _, _, r = srv.pedir("GET", h["location"], cabeceras=EN)
    lote = _json(r)
    assert lote["status"] == "terminado" and lote["by_status"] == {"terminado": 2} and lote["total"] == 2
    st, h2, r = _lote(srv, {"tipo": "ocr", "documentos": [{"nombre": "d.png", "contenido": docs[0]["content"]}]},
                      "/v1/lotes")
    assert st == 202 and h2["location"].startswith("/v1/lotes/") and "lote" in _json(r)
    # los dos nombres a la vez: 400, a nivel de cuerpo, de documento y de parámetros
    for malo in ({"kind": "ocr", "tipo": "ocr", "documents": docs},
                 {"kind": "ocr", "documents": docs, "documentos": docs},
                 {"kind": "ocr", "documents": [{"content": docs[0]["content"], "contenido": docs[0]["content"]}]},
                 {"kind": "ocr", "documents": docs, "parameters": {"pages": "1", "paginas": "1"}}):
        st, _, r = _lote(srv, malo)
        assert st == 400 and _json(r)["error"]["codigo"] == "parametro_duplicado", malo
    assert srv.gestor.resumen()["reservados"] == 0


def test_http_idempotencia_es_la_misma_con_los_dos_idiomas(srv):
    cuerpo = falsos.cuerpo("ECO-IDEM")
    clave = {"Idempotency-Key": "clave-en-es-1"}
    st1, h1, r1 = srv.pedir("POST", "/v1/trabajos?tipo=ocr&paginas=1", cuerpo, clave)
    st2, h2, r2 = srv.pedir("POST", "/v1/jobs?kind=ocr&pages=1", cuerpo, clave, timeout=30)
    assert st1 == st2 == 202 and _json(r1)["id"] == _json(r2)["id"] and h2.get("idempotent-replayed") == "true"
    st3, _, r3 = srv.pedir("POST", "/v1/jobs?kind=ocr&pages=2", cuerpo, clave)
    assert st3 == 422 and _json(r3)["error"]["codigo"] == "clave_reusada"


def test_http_token_tasa_y_salud_publica_con_los_dos_nombres(tmp_path):
    s = Servidor(tmp_path, trabajadores=1, token=TOKEN, tasa=20)
    try:
        assert s.pedir("GET", "/health")[0] == 200 and s.pedir("GET", "/salud")[0] == 200   # públicas las dos
        for ruta in ("/metrics", "/metricas", "/v1/jobs/" + "0" * 32, "/v1/trabajos/" + "0" * 32):
            st, h, r = s.pedir("GET", ruta)
            assert st == 401 and h["www-authenticate"] == "Bearer", ruta
        st, _, r = s.pedir("GET", "/metrics", cabeceras=EN)
        assert st == 401 and _json(r)["error"]["code"] == "no_autorizado"
        assert s.pedir("POST", "/v1/jobs?kind=ocr", falsos.cuerpo("ECO"), token="x" * 26)[0] == 401
        assert s.pedir("POST", "/v1/sync/ocr", falsos.cuerpo("ECO"), token=TOKEN)[0] == 200
        codigos = [s.pedir("GET", "/metrics", token=TOKEN)[0] for _ in range(25)]
        assert 429 in codigos
        st, _, r = s.pedir("GET", "/metrics", token=TOKEN, cabeceras=EN)
        assert st == 429 and _json(r)["error"]["code"] == "tasa_excedida"
        assert s.pedir("GET", "/health")[0] == 200
    finally:
        s.cerrar()


def test_http_limites_iguales_en_ingles(srv):
    grande = falsos.cuerpo("ECO", b"x" * (3 * 2 ** 20))
    st, _, r = srv.pedir("POST", "/v1/jobs?kind=ocr", grande)
    assert st == 413 and _json(r)["error"]["codigo"] == "cuerpo_demasiado_grande"
    assert srv.pedir("POST", "/v1/jobs?kind=pdf&pages=1", falsos.cuerpo("ECO"))[0] == 400
    assert srv.pedir("POST", "/v1/jobs?kind=ocr&path=C:/x", falsos.cuerpo("ECO"))[0] == 400
    assert srv.pedir("POST", "/v1/sync/locate", falsos.cuerpo("ECO"))[0] == 400            # locate exige value
    assert srv.pedir("POST", "/v1/sync/locate?value=x&threshold=2", falsos.cuerpo("ECO"))[0] == 400
    assert srv.pedir("POST", "/v1/sync/locate?value=x&threshold=0.9&value_kind=number", falsos.cuerpo("ECO"))[0] == 200
    assert srv.pedir("POST", "/v1/jobs?kind=ocr", falsos.cuerpo("ECO"), {"Content-Type": "text/plain"})[0] == 415


# =============================================================================== MCP
from legereocr.servicio import mcp_stdio  # noqa: E402
from legereocr.servicio.cola import Gestor  # noqa: E402


@pytest.fixture(scope="module")
def mcp(tmp_path_factory):
    base = tmp_path_factory.mktemp("mcp_en")
    dentro = base / "docs"
    dentro.mkdir()
    (dentro / "a.png").write_bytes(falsos.cuerpo("ECO-MCP"))
    g = Gestor(Configuracion(trabajadores=1, cola=2, plazo=5, tmp=str(base), precalentar=False),
               procesador=f"{falsos.__name__}:procesar", iniciador=f"{falsos.__name__}:iniciar")
    assert g.iniciar(esperar=60)
    yield mcp_stdio.ServidorMcp(g, [Path(dentro).resolve()]), dentro
    g.cerrar(gracia=1)


def _llamar(servidor, nombre, argumentos, ident=1):
    return servidor.manejar({"jsonrpc": "2.0", "id": ident, "method": "tools/call",
                             "params": {"name": nombre, "arguments": argumentos}})


def _lista(servidor):
    return servidor.manejar({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]


def test_mcp_cada_herramienta_y_argumento_tiene_su_nombre_en_ingles():
    for h in mcp_stdio.HERRAMIENTAS:
        assert h["name"] in T.MCP_HERRAMIENTAS and h["name"] in T.MCP_TITULOS and h["name"] in T.MCP_DESCRIPCIONES
        for prop in h["inputSchema"]["properties"]:
            assert prop in T.MCP_ARGUMENTOS, f"{h['name']}.{prop} sin nombre inglés"
    assert set(T.MCP_HERRAMIENTAS) == {h["name"] for h in mcp_stdio.HERRAMIENTAS}


def test_mcp_tools_list_por_defecto_no_cambia_y_en_ingles_es_opt_in(mcp, monkeypatch):
    servidor, _ = mcp
    monkeypatch.delenv("LEGERE_MCP_IDIOMA", raising=False)
    assert _lista(servidor) == mcp_stdio.HERRAMIENTAS
    monkeypatch.setenv("LEGERE_MCP_IDIOMA", "es")
    assert _lista(servidor) == mcp_stdio.HERRAMIENTAS
    monkeypatch.setenv("LEGERE_MCP_IDIOMA", "en")
    herramientas = _lista(servidor)
    assert [h["name"] for h in herramientas] == ["ocr", "markdown", "locate"]
    locate = herramientas[2]
    assert set(locate["inputSchema"]["properties"]) == {"path", "value", "kind", "threshold"}
    assert locate["inputSchema"]["required"] == ["path", "value"]
    mala = re.compile("[áéíóúñ¿¡]")
    for h in herramientas:
        assert not mala.search(h["title"] + h["description"] + json.dumps(h["inputSchema"], ensure_ascii=False))
    assert herramientas[1]["inputSchema"]["properties"]["tables"] == {"type": "boolean"}


def test_mcp_nombres_ingleses_se_aceptan_siempre_y_dan_lo_mismo(mcp, monkeypatch):
    servidor, dentro = mcp
    for idioma in (None, "en"):
        if idioma:
            monkeypatch.setenv("LEGERE_MCP_IDIOMA", idioma)
        else:
            monkeypatch.delenv("LEGERE_MCP_IDIOMA", raising=False)
        es = _llamar(servidor, "ocr", {"ruta": str(dentro / "a.png"), "paginas": "1"})["result"]
        en = _llamar(servidor, "ocr", {"path": str(dentro / "a.png"), "pages": "1"})["result"]
        assert es == en and not es["isError"]
    monkeypatch.delenv("LEGERE_MCP_IDIOMA", raising=False)
    u_es = _llamar(servidor, "ubicar", {"ruta": "a.png", "valor": "x", "tipo": "numero", "umbral": 0.9})["result"]
    u_en = _llamar(servidor, "locate", {"path": "a.png", "value": "x", "kind": "number", "threshold": 0.9})["result"]
    mixto = _llamar(servidor, "locate", {"ruta": "a.png", "value": "x", "tipo": "numero", "threshold": 0.9})["result"]
    assert u_es == u_en == mixto and not u_es["isError"]
    # cuerpo JSON con keys=es por defecto, idéntico por los dos nombres de herramienta
    cuerpo_es = json.loads(u_es["content"][0]["text"])
    assert cuerpo_es["tipo"] == "ubicar" and cuerpo_es["params"]["tipo_valor"] == "numero"


def test_mcp_dos_nombres_del_mismo_argumento_son_error_de_argumentos(mcp):
    servidor, _ = mcp
    r = _llamar(servidor, "ocr", {"path": "a.png", "ruta": "a.png"})
    assert r["error"]["code"] == -32602
    assert _llamar(servidor, "ocr", {"path": "a.png", "extra": 1})["error"]["code"] == -32602
    assert _llamar(servidor, "locate", {"path": "a.png"})["error"]["code"] == -32602     # falta value
    assert _llamar(servidor, "desconocida", {})["error"]["code"] == -32602


def test_mcp_ruta_fuera_de_la_raiz_se_rechaza_con_los_dos_nombres(mcp):
    servidor, dentro = mcp
    for clave in ("ruta", "path"):
        r = _llamar(servidor, "ocr", {clave: "../fuera.png"})["result"]
        assert r["isError"] and "ruta no permitida" in r["content"][0]["text"]
    r = _llamar(servidor, "ocr", {"path": str(dentro.parent)})["result"]
    assert r["isError"]


def test_mcp_locate_con_claves_en_ingles_solo_con_el_idioma_en(mcp, monkeypatch):
    servidor, _ = mcp
    monkeypatch.setenv("LEGERE_MCP_IDIOMA", "en")
    cuerpo = json.loads(_llamar(servidor, "locate", {"path": "a.png", "value": "x"})["result"]["content"][0]["text"])
    assert cuerpo["kind"] == "ubicar" and "tipo" not in cuerpo


# =============================================================================== proceso real
def test_servicio_y_mcp_aceptan_opciones_en_ingles():
    from legereocr.servicio.__main__ import main as main_servicio
    for modulo in (main_servicio, mcp_stdio.main):
        with pytest.raises(SystemExit) as e:
            modulo(["--help"])
        assert e.value.code == 0
    with pytest.raises(SystemExit) as e:                        # el español sigue válido; un nombre inventado, no
        mcp_stdio.main(["--no-existe"])
    assert e.value.code == 2
    assert mcp_stdio.main(["--root", "C:/no/existe/xyz"]) == 2         # raíz inexistente: código 2, no excepción
