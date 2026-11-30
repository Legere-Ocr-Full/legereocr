"""Opciones ``sin_marginales`` / ``sin_figuras`` del Markdown en HTTP y MCP, con su par en inglés."""
import sys
import types

import pytest

from legereocr.servicio import trabajador
from legereocr.servicio.app import Rechazo, leer_parametros
from legereocr.servicio.mcp_stdio import ArgumentosInvalidos, _normalizar_llamada, _parametros


def test_http_acepta_los_dos_idiomas():
    assert leer_parametros("markdown", {"sin_marginales": "1", "sin_figuras": "false"}) == {
        "sin_marginales": True, "sin_figuras": False}
    assert leer_parametros("markdown", {"without_margins": "true", "without_figures": "0"}) == {
        "sin_marginales": True, "sin_figuras": False}
    assert leer_parametros("markdown", {}) == {}


def test_http_rechaza_duplicado_otro_tipo_y_valor_malo():
    with pytest.raises(Rechazo):
        leer_parametros("markdown", {"sin_marginales": "1", "without_margins": "1"})
    with pytest.raises(Rechazo):
        leer_parametros("ocr", {"sin_figuras": "1"})
    with pytest.raises(Rechazo):
        leer_parametros("markdown", {"sin_figuras": "quizas"})


def test_mcp_acepta_los_dos_idiomas():
    for args in ({"ruta": "a", "sin_marginales": True, "sin_figuras": False},
                 {"path": "a", "without_margins": True, "without_figures": False}):
        nombre, norm = _normalizar_llamada("markdown", args)
        assert _parametros(nombre, norm)[1] == {"sin_marginales": True, "sin_figuras": False}


def test_mcp_valida_tipo_y_herramienta():
    with pytest.raises(ArgumentosInvalidos):
        _parametros("markdown", {"ruta": "a", "sin_marginales": "si"})
    with pytest.raises(ArgumentosInvalidos):
        _parametros("ocr", {"ruta": "a", "sin_marginales": True})


def test_trabajador_pasa_las_opciones_a_markdown(tmp_path, monkeypatch):
    visto = {}

    def falso_markdown(doc, opciones=None, **kw):
        visto.update(kw)
        return "# t\n"

    import importlib
    modulo = importlib.import_module("legereocr.salidas.markdown")   # el atributo del paquete es la FUNCION
    modulo = sys.modules["legereocr.salidas.markdown"]
    monkeypatch.setattr(modulo, "markdown", falso_markdown)
    monkeypatch.setattr(trabajador, "verificar_entrada", lambda *a, **k: None)
    monkeypatch.setattr(trabajador, "_con_parcial", lambda meta, paginas: meta)
    doc = types.SimpleNamespace(paginas=[object()], ruta="")
    ocr = types.SimpleNamespace(analizar=lambda *a, **k: doc)
    entrada = tmp_path / "e.png"
    entrada.write_bytes(b"x")
    carpeta = tmp_path / "t"
    carpeta.mkdir()
    meta = trabajador.procesar({"entrada": str(entrada), "dir": str(carpeta), "tipo": "markdown",
                                "params": {"sin_marginales": True}}, {"legere": ocr})
    assert visto == {"sin_marginales": True, "sin_figuras": False} and meta["archivo"] == "resultado.md"
