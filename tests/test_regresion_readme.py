"""Documentación: lo que prometen README.md y docs/ debe coincidir con el código."""

import re
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


def _leer(ruta: str) -> str:
    return (RAIZ / ruta).read_text(encoding="utf-8")


def test_readme_no_cita_opciones_de_cli_inexistentes():
    """README citaba `legere ocr --output`, que no existe (`ocr` escribe con `--json`)."""
    import argparse

    from legereocr import cli

    parser = cli.construir_parser()
    subs = {}
    for accion in parser._actions:
        if isinstance(accion, argparse._SubParsersAction):
            subs = dict(accion.choices)
    fallos = []
    for archivo in ("README.md", "README.es.md"):
        texto = _leer(archivo)
        for cmd, resto in re.findall(r"`?legere (\w+)((?: [^`\n#]*)?)`?", texto):
            sub = subs.get(cmd)
            if sub is None:
                continue
            validas = {o for a in sub._actions for o in a.option_strings}
            for opcion in re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", resto):
                if opcion not in validas:
                    fallos.append((archivo, cmd, opcion))
    assert not fallos, fallos


def test_readme_hotwords_sin_lm_sube_el_beam_a_dudosas():
    """Con `hotwords=` explícitos y pyctcdecode, el beam pasa de `off` a `dudosas` (no queda en `off`)."""
    pytest.importorskip("pyctcdecode")
    from legereocr import Legere

    assert Legere(hotwords=["ACME S.A.S."]).perfil.beam == "dudosas"
    for archivo in ("README.md", "README.es.md"):
        texto = _leer(archivo)
        tramo = texto[texto.index('Legere(hotwords='):][:700]          # el ejemplo y el párrafo que lo explica
        assert "dudosas" in tramo and "queda en `off`" not in tramo, archivo


def test_api_en_salud_y_metricas_no_validan_la_cabecera_de_claves():
    """La doc decía que cualquier valor distinto de en|es da 400; `/health` y `/metrics` no lo validan."""
    pytest.importorskip("starlette")
    from tests.test_servicio import Servidor

    import tempfile

    with tempfile.TemporaryDirectory() as d:
        s = Servidor(Path(d), trabajadores=1)
        try:
            assert s.pedir("GET", "/health", cabeceras={"X-Legere-Keys": "fr"})[0] == 200
            assert s.pedir("GET", "/v1/jobs/x", cabeceras={"X-Legere-Keys": "fr"})[0] == 400
        finally:
            s.cerrar()
    doc = _leer("docs/API-EN.md")
    assert "salvo en `/health` y `/metrics`" in doc


def test_errores_publicos_tienen_par_espanol_e_ingles_en_el_nivel_superior():
    import legereocr
    from legereocr._ingles import EXCEPCIONES
    for es, en in EXCEPCIONES.items():
        if hasattr(legereocr, en):
            assert getattr(legereocr, es) is getattr(legereocr, en), es
