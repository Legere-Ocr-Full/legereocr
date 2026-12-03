"""Metadatos de instalación: marcadores de los extras `codigos` y `beam`, y los mensajes claros de entorno."""
from __future__ import annotations

from pathlib import Path

import pytest
from packaging.requirements import Requirement

RAIZ = Path(__file__).resolve().parent.parent


def _extra(nombre: str) -> list[Requirement]:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    proyecto = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return [Requirement(r) for r in proyecto["optional-dependencies"][nombre]]


def _aplica(reqs: list[Requirement], python: str) -> list[Requirement]:
    entorno = {"python_version": python, "extra": ""}
    return [r for r in reqs if r.marker is None or r.marker.evaluate(entorno)]


def test_codigos_en_310_queda_en_zxing_con_rueda():
    activos = _aplica(_extra("codigos"), "3.10")
    assert len(activos) == 1
    assert activos[0].specifier.contains("3.1.1") and not activos[0].specifier.contains("3.2.0.post1")


@pytest.mark.parametrize("python", ["3.11", "3.12", "3.13", "3.14", "3.15"])
def test_codigos_desde_311_admite_la_ultima(python):
    activos = _aplica(_extra("codigos"), python)
    assert len(activos) == 1 and activos[0].specifier.contains("3.2.0.post1")


@pytest.mark.parametrize("python,esperado", [("3.10", 1), ("3.12", 1), ("3.13", 0), ("3.14", 0)])
def test_beam_se_omite_donde_pyctcdecode_no_resuelve(python, esperado):
    assert len(_aplica(_extra("beam"), python)) == esperado


def test_mensaje_beam_dice_python_y_que_hacer(monkeypatch):
    import sys
    from collections import namedtuple

    from legereocr.motores.decodificacion import mensaje_beam_no_disponible

    Info = namedtuple("Info", "major minor micro releaselevel serial")
    monkeypatch.setattr(sys, "version_info", Info(3, 14, 0, "final", 0))
    msg = mensaje_beam_no_disponible()
    assert "3.14" in msg and "3.10 a 3.12" in msg and "greedy" in msg
    monkeypatch.setattr(sys, "version_info", Info(3, 12, 0, "final", 0))
    msg = mensaje_beam_no_disponible()
    assert "3.12" in msg and "legereocr[beam]" in msg


def test_mcp_sin_raices_dice_que_pasar(monkeypatch, capsys):
    from legereocr.servicio import mcp_stdio

    monkeypatch.delenv("LEGERE_MCP_RAICES", raising=False)
    assert mcp_stdio.main([]) == 2
    err = capsys.readouterr().err
    assert "--raiz" in err and "LEGERE_MCP_RAICES" in err and "args" in err
