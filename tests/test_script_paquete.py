"""El script ``legereocr`` (mismo nombre que el paquete) abre el MCP con ``mcp`` y, si no, es la CLI ``legere``."""
import re
from pathlib import Path

from legereocr import cli
from legereocr.servicio import mcp_stdio


def test_el_paquete_trae_un_script_con_su_nombre():
    texto = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    nombre = re.search(r'^name = "([^"]+)"', texto, re.M).group(1)
    scripts = texto.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    assert re.search(rf'^{re.escape(nombre)} = "legereocr\.cli:_main_paquete"', scripts, re.M)


def test_mcp_va_al_servidor_y_conserva_los_argumentos(monkeypatch):
    visto = []
    monkeypatch.setattr(mcp_stdio, "main", lambda argv=None: visto.append(argv) or 7)
    assert cli._main_paquete(["mcp", "--raiz", "docs"]) == 7
    assert visto == [["--raiz", "docs"]]


def test_lo_demas_va_a_la_cli(monkeypatch):
    visto = []
    monkeypatch.setattr(cli, "main", lambda argv=None: visto.append(argv) or 0)
    monkeypatch.setattr("sys.argv", ["legereocr", "ocr", "mcp"])
    assert cli._main_paquete() == 0
    assert visto == [["ocr", "mcp"]]


def test_mcp_sin_carpeta_autorizada_no_arranca(monkeypatch, capsys):
    monkeypatch.delenv("LEGERE_MCP_RAICES", raising=False)
    assert cli._main_paquete(["mcp"]) == 2
    assert "--raiz" in capsys.readouterr().err
