"""La CLI, el servicio HTTP y el MCP vistos desde fuera."""

import subprocess
import sys

import pytest

from legereocr import anclaje

pytest.importorskip("starlette")

from legereocr.servicio.app import Rechazo, TIPOS_VALOR, leer_parametros  # noqa: E402
from legereocr.servicio import mcp_stdio  # noqa: E402


def test_tipos_de_valor_del_servicio_son_los_del_nucleo():
    assert tuple(TIPOS_VALOR) == tuple(anclaje.TIPOS) == tuple(mcp_stdio.TIPOS_VALOR)


@pytest.mark.parametrize("tipo", ["contrato", "nit", "xx-yy", "NUMERO", "text "])
def test_http_ubicar_con_tipo_valor_desconocido_es_400_y_no_500(tipo):
    """Antes pasaba la regex ``[\\w-]{1,40}``, el trabajador gastaba el OCR y fallaba con ValueError (500 interno)."""
    with pytest.raises(Rechazo) as exc:
        leer_parametros("ubicar", {"valor": "202600000926", "tipo_valor": tipo})
    assert exc.value.http == 400


@pytest.mark.parametrize("tipo", ["texto", "numero", "fecha", "codigo", "text", "number", "date", "code"])
def test_http_ubicar_acepta_los_tipos_reales_en_los_dos_idiomas(tipo):
    params = leer_parametros("ubicar", {"valor": "202600000926", "tipo_valor": tipo})
    assert params["tipo_valor"] in anclaje.TIPOS


@pytest.mark.parametrize("tipo", ["contrato", "nit", "xx-yy"])
def test_mcp_ubicar_con_tipo_desconocido_es_argumento_invalido(tipo):
    with pytest.raises(mcp_stdio.ArgumentosInvalidos):
        mcp_stdio._parametros("ubicar", {"valor": "202600000926", "tipo": tipo})


def test_mcp_ubicar_acepta_el_tipo_real():
    assert mcp_stdio._parametros("ubicar", {"valor": "1", "tipo": "numero"})[1]["tipo_valor"] == "numero"


def _cli(*args):
    codigo = "import sys;from legereocr.cli import main;sys.exit(main(sys.argv[1:]))"
    return subprocess.run([sys.executable, "-c", codigo, *args], capture_output=True, timeout=120)


@pytest.mark.parametrize("idioma", ["zz", "", "es,zz", "klingon"])
def test_cli_idioma_no_soportado_es_error_de_uso_2_antes_de_cargar_nada(tmp_path, idioma):
    """Un argumento inválido sale con 2 (uso), no con 1 (fallo de proceso), y sin tocar el documento."""
    r = _cli("ocr", str(tmp_path / "no_existe.png"), "--idioma", idioma)
    assert r.returncode == 2, r.stderr.decode("utf-8", "replace")[-300:]
    assert b"no soportado" in r.stderr


def test_cli_idioma_valido_sigue_aceptandose(tmp_path):
    r = _cli("ocr", str(tmp_path / "no_existe.png"), "--idioma", "es-CO")
    assert r.returncode == 1          # llega a la ingesta: el archivo no existe
