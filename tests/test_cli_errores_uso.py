"""Errores de uso de la CLI, extras opcionales y MCP. Sin modelos."""

from __future__ import annotations

import os
import stat
import sys

import pytest
from PIL import Image

from legereocr.cli import main


def _imagen(ruta):
    Image.new("RGB", (40, 40), "white").save(ruta)
    return ruta


@pytest.mark.parametrize("sub", ["excel", "word", "svg", "mejorar", "xlsx", "docx", "enhance"])
def test_entrada_inexistente_dice_que_el_archivo_no_existe(tmp_path, capsys, sub):
    """Antes se quejaban de la carpeta del -o por defecto (derivada de la entrada)."""
    codigo = main([sub, str(tmp_path / "no" / "fantasma.pdf")])
    err = capsys.readouterr().err
    assert codigo == 1
    assert "no existe el archivo" in err and "carpeta" not in err
    assert "IngestaError" not in err and "Traceback" not in err


@pytest.mark.parametrize("sub", ["texto", "word", "ocr", "mejorar"])
def test_entrada_carpeta_se_nombra_como_carpeta(tmp_path, capsys, sub):
    codigo = main([sub, str(tmp_path)])
    err = capsys.readouterr().err
    assert codigo == 1
    assert "es una carpeta" in err


def test_salida_de_solo_lectura_falla_antes_de_procesar(tmp_path, capsys):
    entrada = _imagen(tmp_path / "a.png")
    salida = tmp_path / "ro.json"
    salida.write_text("x")
    os.chmod(salida, stat.S_IREAD)
    try:
        if os.access(salida, os.W_OK):
            pytest.skip("el sistema de archivos no respeta el modo de solo lectura (¿root?)")
        codigo = main(["ocr", str(entrada), "--json", str(salida)])
    finally:
        os.chmod(salida, stat.S_IREAD | stat.S_IWRITE)
    assert codigo == 2
    assert "solo lectura" in capsys.readouterr().err


@pytest.mark.parametrize("sub,mal", [("excel", "o.txt"), ("word", "o.txt"), ("xlsx", "o.docx"), ("docx", "o.xlsx")])
def test_extension_de_salida_incorrecta_es_error_de_uso(tmp_path, capsys, sub, mal):
    entrada = _imagen(tmp_path / "a.png")
    codigo = main([sub, str(entrada), "-o", str(tmp_path / mal)])
    assert codigo == 2
    assert "debe terminar en" in capsys.readouterr().err
    assert not (tmp_path / mal).exists()


@pytest.mark.parametrize("sub,modulo,ext,pista", [("excel", "openpyxl", ".xlsx", "pip install openpyxl"),
                                                  ("word", "docx", ".docx", "pip install python-docx")])
def test_sin_extra_da_la_receta_de_instalacion_antes_del_ocr(tmp_path, capsys, monkeypatch, sub, modulo, ext, pista):
    entrada = _imagen(tmp_path / "a.png")
    monkeypatch.setitem(sys.modules, modulo, None)      # import -> ImportError
    codigo = main([sub, str(entrada), "-o", str(tmp_path / ("o" + ext))])
    err = capsys.readouterr().err
    assert codigo == 1
    assert pista in err and "Traceback" not in err and "Faltan modelos" not in err


def test_manifiesto_ilegible_dice_cual_y_por_que(tmp_path, capsys):
    codigo = main(["verificar", str(tmp_path / "falta.manifiesto.json")])
    err = capsys.readouterr().err
    assert codigo == 2
    assert "falta.manifiesto.json" in err and "no existe" in err
    malo = tmp_path / "malo.json"
    malo.write_text("{no json")
    main(["verificar", str(malo)])
    assert "JSON" in capsys.readouterr().err


def test_modelos_faltantes_no_manda_a_un_venv_inexistente():
    from pathlib import Path
    for fuente in ("api.py", "tablas/__init__.py"):
        texto = (Path(__file__).resolve().parent.parent / "legereocr" / fuente).read_text(encoding="utf-8")
        assert ".venv" not in texto.split("Faltan")[1].split("descarga")[0]


def test_mcp_argumento_desconocido_lista_los_admitidos():
    from legereocr.servicio import mcp_stdio
    with pytest.raises(mcp_stdio.ArgumentosInvalidos) as exc:
        mcp_stdio._parametros("ocr", {"zzz": 1})
    assert "zzz" in str(exc.value) and "admitidos" in str(exc.value) and "ruta" in str(exc.value)
