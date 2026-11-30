"""Variables LEGERE_*: valores raros no deben caer con excepcion cruda ni aplicar otro valor."""
import importlib
import subprocess
import sys

import numpy as np
import pytest


def _importa_con(env_extra: dict, codigo: str):
    import os
    env = dict(os.environ, **env_extra)
    return subprocess.run([sys.executable, "-c", codigo], env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("var", ["LEGERE_CODIGOS_MAX", "LEGERE_CODIGOS_MAX_TEXTO"])
@pytest.mark.parametrize("valor", ["abc", "1.5", "-3"])
def test_codigos_variables_raras_no_tumban_el_import(var, valor):
    r = _importa_con({var: valor}, "import legereocr.codigos as c; print(c.MAX_TEXTO, c.MAX_CODIGOS)")
    assert r.returncode == 0, r.stderr[-300:]
    texto, codigos = map(int, r.stdout.split())
    assert texto > 0 and codigos > 0       # una errata no deja topes negativos (cortarian por el final)


def test_codigos_valor_valido_se_respeta():
    r = _importa_con({"LEGERE_CODIGOS_MAX": "7"}, "import legereocr.codigos as c; print(c.MAX_CODIGOS)")
    assert r.stdout.strip() == "7"


@pytest.mark.parametrize("valor", ["abc", "nan", "inf", "-inf"])
def test_jpeg_umbral_raro_no_cae(monkeypatch, valor):
    from legereocr.pre import jpeg
    monkeypatch.setenv("LEGERE_JPEG_UMBRAL", valor)
    img = np.full((64, 64, 3), 200, np.uint8)
    out, info = jpeg.aplicar(img)             # no debe lanzar
    assert isinstance(info, dict)


@pytest.mark.parametrize("valor", ["inf", "-inf", "1e999", "nan", "abc"])
def test_presupuesto_lineas_raro_no_cae(monkeypatch, valor):
    from legereocr import api
    monkeypatch.setenv("LEGERE_NIVEL2_LINEAS_MAX", valor)
    api._sin_presupuesto_trabajo(10, "LEGERE_NIVEL2_LINEAS_MAX", 100)   # no debe lanzar


@pytest.mark.parametrize("valor", ["inf", "1e999", "nan", "abc"])
def test_deconv_max_pixeles_raro_no_cae(monkeypatch, valor):
    from legereocr.pre import deconvolucion
    monkeypatch.setenv("LEGERE_DECONV_MAX_PIXELES", valor)
    assert deconvolucion.max_pixeles() > 0


@pytest.mark.parametrize("valor", ["²", "٣", "9" * 5000], ids=["superindice", "arabe", "largo"])
def test_blas_hilos_raro_no_tumba_el_import_del_ejecutable(valor):
    r = _importa_con({"LEGERE_BLAS_HILOS": valor, "OPENBLAS_NUM_THREADS": ""},
                     "import sys, runpy\nsys.argv=['legere']\nimport legereocr, os\n"
                     "print(os.environ.get('OPENBLAS_NUM_THREADS'))")
    assert r.returncode == 0, r.stderr[-300:]
    assert r.stdout.strip() == "1"          # lo no ASCII/imposible rige el default, como en servicio/cola.py


@pytest.mark.parametrize("valor", ["1", " 1 ", "1\t"])
def test_sellos_ignora_espacios_como_las_demas_banderas(monkeypatch, valor):
    from legereocr import sellos
    monkeypatch.setenv("LEGERE_SELLOS", valor)
    assert sellos.sellos_activos()


@pytest.mark.slow
def test_casillas_ignora_espacios(monkeypatch):
    from legereocr import Legere
    monkeypatch.setenv("LEGERE_CASILLAS", " 1 ")
    with Legere(perfil="minimo") as leg:
        assert leg._casillas


@pytest.mark.parametrize("crudo", ["nan", "inf", "-inf", "abc"])
def test_jpeg_umbral_no_finito_rige_el_default(monkeypatch, crudo):
    from legereocr.pre import jpeg
    monkeypatch.setenv("LEGERE_JPEG_UMBRAL", crudo)
    jpeg._umbral_env.cache_clear()
    assert jpeg._umbral_env(crudo) == jpeg.UMBRAL_BLOCOSIDAD
