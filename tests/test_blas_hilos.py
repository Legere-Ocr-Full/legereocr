"""OPENBLAS_NUM_THREADS: el trabajador de la cola lo recibe; los ejecutables lo fijan sin pisar al operador."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
_CODIGO = ("import sys; sys.argv[0] = sys.argv[1]; import legereocr, os; "
           "print(os.environ.get('OPENBLAS_NUM_THREADS', '<nada>'))")


def _hijo(argv0: str, **entorno) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "LEGERE_BLAS_HILOS")}
    env.update(entorno)
    r = subprocess.run([sys.executable, "-c", _CODIGO, argv0], cwd=RAIZ, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-300:]
    return r.stdout.strip()


def test_ejecutable_fija_un_hilo():
    assert _hijo("legere.exe") == "1"
    assert _hijo("legere-servicio") == "1"


def test_ejecutable_no_pisa_el_valor_del_operador():
    assert _hijo("legere.exe", OPENBLAS_NUM_THREADS="3") == "3"


def test_ejecutable_respeta_legere_blas_hilos():
    assert _hijo("legere.exe", LEGERE_BLAS_HILOS="2") == "2"
    assert _hijo("legere.exe", LEGERE_BLAS_HILOS="x") == "1"


def test_como_libreria_no_toca_el_entorno():
    assert _hijo("mi_script.py") == "<nada>"


def test_entorno_hijo_restaura_y_no_pisa(monkeypatch):
    from legereocr.servicio.cola import _entorno_hijo
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.delenv("LEGERE_BLAS_HILOS", raising=False)
    with _entorno_hijo():
        assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert "OPENBLAS_NUM_THREADS" not in os.environ
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "5")
    with _entorno_hijo():
        assert os.environ["OPENBLAS_NUM_THREADS"] == "5"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "5"


def test_trabajador_de_la_cola_recibe_la_variable(tmp_path, monkeypatch):
    pytest.importorskip("starlette")
    from legereocr.servicio.cola import Gestor
    from legereocr.servicio.config import Configuracion
    from tests import servicio_falsos as falsos
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.delenv("LEGERE_BLAS_HILOS", raising=False)
    salida = tmp_path / "entorno.txt"
    monkeypatch.setenv("LEGERE_PRUEBA_ENTORNO", str(salida))
    g = Gestor(Configuracion(tmp=str(tmp_path)), procesador=f"{falsos.__name__}:procesar",
               iniciador=f"{falsos.__name__}:iniciar_entorno")
    try:
        assert g.iniciar(esperar=60)
        assert salida.read_text(encoding="utf-8") == "1"
        assert "OPENBLAS_NUM_THREADS" not in os.environ      # el padre queda como estaba
    finally:
        g.cerrar()
