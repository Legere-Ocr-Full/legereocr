"""Arranque concurrente de trabajadores: OPENBLAS_NUM_THREADS debe estar puesto en el entorno de CADA hijo.

Verificación independiente (22-oct-2026): ``_entorno_hijo`` leía el valor previo fuera del candado y tomaba el valor
temporal de otro hilo por uno del operador; su hijo arrancaba sin él cuando el otro lo restauraba.
"""
import os
import threading

import pytest

from legereocr.servicio import cola


@pytest.fixture(autouse=True)
def _entorno_limpio(monkeypatch):
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.delenv("LEGERE_BLAS_HILOS", raising=False)


def test_segundo_hijo_no_toma_el_valor_temporal_del_primero():
    primero_dentro, soltar_primero = threading.Event(), threading.Event()
    segundo_dentro, ver_segundo = threading.Event(), threading.Event()
    visto = {}

    def uno():
        with cola._entorno_hijo():
            primero_dentro.set()
            soltar_primero.wait(5)

    def dos():
        with cola._entorno_hijo():
            segundo_dentro.set()
            ver_segundo.wait(5)
            visto["valor"] = os.environ.get("OPENBLAS_NUM_THREADS")

    h1 = threading.Thread(target=uno)
    h1.start()
    assert primero_dentro.wait(5)
    h2 = threading.Thread(target=dos)
    h2.start()
    segundo_dentro.wait(0.3)          # con el defecto entra de inmediato; con el candado espera al primero
    soltar_primero.set()
    assert segundo_dentro.wait(5)
    ver_segundo.set()
    h1.join(5)
    h2.join(5)
    assert visto["valor"] == "1"
    assert "OPENBLAS_NUM_THREADS" not in os.environ


def test_muchos_arranques_concurrentes_todos_con_el_valor():
    malos = []

    def hilo():
        for _ in range(60):
            with cola._entorno_hijo():
                if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
                    malos.append(1)

    hs = [threading.Thread(target=hilo) for _ in range(6)]
    [h.start() for h in hs]
    [h.join(30) for h in hs]
    assert not malos
    assert "OPENBLAS_NUM_THREADS" not in os.environ


def _modulo(*args, **entorno) -> str:
    """Lanza ``python -m <módulo>`` y devuelve el OPENBLAS_NUM_THREADS que veía el proceso al salir (sitecustomize)."""
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    raiz = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "sitecustomize.py").write_text(
            "import atexit, os\natexit.register(lambda: print('BLAS=' + repr(os.environ.get('OPENBLAS_NUM_THREADS'))))\n",
            encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "LEGERE_BLAS_HILOS")}
        env.update(entorno)
        env["PYTHONPATH"] = os.pathsep.join([d, str(raiz)])
        r = subprocess.run([sys.executable, "-m", *args], cwd=raiz, env=env, capture_output=True, text=True,
                           timeout=180, stdin=subprocess.DEVNULL)
    linea = [l for l in r.stdout.splitlines() if l.startswith("BLAS=")]
    assert linea, (r.returncode, r.stderr[-300:])
    return linea[-1][5:]


def test_python_m_cli_fija_un_hilo():
    assert _modulo("legereocr.cli", "--help") == "'1'"


def test_python_m_cli_no_pisa_al_operador():
    assert _modulo("legereocr.cli", "--help", OPENBLAS_NUM_THREADS="4") == "'4'"


def test_python_m_de_otro_modulo_no_toca_el_entorno():
    assert _modulo("legereocr.motores.descarga", "--help") == "None"
