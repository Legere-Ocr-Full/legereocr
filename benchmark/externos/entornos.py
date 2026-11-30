"""Prepara los entornos de evaluación de los benchmarks externos FUERA del .venv del repo.

    python benchmark/externos/entornos.py            # ambos
    python benchmark/externos/entornos.py omnidocbench | olmocr

Crea (por defecto en ``<tmp>``; cambiar con ``LEGERE_EXT_ENTORNOS``):
  omnieval_src/  + venv_omnidoc/   evaluador oficial de OmniDocBench (Python 3.10, versiones fijadas por su pyproject)
  olmocr_src/    + venv_olmocr/    arnés oficial de olmOCR-bench (Python 3.12; solo las dependencias de ``olmocr.bench``)
Necesita ``git`` y red HTTPS. ``uv`` se instala en un venv auxiliar para obtener Python 3.10.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BASE = Path((os.environ.get("LEGERE_EXT_ENTORNOS") or sys.exit("Falta la variable de entorno LEGERE_EXT_ENTORNOS (carpeta donde crear los venvs).")))
# Commits con los que se validó este adaptador.
COMMIT_OMNI = "f133a71e9e91c3621c7ce8994200a7b394a06eb3"
COMMIT_OLM = "f7cfe4c22098b154c76b6ec950d1c0a464eecf8d"


def _py(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _run(*cmd, cwd=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)


def _uv() -> Path:
    aux = BASE / "uvtool"
    if not _py(aux).exists():
        _run(sys.executable, "-m", "venv", aux)
        _run(_py(aux), "-m", "pip", "install", "-q", "uv")
    return aux / ("Scripts/uv.exe" if os.name == "nt" else "bin/uv")


def _clonar(url: str, destino: Path, commit: str):
    if not destino.exists():
        _run("git", "clone", "-q", url, destino)
    _run("git", "checkout", "-q", commit, cwd=destino)


def omnidocbench():
    src, venv = BASE / "omnieval_src", BASE / "venv_omnidoc"
    _clonar("https://github.com/opendatalab/OmniDocBench", src, COMMIT_OMNI)
    uv = _uv()
    if not _py(venv).exists():
        _run(uv, "venv", "--python", "3.10", venv)
    _run(uv, "pip", "install", "--python", _py(venv), "-e", src)


def olmocr():
    src, venv = BASE / "olmocr_src", BASE / "venv_olmocr"
    _clonar("https://github.com/allenai/olmocr", src, COMMIT_OLM)
    uv = _uv()
    if not _py(venv).exists():
        _run(uv, "venv", "--python", "3.12", venv)
    _run(uv, "pip", "install", "--python", _py(venv), "pypdf", "tqdm", "fuzzysearch", "rapidfuzz",
         "beautifulsoup4", "lxml", "numpy", "playwright", "pillow", "requests")
    # Chromium headless solo lo usan las pruebas de matemáticas (KaTeX).
    _run(_py(venv), "-m", "playwright", "install", "chromium")


if __name__ == "__main__":
    BASE.mkdir(parents=True, exist_ok=True)
    quien = sys.argv[1:] or ["omnidocbench", "olmocr"]
    for q in quien:
        {"omnidocbench": omnidocbench, "olmocr": olmocr}[q]()
    print("listo")
