"""Lanzador del arnés oficial de olmOCR-bench en Windows.

El arnés (``olmocr.bench.benchmark``) asume rutas POSIX: compara ``os.path.relpath`` (con ``\`` en Windows)
con el campo ``pdf`` de los jsonl (con ``/``). Aquí se normaliza ``relpath`` a ``/`` y se delega, sin tocar
el código oficial. Uso: ``python bench_olmocr_win.py <args del arnés>`` con ``PYTHONPATH`` al clon de olmocr.
"""
import os
import runpy
import sys

_relpath = os.path.relpath
os.path.relpath = lambda *a, **k: _relpath(*a, **k).replace("\\", "/")
sys.argv[0] = "olmocr.bench.benchmark"
runpy.run_module("olmocr.bench.benchmark", run_name="__main__", alter_sys=True)
