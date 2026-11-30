"""RAM pico (working set máximo del proceso) de un perfil sobre las páginas más degradadas.

    python -I -X utf8 benchmark/fase0/ram_escalada.py PERFIL ESCALAR(0|1) REFERENCIA.jsonl [N]

Procesa, en orden de ``prop_conf_baja`` descendente según REFERENCIA (salida de equilibrado), las N
páginas más degradadas (30 por defecto) en un solo proceso con ``LEGERE_ARENA=0`` y escribe una
línea JSON con el pico de memoria, el modelo ya cargado y los segundos por página.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
os.environ["LEGERE_ARENA"] = "0"

from legereocr import Legere  # noqa: E402


def pico_wset_mb() -> int:
    """Working set máximo del proceso (PeakWorkingSetSize, Windows)."""
    class Contadores(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = Contadores()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Contadores), ctypes.c_ulong]
    ctypes.windll.psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2**20)


def main() -> None:
    perfil, escalar, ref = sys.argv[1], sys.argv[2] == "1", Path(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    modelos = Path(os.environ.get("LEGERE_MODELOS_DIR") or RAIZ / "modelos")
    filas = [json.loads(x) for x in ref.read_text(encoding="utf-8").splitlines() if x.strip()]
    filas = [f for f in filas if f.get("config", "legere-nivel2") == "legere-nivel2"]
    filas.sort(key=lambda f: -(f["diagnostico"].get("prop_conf_baja") or 0))
    imagenes = [RAIZ / "benchmark" / "fase0" / "corpus" / "imagenes" / f"{f['id']}__{f['variante']}.png"
                for f in filas[:n]]
    t0 = time.perf_counter()
    with Legere(perfil=perfil, modelos_dir=modelos, escalar=escalar) as lg:
        escaladas = 0
        for ruta in imagenes:
            doc = lg.analizar(ruta)
            escaladas += bool(doc.paginas[0].diagnostico.get("escalada_intentada"))
        print(json.dumps({"perfil": perfil, "escalar": escalar, "paginas": len(imagenes),
                          "escaladas": escaladas,
                          "pico_wset_mb": pico_wset_mb(),
                          "s_por_pagina": round((time.perf_counter() - t0) / len(imagenes), 2)}))


if __name__ == "__main__":
    main()
