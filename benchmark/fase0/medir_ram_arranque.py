"""Mide RAM pico de PROCESO y carga (import + constructor) de LegereOCR — fase 0.

Motivación (auditoría jun 2026): el §8.3 del informe comparaba el footprint de
DISCO de v0.1 (272 MB instalados) contra la RAM pico de PROCESO de
paddle-espejo (1.45 GB, ``resultados_paddle_espejo_meta.json``) — unidades
distintas. Este script produce el dato homogéneo del lado Legere:

- ``peak_wset_mb`` (PeakWorkingSetSize vía psapi/ctypes, lo mismo que reporta
  ``correr_paddle.py``) tras: import, constructor (sesiones ONNX), OCR de una
  página `limpia` y OCR de una `fuerte` del corpus (gt_001/gt_005, las del
  subconjunto fijo de repetibilidad). Es **cota inferior** del pico de una
  corrida completa (172 imágenes, workers=2).
- ``carga_s`` espejo del lado paddle (``carga_modelo_s`` = import paddleocr +
  constructor PaddleOCR): aquí import legereocr + ``Legere()`` — las sesiones
  cargan en el constructor.

Cada repetición corre en un SUBPROCESO fresco: el peak working set es por
proceso y no se puede "resetear". Usa el paquete CONGELADO de la corrida
(``_paquete_medido``) y ``LEGERE_NIVEL2=0``, como ``correr_legere.py``.

OJO contención: la RAM pico es insensible a la carga de CPU concurrente; los
TIEMPOS de carga medidos con otra carga activa son cota superior y quedan
marcados con ``contencion`` en el JSON.

Uso:
  .venv\\Scripts\\python.exe benchmark\\fase0\\medir_ram_arranque.py --reps 3
  .venv\\Scripts\\python.exe benchmark\\fase0\\medir_ram_arranque.py --una   # interno

Salida: ``benchmark/fase0/medir_ram_arranque.json`` (gitignorado) + resumen.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent          # benchmark/fase0
RAIZ = AQUI.parents[1]                          # raíz del repo
PAQUETE = AQUI / "_paquete_medido"              # paquete congelado de la corrida
IMG_LIMPIA = AQUI / "corpus" / "imagenes" / "gt_001__limpia.png"
IMG_FUERTE = AQUI / "corpus" / "imagenes" / "gt_005__fuerte.png"
SALIDA = AQUI / "medir_ram_arranque.json"


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
# Desde Win7 la función vive en kernel32 como K32GetProcessMemoryInfo; psapi.dll
# es un alias de compatibilidad. Sin argtypes explícitos el HANDLE pseudo (-1)
# se trunca en 64 bits y la llamada falla.
try:
    _gpmi = _kernel32.K32GetProcessMemoryInfo
except AttributeError:                              # pragma: no cover — Windows viejo
    _gpmi = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
_gpmi.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
_gpmi.restype = wt.BOOL
_kernel32.GetCurrentProcess.restype = wt.HANDLE


def peak_wset_mb() -> float:
    """PeakWorkingSetSize del proceso actual, en MB (mismo dato que psutil peak_wset)."""
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(pmc)
    if not _gpmi(_kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)


def medir_una() -> dict:
    """Una pasada completa en ESTE proceso (debe ser un proceso fresco)."""
    os.environ.setdefault("LEGERE_NIVEL2", "0")   # mismo entorno base que la corrida
    sys.path.insert(0, str(PAQUETE))              # paquete congelado a2d069e1e176fa0a
    reg: dict = {"peak_mb_base": peak_wset_mb()}

    t0 = time.perf_counter()
    from legereocr import Legere                  # noqa: PLC0415 — medir el import ES el punto
    reg["t_import_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    legere = Legere(perfil="auto", modelos_dir=RAIZ / "modelos")
    reg["t_constructor_s"] = round(time.perf_counter() - t0, 2)
    reg["carga_s"] = round(reg["t_import_s"] + reg["t_constructor_s"], 2)
    reg["perfil"] = legere.perfil.nombre
    reg["peak_mb_tras_carga"] = peak_wset_mb()

    for etiqueta, ruta in (("limpia", IMG_LIMPIA), ("fuerte", IMG_FUERTE)):
        t0 = time.perf_counter()
        doc = legere.analizar(ruta)
        reg[f"t_ocr_{etiqueta}_s"] = round(time.perf_counter() - t0, 2)
        reg[f"n_lineas_{etiqueta}"] = len(doc.paginas[0].lineas)
        reg[f"peak_mb_tras_{etiqueta}"] = peak_wset_mb()
    return reg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--una", action="store_true", help="modo hijo: una pasada, JSON a stdout")
    args = ap.parse_args()

    if args.una:
        print(json.dumps(medir_una(), ensure_ascii=False))
        return 0

    reps = []
    for i in range(args.reps):
        # errors="replace": los logs de la librería en stderr pueden venir en
        # cp1252 (consola Windows) y no deben tumbar la medición.
        out = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--una"],
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", check=True)
        reg = json.loads(out.stdout.strip().splitlines()[-1])
        reps.append(reg)
        print(f"rep {i + 1}/{args.reps}: carga={reg['carga_s']}s "
              f"peak carga={reg['peak_mb_tras_carga']} MB, "
              f"limpia={reg['peak_mb_tras_limpia']} MB, "
              f"fuerte={reg['peak_mb_tras_fuerte']} MB", flush=True)

    def mediana(campo: str) -> float:
        return round(statistics.median(r[campo] for r in reps), 2)

    resumen = {
        "_nota": "RAM pico de proceso (PeakWorkingSetSize) y carga de LegereOCR, "
                 "paquete congelado de la corrida fase 0, perfil auto→minimo. "
                 "El pico tras 2 páginas es COTA INFERIOR del pico de la corrida "
                 "completa. Comparable con ram_pico_proceso_mb/carga_modelo_s de "
                 "resultados_paddle_espejo_meta.json (peak_wset, import+constructor).",
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "contencion": {"paddle_mejor_en_curso":
                       (AQUI / "_en_curso_resultados_paddle_mejor.txt").exists()},
        "paquete": str(PAQUETE),
        "n_reps": len(reps),
        "medianas": {
            "carga_s": mediana("carga_s"),
            "t_import_s": mediana("t_import_s"),
            "t_constructor_s": mediana("t_constructor_s"),
            "peak_mb_tras_carga": mediana("peak_mb_tras_carga"),
            "peak_mb_tras_limpia": mediana("peak_mb_tras_limpia"),
            "peak_mb_tras_fuerte": mediana("peak_mb_tras_fuerte"),
        },
        "reps": reps,
    }
    SALIDA.write_text(json.dumps(resumen, ensure_ascii=False, indent=1), encoding="utf-8")
    m = resumen["medianas"]
    print(f"\nmedianas ({len(reps)} reps, proceso fresco c/u): "
          f"carga {m['carga_s']} s (import {m['t_import_s']} + constructor "
          f"{m['t_constructor_s']}); peak {m['peak_mb_tras_carga']} MB tras carga, "
          f"{m['peak_mb_tras_limpia']} tras limpia, {m['peak_mb_tras_fuerte']} tras fuerte")
    print(f"salida: {SALIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
