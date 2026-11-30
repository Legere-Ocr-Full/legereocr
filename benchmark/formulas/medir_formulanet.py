r"""PP-FormulaNet_plus en ONNX Runtime (``legereocr.formulas.formulanet``) sobre la muestra de ``paddle_unimer.py``.

Escribe el mismo formato que ``paddle_unimer.py predecir`` (se mide con ``paddle_unimer.py medir``), más la RAM
máxima del proceso. Con el Python del repo, bajo tope:

  python -I benchmark/con_tope.py --gb 8 -- .venv\Scripts\python.exe -I -X utf8 ^
      benchmark\formulas\medir_formulanet.py --muestra m.json --modelo CARPETA_M --nombre fn_M --salida o_M.json [--cada 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def pico_mb() -> int:
    """Pico de memoria residente del proceso (Windows: PeakWorkingSetSize), en MB."""
    import ctypes
    from ctypes import wintypes

    class Contadores(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = Contadores()
    c.cb = ctypes.sizeof(c)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Contadores), wintypes.DWORD]
    ctypes.windll.psapi.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2**20)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--muestra", required=True)
    ap.add_argument("--modelo", required=True, help="carpeta con model.onnx y vocab.json")
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--pix2text", action="store_true",
                    help="medir el reconocedor actual de Legere (Pix2Text-MFR); --modelo = carpeta modelos/formulas")
    ap.add_argument("--cada", type=int, default=1)
    a = ap.parse_args()
    from legereocr.formulas.formulanet import ReconocedorFormulaNet
    m = json.loads(Path(a.muestra).read_text(encoding="utf-8"))
    m = {s: f[::a.cada] for s, f in m.items()}
    orden = [(s, f[i]) for i in range(max(len(f) for f in m.values())) for s, f in m.items() if i < len(f)]
    t0 = time.perf_counter()
    if a.pix2text:
        from legereocr.formulas.reconocedor import ReconocedorFormulas
        rec = ReconocedorFormulas(a.modelo, hilos=a.hilos)
    else:
        rec = ReconocedorFormulaNet(a.modelo, hilos=a.hilos)
    rec._cargar()
    carga = time.perf_counter() - t0
    out = {"modelo": a.nombre, "carga_s": round(carga, 2), "filas": [], "rss_mb": 0}
    for k, (sub, (ruta, gt)) in enumerate(orden):
        img = cv2.imdecode(np.fromfile(ruta, np.uint8), 1)
        if k == 0:
            rec.reconocer(img, "estirar")  # calentamiento fuera de la medición
        t = time.perf_counter()
        c0 = time.process_time()
        latex, _ = rec.reconocer(img, "estirar")
        dt = time.perf_counter() - t
        cpu = time.process_time() - c0
        out["filas"].append({"sub": sub, "archivo": Path(ruta).name, "seg": round(dt, 3), "cpu_s": round(cpu, 3), "latex": latex})
        if (k + 1) % 8 == 0 or k + 1 == len(orden):
            out["rss_mb"] = pico_mb()
            Path(a.salida).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            print(k + 1, flush=True)


main()
