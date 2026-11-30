"""G4: corre el LectorModelo del paquete (PP-Chart2Table, ORT, 4 bits) sobre un banco y guarda texto, probabilidad
por carácter, segundos por fase, fichas y motivo de corte. Se reanuda (id ya hecho = se salta).

    python -I benchmark/graficos/g4_correr.py --modelos CARPETA_graficos_c2t --banco CARPETA \
        --salida cache/g4_x.json [--ids ids.txt | --tipos a,b | --cada 1] [--n 1000000]

Se corre con el python del repo, bajo ``benchmark/con_tope.py --gb 8``. Además de los segundos, guarda el pico de
memoria residente del proceso (``ws_pico_mb``) tras cada gráfico.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from ctypes import wintypes
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def ws_pico_mb() -> float:
    """Pico del conjunto de trabajo del proceso en MB (Windows; 0 si no se puede leer)."""
    try:
        class _C(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = _C()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_C), wintypes.DWORD]
        ctypes.windll.psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize / 2 ** 20, 0)
    except Exception:  # noqa: BLE001
        return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", required=True)
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--tipos", default=None)
    ap.add_argument("--cada", type=int, default=1)
    ap.add_argument("--n", type=int, default=10 ** 6)
    ap.add_argument("--hilos", type=int, default=8)
    a = ap.parse_args()
    import cv2
    import numpy as np

    from legereocr.graficos.chart2table import LectorModelo

    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))
    if a.ids:
        quiero = set(Path(a.ids).read_text(encoding="utf8").split())
        sel = [e for e in banco if e["id"] in quiero]
    else:
        sel = [e for i, e in enumerate(banco) if i % a.cada == 0]
        if a.tipos:
            sel = [e for e in sel if e["tipo"] in a.tipos.split(",")]
    sel = sel[: a.n]
    sal = Path(a.salida)
    sal.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(sal.read_text(encoding="utf8")) if sal.exists() else {}
    t0 = time.perf_counter()
    lector = LectorModelo(a.modelos, hilos=a.hilos)
    print("carga", round(time.perf_counter() - t0, 1), "s", flush=True)
    for k, e in enumerate(sel):
        if e["id"] in out:
            continue
        img = cv2.imdecode(np.fromfile(str(Path(a.banco) / e["archivo"]), np.uint8), cv2.IMREAD_COLOR)
        g = lector.generar(img)
        out[e["id"]] = {"texto": g.texto, "pc": [round(p, 3) for p in g.prob_caracter],
                        "segundos": round(g.segundos, 2), "s_vision": round(g.s_vision, 2),
                        "s_prefill": round(g.s_prefill, 2), "s_dec": round(g.s_dec, 2), "fichas": g.fichas,
                        "motivo": g.motivo, "ws_pico_mb": ws_pico_mb()}
        if k % 5 == 0 or k == len(sel) - 1:
            sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
        print(k, e["id"], out[e["id"]]["segundos"], g.fichas, g.motivo, out[e["id"]]["ws_pico_mb"], flush=True)
    sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
