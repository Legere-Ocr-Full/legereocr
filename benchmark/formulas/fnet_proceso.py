r"""Una variante de FormulaNet en SU proceso: identidad (largas) y pico de RAM (por separado).

  python -I -X utf8 benchmark\formulas\fnet_proceso.py --lado bucle|var --muestra m600.json --modelo CARPETA \
      --conjunto largas|ram128 --salida r.jsonl [--lote 8] [--hilos 4]

``largas``: las imágenes de mayor área de la muestra (las N tras las ``--primeras`` de menor área; por defecto 512).
``ram128``: 128 imágenes intercaladas (una de cada 4 en el orden por área, tomando 128 de las 512 menores+ mayores).
``bucle`` = grafo original con el Loop, una a una (LEGERE_FNET_BUCLE=1); ``var`` = grafo dividido + reconocer_lote.
Escribe una línea por bloque (reanudable) y al final una línea «resumen» con el pico del proceso (MB).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def pico_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    p = PMC(); p.cb = ctypes.sizeof(p)
    h = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(p), p.cb)
    return p.PeakWorkingSetSize / 2**20, p.PeakPagefileUsage / 2**20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lado", choices=("bucle", "var"), required=True)
    ap.add_argument("--muestra", required=True)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--conjunto", choices=("largas", "ram128"), required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--bloque", type=int, default=16)
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--primeras", type=int, default=512)
    a = ap.parse_args()
    if a.lado == "bucle":
        os.environ["LEGERE_FNET_BUCLE"] = "1"
    from legereocr.formulas.formulanet import ReconocedorFormulaNet, _preparar
    r = ReconocedorFormulaNet(a.modelo, hilos=a.hilos)
    r._cargar()
    m = json.loads(Path(a.muestra).read_text(encoding="utf-8"))
    rutas = [ruta for f in m.values() for ruta, _ in f[:150]]
    imgs = []
    for ruta in rutas:
        im = cv2.imdecode(np.fromfile(ruta, np.uint8), 1)
        p = _preparar(im, r._lado)
        imgs.append((p[1] if p else 0, ruta, im))
    imgs.sort(key=lambda t: (t[0], t[1]))
    if a.conjunto == "largas":
        sel = imgs[a.primeras:]
    else:
        sel = imgs[::max(1, len(imgs) // 128)][:128]
    salida = Path(a.salida)
    hechos = {json.loads(l)["bloque"] for l in salida.read_text().splitlines() if '"bloque"' in l} if salida.exists() else set()
    for b, ini in enumerate(range(0, len(sel), a.bloque)):
        if b in hechos:
            continue
        lote = sel[ini:ini + a.bloque]
        ims = [t[2] for t in lote]
        t0 = time.perf_counter()
        res = [r.reconocer(i)[0] for i in ims] if a.lado == "bucle" else [x[0] for x in r.reconocer_lote(ims, a.lote)]
        dt = time.perf_counter() - t0
        with salida.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(bloque=b, ids=[Path(t[1]).name for t in lote], latex=res, t=dt), ensure_ascii=False) + "\n")
    ws, pf = pico_mb()
    with salida.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(resumen=True, lado=a.lado, conjunto=a.conjunto, n=len(sel), pico_ws_mb=ws, pico_compromiso_mb=pf)) + "\n")
    print("pico", ws, pf)


if __name__ == "__main__":
    main()
