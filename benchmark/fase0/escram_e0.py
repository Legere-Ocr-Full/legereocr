"""E0 de la RAM de la escalada: descompone el pico del detector grande (det_server) en pasos.

Uso: escram_e0.py IMAGEN LADO [--alto N] [--reps N] [--tracemalloc] [--sin-inferir] [--opciones K=V,...]
Un proceso por medida (el pico del working set es acumulativo). Recorta de IMAGEN un bloque LADO x ALTO (ALTO=LADO
por defecto) a resolucion nativa, crea la sesion de det_server (arena OFF, como en la escalada) y la corre sin reducir
(limite = lado mayor). Escribe una linea JSON con RSS actual y pico del working set tras cada paso.
Env: LEGERE_MODELOS.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ["LEGERE_ARENA"] = "0"


class _C(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("pf", ctypes.c_ulong), ("pico", ctypes.c_size_t), ("act", ctypes.c_size_t),
                ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                ("privada", ctypes.c_size_t), ("pico_privada", ctypes.c_size_t)]


def mem() -> dict:
    c = _C()
    c.cb = ctypes.sizeof(_C)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_C), ctypes.c_ulong]
    ctypes.windll.psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return {"ws": c.act // 2**20, "ws_pico": c.pico // 2**20, "priv": c.privada // 2**20, "priv_pico": c.pico_privada // 2**20}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("imagen")
    ap.add_argument("lado", type=int)
    ap.add_argument("--alto", type=int, default=0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--tracemalloc", action="store_true")
    ap.add_argument("--sin-inferir", action="store_true")
    ap.add_argument("--prepack-off", action="store_true")
    a = ap.parse_args()
    import cv2
    import numpy as np
    out = {"lado": a.lado, "alto": a.alto or a.lado}
    out["inicio"] = mem()
    from legereocr.motores.deteccion import Detector
    from legereocr.motores.descarga import ruta_modelo
    from legereocr.perfiles import resolver_perfil
    perfil = replace(resolver_perfil("maximo", None), det_modelo="det_server", det_int8=None,
                     det_limite_lado=max(a.lado, a.alto), tiling=False, det_dpi_min=0)
    img = cv2.imdecode(np.fromfile(a.imagen, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    alto = a.alto or a.lado
    y0, x0 = max(0, (h - alto) // 2), max(0, (w - a.lado) // 2)
    bloque = np.ascontiguousarray(img[y0:y0 + alto, x0:x0 + a.lado])
    if bloque.shape[0] < alto or bloque.shape[1] < a.lado:     # imagen menor que el bloque: se rellena de blanco
        z = np.full((alto, a.lado, 3), 255, np.uint8)
        z[:bloque.shape[0], :bloque.shape[1]] = bloque
        bloque = z
    del img
    out["imagen_cargada"] = mem()
    det = Detector(ruta_modelo("det_server", os.environ.get("LEGERE_MODELOS")), perfil)
    if a.prepack_off:
        import legereocr.motores.sesiones as ses
        orig = ses._opciones

        def _o(*args, **kw):
            o = orig(*args, **kw)
            o.add_session_config_entry("session.disable_prepacking", "1")
            return o
        ses._opciones = _o
    det._asegurar_sesion()
    out["sesion"] = mem()
    if not a.sin_inferir:
        if a.tracemalloc:
            import tracemalloc
            tracemalloc.start()
        ts = []
        for i in range(a.reps):
            t = time.perf_counter()
            cajas = det.detectar(bloque, limite_lado=max(a.lado, a.alto))
            ts.append(round(time.perf_counter() - t, 2))
            out[f"infer{i + 1}"] = mem()
        out["seg"] = ts
        out["cajas"] = len(cajas)
        if a.tracemalloc:
            actual, pico = tracemalloc.get_traced_memory()
            out["tracemalloc_pico_mb"] = round(pico / 2**20, 1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
