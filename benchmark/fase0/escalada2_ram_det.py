"""Pico de RAM del detector grande (det_server) segun el lado de la tesela. Un proceso por lado.

Uso: escalada2_ram_det.py LADO [REPETICIONES]    Env: LEGERE_MODELOS.
Corre el detector sobre una imagen sintetica de texto (ruido + barras) de LADO x LADO y escribe una linea JSON con el
pico del working set (Windows) antes y despues de la sesion y de la inferencia. La RAM de un detector con tiling es la
de UNA tesela (las teselas se hacen en serie): este numero es el piso/techo de la escalada por pagina.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ["LEGERE_ARENA"] = "0"


def wset():
    class C(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("pf", ctypes.c_ulong), ("pico", ctypes.c_size_t), ("act", ctypes.c_size_t),
                    ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                    ("e", ctypes.c_size_t), ("f", ctypes.c_size_t)]
    c = C()
    c.cb = ctypes.sizeof(C)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(C), ctypes.c_ulong]
    ctypes.windll.psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.pico // 2**20, c.act // 2**20


def main() -> None:
    import numpy as np
    from legereocr.motores.deteccion import Detector
    from legereocr.motores.descarga import ruta_modelo
    from legereocr.perfiles import resolver_perfil
    lado = int(sys.argv[1])
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    from dataclasses import replace
    perfil = replace(resolver_perfil("maximo", None), det_modelo="det_server", det_int8=None, det_limite_lado=lado, tiling=False)
    det = Detector(ruta_modelo("det_server", os.environ.get("LEGERE_MODELOS")), perfil)
    rng = np.random.default_rng(1)
    img = np.full((lado, lado, 3), 255, np.uint8)
    for y in range(40, lado - 40, 60):
        img[y:y + 24, 40:lado - 40] = rng.integers(0, 120, (24, lado - 80, 1), dtype=np.uint8)
    p0 = wset()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        det.detectar(img, limite_lado=lado)
        ts.append(round(time.perf_counter() - t, 2))
    print(json.dumps({"lado": lado, "wset_pico_inicio_mb": p0[0], "wset_pico_final_mb": wset()[0], "seg": ts}))


if __name__ == "__main__":
    main()
