"""Entrada hostil directa al modelo: tope de pasos y de tiempo. uso: hostil.py"""
import os, sys, time
from pathlib import Path
import numpy as np, cv2
WT = Path(os.environ["WT"]); sys.path.insert(0, str(WT))
os.environ.setdefault("LEGERE_ARENA", "0")
from legereocr.tablas.tableformer import EstructuraTableFormer
import ctypes
from ctypes import wintypes
class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", ctypes.c_size_t), ("f", ctypes.c_size_t)]
def pico():
    m = _PMC(); m.cb = ctypes.sizeof(m)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(m), m.cb)
    return round(m.PeakWorkingSetSize / 2**30, 2)
tf = EstructuraTableFormer(os.environ["LEGERE_TF_MODELOS"], None)
rng = np.random.default_rng(1)
casos = {
 "blanco_200x200": np.full((200, 200, 3), 255, np.uint8),
 "negro_200x200": np.zeros((200, 200, 3), np.uint8),
 "ruido_600x800": rng.integers(0, 256, (600, 800, 3), dtype=np.uint8),
 "ruido_2000x3000": rng.integers(0, 256, (2000, 3000, 3), dtype=np.uint8),
 "uno_por_N_1x4000": rng.integers(0, 256, (1, 4000, 3), dtype=np.uint8),
 "N_por_uno_4000x1": rng.integers(0, 256, (4000, 1, 3), dtype=np.uint8),
 "uno_por_uno": np.zeros((1, 1, 3), np.uint8),
 "fino_8x6000": rng.integers(0, 256, (8, 6000, 3), dtype=np.uint8),
 "ancho_extremo_50x40000": rng.integers(0, 256, (50, 40000, 3), dtype=np.uint8),
 "tablero_1500": (np.indices((1500, 1500)).sum(0) // 6 % 2 * 255).astype(np.uint8)[..., None].repeat(3, 2),
 "rejilla_densa_1200": None,
}
g = np.full((1200, 1200, 3), 255, np.uint8)
for k in range(0, 1200, 12):
    cv2.line(g, (k, 0), (k, 1199), (0, 0, 0), 1); cv2.line(g, (0, k), (1199, k), (0, 0, 0), 1)
casos["rejilla_densa_1200"] = g
for tmax in (None, "3"):
    if tmax: os.environ["LEGERE_TF_MAX_SEGUNDOS"] = tmax
    for n, im in casos.items():
        t0 = time.perf_counter()
        try:
            rej = tf.rejilla(im)
            i = tf.ultimo
            print(f"tmax={tmax} {n:26s} filas={rej.n_filas} cols={rej.n_columnas} pasos={i['pasos']} trunc={i['truncada']!r} s={time.perf_counter()-t0:.2f} pico={pico()}GB", flush=True)
        except Exception as e:
            print(f"tmax={tmax} {n:26s} EXC {type(e).__name__}: {str(e)[:100]} s={time.perf_counter()-t0:.2f} pico={pico()}GB", flush=True)
