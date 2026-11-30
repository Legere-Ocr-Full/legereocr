import sys, time, json, math, random, glob, os
import cv2, numpy as np
from legereocr import gris_bgr as G, pre
from legereocr.ingesta import iterar_paginas
cv2.setNumThreads(int(os.environ.get("HILOS", "2")))
RAIZ = sys.argv[1]; N = int(sys.argv[2])
fs = sorted(glob.glob(RAIZ + "/imagenes/gt_*__fuerte.png"))[:N] + sorted(glob.glob(RAIZ + "/imagenes/gt_*__leve.png"))[:N]
ARMS = {"off": (False, False), "v1": (True, False), "v2": (True, True)}
def corrida(arm):
    G._ACTIVO, G._CACHE = ARMS[arm]; G._CONOCIDAS.clear()
    out = []
    for f in fs:
        c0 = time.thread_time(); t0 = time.perf_counter()
        for p in iterar_paginas(f):
            img = p.imagen
            d = pre.diagnosticar(img, exif_camara=getattr(p, "exif_camara", False))
            cor, _ = pre.corregir(img, d)
        out.append((time.thread_time() - c0, time.perf_counter() - t0))
    return out
orden = sys.argv[3].split(",")
corrida("off")  # calentamiento
res = {}
for a in orden:
    res.setdefault(a, []).append(corrida(a)); print(a, round(sum(x[1] for x in res[a][-1]), 2), round(sum(x[0] for x in res[a][-1]), 2), flush=True)
def razon(a, b, k):
    ra = np.mean([np.array(r)[:, k] for r in res[a]], 0); rb = np.mean([np.array(r)[:, k] for r in res[b]], 0)
    r = np.log(rb / ra); rnd = random.Random(1)
    bs = sorted(np.mean([rnd.choice(list(r)) for _ in r]) for _ in range(4000))
    return round(math.exp(r.mean()), 3), round(math.exp(bs[100]), 3), round(math.exp(bs[3900]), 3)
for b in ("v1", "v2"):
    if b in res: print(b, "vs off  CPU", razon("off", b, 0), "reloj", razon("off", b, 1))
if "v1" in res and "v2" in res: print("v2 vs v1 CPU", razon("v1", "v2", 0), "reloj", razon("v1", "v2", 1))
