r"""Entrena la red pequeña de ``legereocr.casillas`` con casillas sintéticas (solo NumPy).

    .venv\Scripts\python.exe -I benchmark\casillas\entrenar.py [--paginas 900] [--cache X.npz]
Los candidatos salen del propio detector (así los negativos son los falsos positivos reales:
letras, celdas) y se etiquetan por IoU >= 0.5 con la verdad y misma forma; el resto es ``no``.
Escribe ``legereocr/recursos/casillas_mlp.npz`` (float32, ~100 KB). Semillas de entrenamiento
>= 10000; ``medir.py`` usa otras, así que no se mide sobre lo entrenado.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sintetico  # noqa: E402
from legereocr import casillas  # noqa: E402

CLASES = casillas._CLASES
DPIS = (100, 120, 150, 150, 200, 250, 300)
NIVELES = ("limpio", "medio", "medio", "fuerte")


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _una_pagina(semilla):
    rng = random.Random(semilla)
    dpi = rng.choice(DPIS)
    if rng.random() < 0.5:
        img, verdad = sintetico.pagina_texto(rng, dpi, rng.choice(NIVELES))
    else:
        img, verdad = sintetico.pagina(rng, dpi, rng.choice(NIVELES), formas=("cuadrada", "redonda"))
    gris, osc, tinta = casillas._mapas(img)
    om, tm = casillas._con_margen(osc), casillas._con_margen(tinta)
    X, Y = [], []
    for caja, forma in casillas._candidatos(gris, tinta, None):
        v = casillas._vector(om, tm, caja, forma)
        if v is None:
            continue
        y = 0
        for t in verdad:
            if t["forma"] == forma and _iou(caja, t["caja"]) >= 0.5:
                y = CLASES.index({"rellena": "relleno"}.get(t["estado"], t["estado"]))
                break
        if y == 0 and rng.random() > 0.4:          # submuestreo de negativos (sobran)
            continue
        X.append(v)
        Y.append(y)
    return X, Y


def datos(paginas: int, semilla0: int):
    from multiprocessing import Pool

    with Pool(10) as pool:
        res = pool.map(_una_pagina, [semilla0 + k for k in range(paginas)], chunksize=8)
    X = [v for r in res for v in r[0]]
    Y = [y for r in res for y in r[1]]
    return np.array(X, np.float32), np.array(Y, np.int64)


def entrenar(X, Y, oculta=64, epocas=80, lr=3e-3, semilla=0):
    rng = np.random.default_rng(semilla)
    n, d = X.shape
    k = len(CLASES)
    W1 = (rng.standard_normal((d, oculta)) * np.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros(oculta, np.float32)
    W2 = (rng.standard_normal((oculta, k)) * np.sqrt(1.0 / oculta)).astype(np.float32)
    b2 = np.zeros(k, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    peso = np.ones(k, np.float32)
    peso[0] = 0.5
    t = 0
    for ep in range(epocas):
        orden = rng.permutation(n)
        for i in range(0, n, 256):
            idx = orden[i:i + 256]
            x, y = X[idx], Y[idx]
            # aumento: ruido leve en la entrada
            x = x + rng.normal(0, 0.02, x.shape).astype(np.float32)
            h = np.maximum(0, x @ W1 + b1)
            z = h @ W2 + b2
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            g = p.copy()
            g[np.arange(len(y)), y] -= 1
            g *= peso[y][:, None] / len(y)
            gW2 = h.T @ g + 1e-4 * W2
            gb2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0
            gW1 = x.T @ gh + 1e-4 * W1
            gb1 = gh.sum(0)
            t += 1
            for j, (pp, gg) in enumerate(zip(params, (gW1, gb1, gW2, gb2))):
                m[j] = 0.9 * m[j] + 0.1 * gg
                v[j] = 0.999 * v[j] + 0.001 * gg * gg
                pp -= lr * (0.5 * (1 + np.cos(np.pi * ep / epocas))) * (m[j] / (1 - 0.9 ** t)) / \
                    (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def prob(red, X):
    h = np.maximum(0, X @ red["W1"] + red["b1"])
    z = h @ red["W2"] + red["b2"]
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paginas", type=int, default=900)
    ap.add_argument("--val", type=int, default=150)
    ap.add_argument("--cache", default="")
    ap.add_argument("--oculta", type=int, default=64)
    ap.add_argument("--epocas", type=int, default=80)
    ap.add_argument("--no-guardar", action="store_true")
    a = ap.parse_args()
    cache = Path(a.cache) if a.cache else None
    if cache and cache.is_file():
        z = np.load(cache)
        X, Y, Xv, Yv = z["X"], z["Y"], z["Xv"], z["Yv"]
    else:
        X, Y = datos(a.paginas, 10000)
        Xv, Yv = datos(a.val, 50000)
        if cache:
            np.savez_compressed(cache, X=X, Y=Y, Xv=Xv, Yv=Yv)
    print("entrenamiento", X.shape, np.bincount(Y, minlength=len(CLASES)), "validación", Xv.shape)
    red = entrenar(X, Y, a.oculta, a.epocas)
    p = prob(red, Xv)
    pred = p.argmax(1)
    print("exactitud val", float((pred == Yv).mean()))
    for k, c in enumerate(CLASES):
        s = Yv == k
        print(f"  {c:8s} n={int(s.sum()):5d} recall={float((pred[s] == k).mean()) if s.any() else 0:.3f} "
              f"precision={float((Yv[pred == k] == k).mean()) if (pred == k).any() else 0:.3f}")
    if not a.no_guardar:
        destino = Path(__file__).resolve().parents[2] / "legereocr" / "recursos" / "casillas_mlp.npz"
        np.savez_compressed(destino, **{k: v.astype(np.float32) for k, v in red.items()})
        print("guardado", destino, destino.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
