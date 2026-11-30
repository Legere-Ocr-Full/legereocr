r"""Paso 1 (causal): degradaciones de UN solo tipo sobre las 43 bases limpias + etiquetas de qué efectos
dispararon en cada página «fuerte» real.

Corre en el venv aparte (necesita augraphy 8.2.6, que NO es dependencia del producto):
  <venv-rest>\Scripts\python.exe benchmark\restauracion\degradar_por_tipo.py --salida <tmp>\rest_tipos

Parte A: regenera cada «fuerte» con su semilla, anota qué efectos cambiaron la imagen (p-gated) y verifica
que el resultado sea idéntico al archivo del corpus (si no, la etiqueta no vale).
Parte B: cada efecto del pipeline fuerte SOLO (p=1) + tipos que el corpus no trae (desenfoque, baja
resolución, JPEG extremo, ruido gaussiano). Salida en gris, como el corpus.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
DIR_CORPUS = RAIZ / "benchmark" / "fase0" / "corpus"


def leer(r):
    return cv2.imdecode(np.fromfile(str(r), np.uint8), cv2.IMREAD_COLOR)


def guardar(r, im):
    r.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", im)[1].tofile(str(r))


def gris(im):
    if im.dtype != np.uint8:
        im = np.clip(im, 0, 255).astype(np.uint8)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im


def aplicar(imagen, espec, semilla):
    import augraphy
    random.seed(semilla); np.random.seed(semilla)
    sal, disparos = imagen, []
    for clase, params in espec:
        res = getattr(augraphy, clase)(**params)(sal)
        if isinstance(res, tuple):
            res = res[0]
        cambio = res is not None
        disparos.append((clase, cambio))
        if cambio:
            sal = res
    return gris(sal), disparos


def tipos(espec_fuerte):
    t = {}
    nombres = {"InkBleed": "tinta_corrida", "LowInkRandomLines": "lineas_tinta", "Folding": "pliegue",
               "Geometric": "giro", "ShadowCast": "sombra", "LightingGradient": "gradiente_luz",
               "BadPhotoCopy": "fotocopia", "NoiseTexturize": "textura_ruido", "Brightness": "brillo",
               "Jpeg": "jpeg"}
    for clase, params in espec_fuerte:
        p = dict(params)
        if "p" in p:
            p["p"] = 1.0
        t[nombres[clase]] = [(clase, p)]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--solo-etiquetas", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
    man = json.loads((DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
    espec = [(d["clase"], d["params"]) for d in man["pipelines_degradacion"]["fuerte"]]
    etiquetas = {}
    for it in man["items"]:
        base = leer(DIR_CORPUS / it["variantes"]["limpia"]["archivo"])
        sem = it["variantes"]["fuerte"]["semilla_efecto"]
        reg, disp = aplicar(base, espec, sem)
        real = cv2.imdecode(np.fromfile(str(DIR_CORPUS / it["variantes"]["fuerte"]["archivo"]), np.uint8), 0)
        igual = reg.shape == real.shape and int(np.abs(reg.astype(int) - real.astype(int)).max()) == 0
        etiquetas[it["id"]] = {"disparos": {c: b for c, b in disp}, "reproduce": bool(igual)}
        print(it["id"], "reproduce" if igual else "NO REPRODUCE", [c for c, b in disp if b], flush=True)
    (a.salida).mkdir(parents=True, exist_ok=True)
    (a.salida / "etiquetas_fuerte.json").write_text(json.dumps(etiquetas), encoding="utf-8")
    if a.solo_etiquetas:
        return
    tp = tipos(espec)
    for it in man["items"]:
        base = leer(DIR_CORPUS / it["variantes"]["limpia"]["archivo"])
        for nombre, esp in tp.items():
            sem = zlib.crc32(f"{it['id']}|{nombre}".encode()) & 0x7FFFFFFF
            im, _ = aplicar(base, esp, sem)
            guardar(a.salida / f"{it['id']}__{nombre}.png", im)
        g = gris(base)
        rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
        guardar(a.salida / f"{it['id']}__desenfoque.png", cv2.GaussianBlur(g, (0, 0), 2.2))
        guardar(a.salida / f"{it['id']}__baja_res.png", cv2.resize(g, None, fx=0.34, fy=0.34, interpolation=cv2.INTER_AREA))
        guardar(a.salida / f"{it['id']}__jpeg_extremo.png",
                cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 12])[1], 0))
        ruido = g.astype(np.float32) + rng.normal(0, 28, g.shape).astype(np.float32)
        guardar(a.salida / f"{it['id']}__ruido_gauss.png", np.clip(ruido, 0, 255).astype(np.uint8))
        print(it["id"], "tipos listos", flush=True)


if __name__ == "__main__":
    main()
