r"""Paneles a la vista de la verificacion JPEG: original | desbloqueada | pagina corregida con las cajas leidas (encendido).
Elige las paginas por la PEOR diferencia (las que mas empeoran), las que inventan mas renglones y las que mas mejoran.

Uso: python -I -X utf8 paneles_jpeg_verif.py --banco b.json --off a.jsonl --on b.jsonl --salida <dir> [--n 15]
Variables: LEGERE_MODELOS. Imprime por pagina: CER antes/despues y renglones inventados antes/despues.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_PAQUETE") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
os.environ["LEGERE_JPEG"] = "1"
import cv2  # noqa: E402
import metricas  # noqa: E402
import numpy as np  # noqa: E402
from inventados_jpeg import cargar, inventados  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--on", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--n", type=int, default=15)
    a = ap.parse_args()
    banco = {i["id"]: i for i in json.loads(a.banco.read_text(encoding="utf-8"))}
    off, on = cargar(a.off), cargar(a.on)
    filas = []
    for k, it in banco.items():
        if k not in off or k not in on or off[k].get("texto_todo") == on[k].get("texto_todo"):
            continue
        gt = Path(it["gt"]).read_text(encoding="utf-8-sig")
        g = metricas.normalizar(gt)
        d0 = Levenshtein.distance(g, metricas.normalizar(off[k]["texto_todo"])) / max(len(g), 1)
        d1 = Levenshtein.distance(g, metricas.normalizar(on[k]["texto_todo"])) / max(len(g), 1)
        filas.append((d1 - d0, k, d0, d1, inventados(off[k]["texto"], gt), inventados(on[k]["texto"], gt)))
    filas.sort()
    peor = filas[::-1][:5]
    mas_inv = sorted(filas, key=lambda f: f[5] - f[4])[::-1][:3]
    mejor = filas[: max(a.n - 8, 4)]
    medio = filas[len(filas) // 2 - 1: len(filas) // 2 + 2]
    elegidas, vistos = [], set()
    for f in peor + mas_inv + medio + mejor:
        if f[1] not in vistos:
            vistos.add(f[1])
            elegidas.append(f)
    from legereocr import Legere
    from legereocr.ingesta import iterar_paginas
    from legereocr.pre import jpeg
    leg = Legere(perfil="auto", modelos_dir=os.environ.get("LEGERE_MODELOS"))
    a.salida.mkdir(parents=True, exist_ok=True)
    for dl, k, d0, d1, i0, i1 in elegidas:
        it = banco[k]
        c = next(iter(iterar_paginas(it["img"])))
        orig = c.cargar_imagen()
        des, info = jpeg.aplicar(orig)
        pag, corr = leg._procesar_pagina(next(iter(iterar_paginas(it["img"]))), devolver_imagen=True)
        vis = corr.copy() if corr.ndim == 3 else cv2.cvtColor(corr, cv2.COLOR_GRAY2BGR)
        for ln in pag.lineas:
            x0, y0, x1, y1 = (int(v) for v in ln.caja)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 2)
        def tres(x):
            return cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) if x.ndim == 2 else x
        h = 900
        def crop(x):
            x = tres(x)
            esc = h / x.shape[0]
            return cv2.resize(x, (int(x.shape[1] * esc), h), interpolation=cv2.INTER_AREA)
        panel = np.hstack([crop(orig), crop(des), crop(vis)])
        if panel.shape[1] > 3000:
            panel = cv2.resize(panel, (3000, int(panel.shape[0] * 3000 / panel.shape[1])), interpolation=cv2.INTER_AREA)
        nombre = f"{k}__{d0:.3f}-{d1:.3f}__inv{i0}-{i1}__b{info.get('blocosidad')}.png"
        cv2.imencode(".png", panel)[1].tofile(str(a.salida / nombre))
        print(f"{k}: CER {d0:.3f} -> {d1:.3f}  inventados {i0} -> {i1}  blocosidad {info.get('blocosidad')}", flush=True)


if __name__ == "__main__":
    main()
