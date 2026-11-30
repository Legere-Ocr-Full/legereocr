r"""Control de falsos positivos del rescate: páginas SIN texto (papel + ruido/mancha/JPEG) y páginas con muy poco texto.

Genera las imágenes en ``--salida`` y lee cada una con el rescate encendido y apagado; imprime nº de caracteres leídos y
segundos. Una página vacía debe leer 0 caracteres con ambos. Uso:
  python -I -X utf8 paginas_vacias.py --salida <tmp>/x/blancas
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))


def generar(salida: Path) -> list[Path]:
    salida.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(50900)
    rutas = []
    casos = {"papel_s1": (235, 1.2, 92, None), "papel_s3": (235, 3.0, 70, None), "gris_s2": (200, 2.0, 80, None),
             "sombra": (235, 2.0, 85, "grad"), "mancha": (230, 1.5, 85, "mancha"), "oscuro": (60, 2.0, 80, None),
             "casi_negro": (24, 1.5, 85, None)}
    for nombre, (papel, sig, q, campo) in casos.items():
        img = np.full((1980, 1530), float(papel), np.float32)
        if campo == "grad":
            img *= np.linspace(1.0, 0.45, 1530)[None, :]
        elif campo == "mancha":
            y, x = np.mgrid[0:1980, 0:1530]
            img *= 1 - 0.5 * np.exp(-(((x - 700) / 300) ** 2 + ((y - 900) / 400) ** 2))
        img = cv2.resize(img, None, fx=0.6, fy=0.6) + rng.normal(0, sig, (1188, 918)).astype(np.float32)
        u8 = np.clip(img, 0, 255).round().astype(np.uint8)
        ok, jpg = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, q])
        ruta = salida / f"{nombre}.png"
        cv2.imencode(".png", cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE))[1].tofile(str(ruta))
        rutas.append(ruta)
    return rutas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    rutas = generar(a.salida)
    from legereocr import Legere
    legere = Legere(perfil="auto", modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    print(f"{'caso':12s} {'chars_sin':>9s} {'chars_con':>9s} {'s_sin':>6s} {'s_con':>6s} receta")
    for r in rutas:
        fila = []
        for val in ("0", "1"):
            os.environ["LEGERE_FOTOMETRIA_RESCATE"] = val
            t = time.perf_counter()
            p = legere.analizar(r).paginas[0]
            fila.append((sum(len(l.texto) for l in p.lineas), time.perf_counter() - t, p.diagnostico.get("rescate_receta")))
        print(f"{r.stem:12s} {fila[0][0]:9d} {fila[1][0]:9d} {fila[0][1]:6.1f} {fila[1][1]:6.1f} {fila[1][2]}", flush=True)


if __name__ == "__main__":
    main()
