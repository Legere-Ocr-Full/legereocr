r"""Banco extremo de fotometría: páginas sintéticas con verdad, degradadas en contraste, sombra y poca luz.

Parte de las páginas SINTÉTICAS (PIL) del corpus fase 0 (``gt_029``..``gt_040``, limpias) y genera, por condición,
``<salida>/<cond>/<id>.png`` + ``<salida>/banco.json`` (lista ``{id, cond, img, gt}``). Determinista (semilla por página+condición).

Modelo de degradación: se parte de la página en [0,1] (1 = papel, 0 = tinta) y
  I = campo_luz(x,y) * (T + (P - T) * pagina_desenfocada) -> x0.6 -> + ruido de sensor -> JPEG q70,   P = papel, T = tinta.
Condiciones (nombre -> P, T, sombra):
  cNNN   contraste: P=240 y tinta T=NNN (225..30)
  oscNN  página oscura: P=NN*, T bajo
  gNN    gradiente de luz lineal con profundidad NN % (P=240, T=30)
  mNN    manchas de sombra (gaussianas) con profundidad NN %
  llNN   poca luz: ganancia NN % + ruido de sensor
  xN     combinaciones
Uso: .venv\Scripts\python.exe -I benchmark\restauracion\fotometria\banco.py --salida <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[3]
CORPUS = Path(__import__("os").environ.get("LEGERE_CORPUS_GT", RAIZ / "benchmark" / "fase0" / "corpus"))   # gitignorado: en un worktree, apuntar al del repo principal
IDS = [f"gt_{n:03d}" for n in range(29, 41)]


# realismo de foto de celular: desenfoque de la tinta, ~180 dpi, ruido de sensor y JPEG
DESENFOQUE = 1.3
ESCALA = 0.6
CALIDAD_JPEG = 70


def campo_gradiente(alto, ancho, prof, rng):
    ang = rng.uniform(0, 2 * np.pi)
    y, x = np.mgrid[0:alto, 0:ancho].astype(np.float32)
    t = (x / ancho - 0.5) * np.cos(ang) + (y / alto - 0.5) * np.sin(ang)
    t = (t - t.min()) / (t.max() - t.min())
    return 1.0 - prof * t


def campo_manchas(alto, ancho, prof, rng, n=4):
    chico_h, chico_w = alto // 8, ancho // 8
    y, x = np.mgrid[0:chico_h, 0:chico_w].astype(np.float32)
    campo = np.ones((chico_h, chico_w), np.float32)
    for _ in range(n):
        cx, cy = rng.uniform(0, chico_w), rng.uniform(0, chico_h)
        sx, sy = rng.uniform(0.08, 0.2) * chico_w, rng.uniform(0.08, 0.2) * chico_h
        campo *= 1.0 - prof * np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2) / 2)
    return cv2.resize(campo, (ancho, alto), interpolation=cv2.INTER_LINEAR)


def degradar(pagina01, cond, rng):
    """pagina01: float32 [0,1] (1 = papel). Devuelve gris uint8."""
    alto, ancho = pagina01.shape
    P, T, campo, gan, sig, flash = 240.0, 30.0, None, 1.0, 3.0, 0.0
    if cond.startswith("c"):
        T = float(cond[1:])
    elif cond.startswith("osc"):
        P, T = {"osc1": (120.0, 20.0), "osc2": (80.0, 15.0)}[cond]
    elif cond.startswith("g"):
        campo = campo_gradiente(alto, ancho, int(cond[1:]) / 100, rng)
    elif cond.startswith("m"):
        campo = campo_manchas(alto, ancho, int(cond[1:]) / 100, rng)
    elif cond.startswith("ll"):
        gan, sig = int(cond[2:]) / 100, {50: 6.0, 30: 10.0, 18: 14.0}[int(cond[2:])]
    elif cond == "x1":
        T, campo = 150.0, campo_gradiente(alto, ancho, 0.5, rng)
    elif cond == "x2":
        T, campo, sig = 110.0, campo_manchas(alto, ancho, 0.5, rng), 5.0
    elif cond == "x3":
        gan, sig, campo = 0.35, 9.0, campo_gradiente(alto, ancho, 0.5, rng)
    elif cond == "x4":
        P, T, campo = 250.0, 205.0, campo_manchas(alto, ancho, 0.3, rng)
    elif cond == "x5":          # tinta tenue (190/245) + gradiente de luz 40 %: el aplanado del fondo recortaba la tinta
        P, T, campo = 245.0, 190.0, campo_gradiente(alto, ancho, 0.4, rng)
    elif cond == "x6":          # tinta tenue (170/240) + manchas de sombra 50 %
        T, campo = 170.0, campo_manchas(alto, ancho, 0.5, rng)
    elif cond == "zo":          # zonas oscuras parciales: dos manchas profundas (85 %) sobre tinta normal
        campo = campo_manchas(alto, ancho, 0.85, rng, n=2)
    elif cond == "neg":         # foto casi negra: ganancia 10 %, papel ~24 y tinta ~3
        gan, sig = 0.10, 3.0
    elif cond == "quem":        # quemada: sobreexposición x1.7 con tinta media; el papel satura y la tinta sube
        P, T, gan = 250.0, 110.0, 1.7
    elif cond == "flash":       # reflejo de flash: mancha brillante que satura una zona y deja el resto
        T, flash = 60.0, 230.0
    else:
        raise ValueError(cond)
    pagina01 = cv2.GaussianBlur(pagina01, (0, 0), DESENFOQUE)
    I = T + (P - T) * pagina01
    if campo is not None:
        I = I * campo
    I = cv2.resize(I * gan, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
    if flash:
        h2, w2 = I.shape
        y, x = np.mgrid[0:h2, 0:w2].astype(np.float32)
        cx, cy = rng.uniform(0.25, 0.75) * w2, rng.uniform(0.25, 0.75) * h2
        I = I + flash * np.exp(-(((x - cx) / (0.22 * w2)) ** 2 + ((y - cy) / (0.18 * h2)) ** 2))
    I = I + rng.normal(0, sig, I.shape).astype(np.float32)
    _, jpg = cv2.imencode(".jpg", np.clip(I, 0, 255).round().astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPEG])
    return cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE)


EXTRAS = ["zo", "neg", "quem", "flash", "x5", "x6"]
CONDICIONES = (["c225", "c205", "c180", "c150", "c110", "c60", "c30", "osc1", "osc2"]
               + [f"g{n}" for n in (30, 50, 70)] + [f"m{n}" for n in (30, 50, 70)]
               + [f"ll{n}" for n in (50, 30, 18)] + ["x1", "x2", "x3", "x4"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--conds", default="", help="lista separada por comas (por defecto las 22 del banco; ``extras`` = las 4 nuevas)")
    ap.add_argument("--paginas", type=int, default=12, help="cuántas de las páginas gt_029.. usar")
    ap.add_argument("--nombre", default="banco.json")
    a = ap.parse_args()
    conds = (EXTRAS if a.conds == "extras" else a.conds.split(",")) if a.conds else CONDICIONES
    man = {i["id"]: i for i in json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))["items"]}
    banco = []
    for pid in IDS[: a.paginas]:
        gris = cv2.imdecode(np.fromfile(str(CORPUS / man[pid]["variantes"]["limpia"]["archivo"]), np.uint8),
                            cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        for cond in conds:
            rng = np.random.default_rng(zlib.crc32(f"{pid}{cond}".encode()))
            out = degradar(gris, cond, rng)
            d = a.salida / cond
            d.mkdir(parents=True, exist_ok=True)
            ruta = d / f"{pid}.png"
            cv2.imencode(".png", out)[1].tofile(str(ruta))
            banco.append({"id": f"{pid}__{cond}", "cond": cond, "base": pid, "img": str(ruta),
                          "gt": str(CORPUS / man[pid]["gt"])})
    (a.salida / a.nombre).write_text(json.dumps(banco), encoding="utf-8")
    print(len(banco), "imágenes")


if __name__ == "__main__":
    main()
