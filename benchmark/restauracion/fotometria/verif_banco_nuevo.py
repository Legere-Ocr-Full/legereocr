r"""Banco de fotometría extrema de la VERIFICACIÓN independiente: otro generador (modelo fotográfico: curva de tono, caída de
lente, sombras con forma, tinta/papel de color, ruido de sensor + JPEG), sin las recetas de ``banco_duro.py``. Semillas 95000+.
Páginas gt_001..gt_030 (el autor usó gt_033..gt_040). Salida compatible con ``medir_banco.py`` / ``puntuar.py``.
  python -I -X utf8 verif_banco_nuevo.py --salida <dir> [--paginas 12]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[3]
CORPUS = Path(os.environ.get("LEGERE_CORPUS_GT", RAIZ / "benchmark" / "fase0" / "corpus"))
SEMILLA = 95000
PAGINAS = [f"gt_{n:03d}" for n in (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29)]


def _coord(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return x / w, y / h


def sombra_mano(h, w, rng, prof):
    """Polígono suave (mano / objeto) que multiplica la luz: factor 1-prof dentro."""
    m = np.zeros((h, w), np.float32)
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    n = 7
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = rng.uniform(0.15, 0.4, n) * min(h, w)
    pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
    cv2.fillPoly(m, [pts], 1.0)
    k = int(0.06 * min(h, w)) | 1
    m = cv2.GaussianBlur(m, (k, k), 0)
    return 1.0 - prof * m


def sombra_pliegue(h, w, rng, prof):
    """Banda diagonal oscura (pliegue o lomo) con borde suave."""
    x, y = _coord(h, w)
    th = rng.uniform(0, np.pi)
    d = (x - 0.5) * np.cos(th) + (y - 0.5) * np.sin(th) - rng.uniform(-0.2, 0.2)
    return 1.0 - prof * np.exp(-(d / rng.uniform(0.04, 0.09)) ** 2)


def lente(h, w, prof):
    """Caída de luz tipo cos^4 de la lente."""
    x, y = _coord(h, w)
    r2 = ((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.5
    return 1.0 - prof * np.clip(r2, 0, 1) ** 1.5


def gradiente(h, w, rng, ext):
    x, y = _coord(h, w)
    th = rng.uniform(0, 2 * np.pi)
    d = (x - 0.5) * np.cos(th) + (y - 0.5) * np.sin(th)
    return 1.0 - ext * (d + 0.7) / 1.4


def pintar(g, papel_bgr, tinta_bgr):
    """g en [0,1] (1=papel) → imagen BGR mezclando tinta y papel en color."""
    a = (1.0 - g)[..., None]
    p = np.array(papel_bgr, np.float32)[None, None]
    t = np.array(tinta_bgr, np.float32)[None, None]
    return (p * (1 - a) + t * a) / 255.0


def sensor(img, rng, sigma, q):
    img = np.clip(img + rng.normal(0, sigma / 255.0, img.shape).astype(np.float32), 0, 1)
    u8 = (img * 255 + 0.5).astype(np.uint8)
    if q:
        u8 = cv2.imdecode(cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return u8


def curva(img, g):
    return np.clip(img, 0, 1) ** g


CONDS = ["gam_oscuro", "gam_lavado", "lente", "sombra_mano", "sombra_pliegue", "amarillo", "azul_tenue",
         "amarillo_combo", "poca_luz", "gradiente", "sombra_leve_limpia", "azul_muy_tenue"]


CONDS_DURAS = ["d_gam_extremo", "d_luz_extrema", "d_azul_rango8", "d_mano_gam", "d_amarillo_tenue_sombra"]


def degradar(g, cond, rng):
    h, w = g.shape
    blanco, negro = (250, 250, 250), (20, 20, 20)
    luz = np.ones((h, w), np.float32)
    papel, tinta, gam, sig, q = blanco, negro, 1.0, 1.5, 85
    if cond == "gam_oscuro":
        gam, sig = rng.uniform(2.6, 3.6), 3
    elif cond == "gam_lavado":
        gam, papel, tinta = rng.uniform(0.3, 0.45), (250, 250, 250), (110, 110, 110)
    elif cond == "lente":
        luz = lente(h, w, rng.uniform(0.7, 0.92)); gam = 1.4
    elif cond == "sombra_mano":
        luz = sombra_mano(h, w, rng, rng.uniform(0.55, 0.8)); gam = 1.3
    elif cond == "sombra_pliegue":
        luz = sombra_pliegue(h, w, rng, rng.uniform(0.5, 0.75))
    elif cond == "amarillo":
        papel, tinta = (150, 215, 235), (60, 90, 110)
    elif cond == "azul_tenue":
        papel, tinta = (245, 245, 245), (235 - int(rng.integers(55, 80)), 175, 130 + int(rng.integers(0, 20)))
        tinta = (min(255, tinta[0] + 150), tinta[1] + 20, tinta[2] + 20)
    elif cond == "azul_muy_tenue":
        papel, tinta = (245, 245, 245), (245, 215, 200)
    elif cond == "amarillo_combo":
        papel, tinta, gam, sig, q = (140, 200, 225), (110, 140, 160), 1.8, 4, 40
        luz = gradiente(h, w, rng, 0.4)
    elif cond == "poca_luz":
        luz = np.full((h, w), rng.uniform(0.12, 0.2), np.float32); sig, q = 8, 55
    elif cond == "gradiente":
        luz = gradiente(h, w, rng, rng.uniform(0.55, 0.8)); gam = 1.6
    elif cond == "sombra_leve_limpia":
        luz = gradiente(h, w, rng, 0.12)
    elif cond == "d_gam_extremo":
        gam, sig = rng.uniform(5.0, 6.5), 2
    elif cond == "d_luz_extrema":
        luz = np.full((h, w), rng.uniform(0.04, 0.07), np.float32); sig, q = 2.5, 70
    elif cond == "d_azul_rango8":
        papel, tinta = (245, 245, 245), (240, 236, 232)
    elif cond == "d_mano_gam":
        luz = sombra_mano(h, w, rng, 0.85); gam = 2.2
    elif cond == "d_amarillo_tenue_sombra":
        papel, tinta, sig, q = (150, 215, 235), (140, 200, 218), 3, 60
        luz = sombra_pliegue(h, w, rng, 0.6)
    img = pintar(g, papel, tinta) * luz[..., None]
    img = curva(img, gam)
    return sensor(img.astype(np.float32), rng, sig, q)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--paginas", type=int, default=12)
    ap.add_argument("--duras", action="store_true", help="condiciones DURAS (donde el defecto ya falla)")
    a = ap.parse_args()
    man = {i["id"]: i for i in json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))["items"]}
    banco = []
    for ip, pid in enumerate(PAGINAS[: a.paginas]):
        g = cv2.imdecode(np.fromfile(str(CORPUS / man[pid]["variantes"]["limpia"]["archivo"]), np.uint8),
                         cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        for ic, cond in enumerate(CONDS_DURAS if a.duras else CONDS):
            rng = np.random.default_rng(SEMILLA + ip * 100 + ic)
            out = degradar(g, cond, rng)
            d = a.salida / cond
            d.mkdir(parents=True, exist_ok=True)
            ruta = d / f"{pid}.png"
            cv2.imencode(".png", out)[1].tofile(str(ruta))
            banco.append({"id": f"{pid}__{cond}", "cond": cond, "base": pid, "img": str(ruta), "gt": str(CORPUS / man[pid]["gt"])})
    (a.salida / "banco.json").write_text(json.dumps(banco), encoding="utf-8")
    print(len(banco), "imágenes")


if __name__ == "__main__":
    main()
