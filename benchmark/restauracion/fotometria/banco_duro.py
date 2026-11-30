r"""Banco DURO de fotometría: cada degradación llevada a escalones hasta el límite en que una persona con niveles/curvas
todavía rescata la página. Semillas 50000+ (independientes de ``banco.py``, que usa crc32 del nombre).

Modelo (igual que ``banco.py``): I = campo(x,y) * (T + (P - T) * pagina_desenfocada) * ganancia -> x0.6 -> ruido -> JPEG.
P (papel) y T (tinta) son tripletas BGR (gris si los tres canales son iguales). Familias y escalones:

  rN   contraste: rango papel-tinta N niveles (24, 14, 8, 5, 3), papel 235, ruido 1.2, JPEG 92
  vN   viñeteo radial: profundidad N % en la esquina (50, 70, 85, 93), tinta 30, papel 240
  sN   subexposición: ganancia N % (25, 14, 8), tinta 30/papel 240 antes de la ganancia, ruido 1.5
  eN   sobreexposición con recorte: ganancia N/100 (140, 160, 180, 190) sobre tinta 70/papel 250 (el trazo fino llega a ~124 y se pierde con ganancia >= 2.0)
  kXX  papel de color: am (amarillo), az (azul), rj (rojo), iso (verde con tinta naranja de igual luminosidad)
  dN   desenfoque sigma N/10 (20, 25, 30) con rango papel-tinta 40
  jQ   JPEG calidad Q (15, 8, 4) con rango 60
  xa..xe combinaciones

Uso: python -I benchmark\restauracion\fotometria\banco_duro.py --salida <dir> [--paginas 6] [--conds r5,v85]
Salida: ``<dir>/<cond>/<id>.png`` y ``<dir>/banco.json`` (lista {id, cond, familia, nivel, base, img, gt}).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[3]
CORPUS = Path(__import__("os").environ.get("LEGERE_CORPUS_GT", RAIZ / "benchmark" / "fase0" / "corpus"))   # gitignorado: en un worktree, apuntar al repo principal
IDS = [f"gt_{n:03d}" for n in range(33, 41)]
SEMILLA = 50000
DESENFOQUE = 1.3
ESCALA = 0.6

# (papel BGR, tinta BGR) del papel de color
COLORES = {
    "kam": ((110, 225, 245), (40, 120, 150)),
    "kaz": ((245, 200, 140), (100, 40, 20)),
    "krj": ((90, 90, 230), (15, 15, 60)),
    "kiso": ((130, 200, 130), (30, 151, 230)),        # luminosidad 161 en ambos: el gris casi no ve la tinta
}


def campo_viñeta(alto, ancho, prof):
    y, x = np.mgrid[0:alto, 0:ancho].astype(np.float32)
    r = np.sqrt(((x - ancho / 2) / (ancho / 2)) ** 2 + ((y - alto / 2) / (alto / 2)) ** 2) / np.sqrt(2.0)
    return 1.0 - prof * np.clip(r, 0, 1) ** 2.2


def campo_gradiente(alto, ancho, prof, rng):
    ang = rng.uniform(0, 2 * np.pi)
    y, x = np.mgrid[0:alto, 0:ancho].astype(np.float32)
    t = (x / ancho - 0.5) * np.cos(ang) + (y / alto - 0.5) * np.sin(ang)
    t = (t - t.min()) / (t.max() - t.min())
    return 1.0 - prof * t


def campo_manchas(alto, ancho, prof, rng, n=4):
    ch, cw = alto // 8, ancho // 8
    y, x = np.mgrid[0:ch, 0:cw].astype(np.float32)
    campo = np.ones((ch, cw), np.float32)
    for _ in range(n):
        cx, cy = rng.uniform(0, cw), rng.uniform(0, ch)
        sx, sy = rng.uniform(0.08, 0.2) * cw, rng.uniform(0.08, 0.2) * ch
        campo *= 1.0 - prof * np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2) / 2)
    return cv2.resize(campo, (ancho, alto), interpolation=cv2.INTER_LINEAR)


def parametros(cond, alto, ancho, rng):
    """Devuelve dict(P, T, campo, gan, sig, blur, q)."""
    p = dict(P=(235.0,) * 3, T=(30.0,) * 3, campo=None, gan=1.0, sig=3.0, blur=DESENFOQUE, q=70)
    def gris(P, T):
        p["P"], p["T"] = (float(P),) * 3, (float(T),) * 3
    if cond[0] == "r" and cond[1:].isdigit():
        gris(235, 235 - int(cond[1:])); p.update(sig=1.2, q=92)
    elif cond[0] == "v" and cond[1:].isdigit():
        gris(240, 30); p["campo"] = campo_viñeta(alto, ancho, int(cond[1:]) / 100)
    elif cond[0] == "s" and cond[1:].isdigit():
        gris(240, 30); p.update(gan=int(cond[1:]) / 100, sig=1.5)
    elif cond[0] == "e" and cond[1:].isdigit():
        gris(250, 70); p.update(gan=int(cond[1:]) / 100, sig=2.0)
    elif cond in COLORES:
        p["P"], p["T"] = (tuple(float(v) for v in c) for c in COLORES[cond])
        p.update(sig=2.0, q=85)
    elif cond[0] == "d" and cond[1:].isdigit():
        gris(235, 195); p.update(blur=int(cond[1:]) / 10, sig=2.0, q=85)
    elif cond[0] == "j" and cond[1:].isdigit():
        gris(240, 180); p.update(q=int(cond[1:]), sig=2.0)
    elif cond == "xa":                                     # contraste 18 + viñeteo 70 %
        gris(235, 217); p.update(campo=campo_viñeta(alto, ancho, 0.7), sig=1.5, q=90)
    elif cond == "xb":                                     # subexposición 20 % + gradiente 50 %
        gris(240, 30); p.update(gan=0.20, sig=1.5, campo=campo_gradiente(alto, ancho, 0.5, rng))
    elif cond == "xc":                                     # contraste 10 + manchas 50 %
        gris(235, 225); p.update(campo=campo_manchas(alto, ancho, 0.5, rng), sig=1.2, q=92)
    elif cond == "xd":                                     # papel amarillo tenue + viñeteo 60 %
        p["P"], p["T"] = (110.0, 225.0, 245.0), (75.0, 180.0, 205.0)
        p.update(campo=campo_viñeta(alto, ancho, 0.6), sig=2.0, q=85)
    elif cond == "xe":                                     # desenfoque 2.2 + contraste 14 + JPEG 30
        gris(235, 221); p.update(blur=2.2, sig=1.5, q=30)
    else:
        raise ValueError(cond)
    return p


def degradar(pagina01, cond, rng):
    alto, ancho = pagina01.shape
    p = parametros(cond, alto, ancho, rng)
    pg = cv2.GaussianBlur(pagina01, (0, 0), p["blur"])
    P, T = np.array(p["P"], np.float32), np.array(p["T"], np.float32)
    I = T[None, None, :] + (P - T)[None, None, :] * pg[:, :, None]
    if p["campo"] is not None:
        I = I * p["campo"][:, :, None]
    I = cv2.resize(I * p["gan"], None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
    color = not (p["P"][0] == p["P"][1] == p["P"][2] and p["T"][0] == p["T"][1] == p["T"][2])
    I = I + rng.normal(0, p["sig"], I.shape).astype(np.float32)
    u8 = np.clip(I, 0, 255).round().astype(np.uint8)
    if not color:
        u8 = u8[:, :, 0]
    _, jpg = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, p["q"]])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)


FAMILIAS = {
    "contraste": ["r24", "r14", "r8", "r5", "r3"],
    "vineteo": ["v50", "v70", "v85", "v93"],
    "subexp": ["s25", "s14", "s8"],
    "sobreexp": ["e140", "e160", "e180", "e190"],
    "color": ["kam", "kaz", "krj", "kiso"],
    "desenfoque": ["d20", "d25", "d30"],
    "jpeg": ["j15", "j8", "j4"],
    "combo": ["xa", "xb", "xc", "xd", "xe"],
}
CONDICIONES = [c for f in FAMILIAS.values() for c in f]
FAM_DE = {c: f for f, cs in FAMILIAS.items() for c in cs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--conds", default="")
    ap.add_argument("--paginas", type=int, default=6)
    ap.add_argument("--nombre", default="banco.json")
    a = ap.parse_args()
    conds = a.conds.split(",") if a.conds else CONDICIONES
    man = {i["id"]: i for i in json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))["items"]}
    banco = []
    for ip, pid in enumerate(IDS[: a.paginas]):
        gris = cv2.imdecode(np.fromfile(str(CORPUS / man[pid]["variantes"]["limpia"]["archivo"]), np.uint8),
                            cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        for ic, cond in enumerate(CONDICIONES):
            if cond not in conds:
                continue
            rng = np.random.default_rng(SEMILLA + ip * 100 + ic)
            out = degradar(gris, cond, rng)
            d = a.salida / cond
            d.mkdir(parents=True, exist_ok=True)
            ruta = d / f"{pid}.png"
            cv2.imencode(".png", out)[1].tofile(str(ruta))
            banco.append({"id": f"{pid}__{cond}", "cond": cond, "familia": FAM_DE[cond], "base": pid, "img": str(ruta),
                          "gt": str(CORPUS / man[pid]["gt"])})
    (a.salida / a.nombre).write_text(json.dumps(banco), encoding="utf-8")
    print(len(banco), "imágenes")


if __name__ == "__main__":
    main()
