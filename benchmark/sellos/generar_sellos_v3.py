r"""Generador de sellos con logos (oct-2026): sellos completos, parciales, girados, negro-azulados y con firma encima,
y páginas SIN sello con logos de color (membretes, escudos, anillos con icono, banners, marcas de agua, enlaces).

    python -I benchmark\sellos\generar_sellos_v3.py --salida DIR --semilla-base 70000 [--por-celda 2] [--sin-sello 40]

Semillas: ajuste desde 70000; confirmación desde 60000 (se mide una sola vez). Todo inventado; contrato 202600000926.
Escribe ``DIR/<id>.png`` y ``DIR/verdad.json`` (formato de ``medir_localizacion.py``).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sintetico_sellos as ss  # noqa: E402

W, H = 1200, 1700
TINTAS = {"azul": (28, 52, 165), "roja": (182, 28, 38), "violeta": (92, 32, 140), "verde": (25, 120, 60),
          "negro_azul": (32, 32, 78)}
COLORES_LOGO = [(200, 40, 40), (30, 60, 185), (25, 120, 60), (230, 150, 20), (110, 40, 150), (0, 140, 160)]
VARIANTES = ["completo", "parcial", "girado", "firma"]
FORMAS = ["circular", "ovalado", "rectangular"]
SIGLAS = ["INV", "CSA", "FUN", "ACE", "MDX", "ORT", "LIA", "UNE"]
MARCAS = ["Andina", "Nexo", "Corpo", "Vertice", "Solaris", "Ancora", "Delta", "Orbita"]


def _pagina(rng: random.Random) -> Image.Image:
    papel = rng.choice([(255, 255, 255), (248, 247, 243), (250, 245, 232)])
    im = Image.new("RGB", (W, H), papel)
    d = ImageDraw.Draw(im)
    f = ss._fuente(rng.choice(["times.ttf", "arial.ttf", "calibri.ttf"]), rng.uniform(15, 19))
    y = 260
    while y < H - 90:
        if rng.random() < 0.12:
            y += 28
            continue
        texto = " ".join(rng.choice(ss.PALABRAS) for _ in range(rng.randint(9, 15)))
        d.text((90, y), texto[:96], font=f, fill=(22, 22, 24))
        y += rng.uniform(26, 30)
    return im


def _logo(rng: random.Random, tipo: str, im: Image.Image, cx: int, cy: int) -> None:
    """Dibuja un logo de color en ``im`` centrado en (cx, cy), con bordes nítidos."""
    d = ImageDraw.Draw(im)
    c1, c2 = rng.sample(COLORES_LOGO, 2)
    r = rng.randint(34, 70)
    nombre = rng.choice(MARCAS)
    fb = ss._fuente("arialbd.ttf", r * 0.7)
    if tipo == "disco_texto":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c1)
        d.ellipse([cx - r * 0.45, cy - r * 0.45, cx + r * 0.45, cy + r * 0.45], fill=(255, 255, 255))
        d.text((cx + r + 16, cy), nombre.upper(), font=fb, fill=c2, anchor="lm")
    elif tipo == "escudo":
        pts = [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r * 0.2), (cx, cy + r * 1.2), (cx - r, cy + r * 0.2)]
        d.polygon(pts, fill=c1)
        d.polygon([(cx - r * 0.55, cy - r * 0.55), (cx + r * 0.55, cy - r * 0.55), (cx, cy + r * 0.6)], fill=c2)
        d.line([(cx, cy - r), (cx, cy + r * 1.1)], fill=(255, 255, 255), width=3)
    elif tipo == "multicolor":
        d.ellipse([cx - r * 1.6, cy - r * 0.6, cx - r * 0.4, cy + r * 0.6], fill=(200, 40, 40))
        d.rectangle([cx - r * 0.5, cy - r * 0.6, cx + r * 0.7, cy + r * 0.6], fill=(30, 60, 185))
        d.polygon([(cx + r * 0.8, cy + r * 0.6), (cx + r * 1.9, cy + r * 0.6), (cx + r * 1.35, cy - r * 0.6)],
                  fill=(230, 170, 20))
        d.text((cx + r * 2.2, cy), nombre, font=fb, fill=(60, 60, 60), anchor="lm")
    elif tipo == "anillo_icono":
        g = max(5, r // 6)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c1, width=g)
        fi = ss._fuente("arialbd.ttf", r * 0.95)
        d.text((cx, cy), rng.choice(SIGLAS)[:2], font=fi, fill=c1, anchor="mm")
        d.text((cx + r + 18, cy), nombre, font=fb, fill=c1, anchor="lm")
    elif tipo == "anillo_siglas":     # el más parecido a un sello: aro doble con siglas dentro, sin texto en arco
        g = max(4, r // 8)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c1, width=g)
        d.ellipse([cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82], outline=c1, width=max(2, g // 2))
        fi = ss._fuente("arialbd.ttf", r * 0.5)
        d.text((cx, cy - r * 0.15), rng.choice(SIGLAS), font=fi, fill=c1, anchor="mm")
        d.text((cx, cy + r * 0.3), "2026", font=ss._fuente("arial.ttf", r * 0.3), fill=c1, anchor="mm")
    elif tipo == "banner":
        w2, h2 = r * 4, int(r * 0.9)
        d.rectangle([cx - w2, cy - h2 // 2, cx + w2, cy + h2 // 2], fill=c1)
        d.text((cx, cy), nombre.upper() + " " + rng.choice(["S.A.", "LTDA", "GROUP"]), font=ss._fuente("arialbd.ttf", h2 * 0.6),
               fill=(255, 255, 255), anchor="mm")
    elif tipo == "enlace":
        fa = ss._fuente("arial.ttf", 20)
        for i in range(rng.randint(2, 4)):
            y = cy + i * 34
            t = f"www.{nombre.lower()}{i}.example/ruta/{rng.randint(10, 99)}"
            d.text((cx - r * 2, y), t, font=fa, fill=(10, 70, 200))
            ancho = fa.getlength(t)
            d.line([(cx - r * 2, y + 24), (cx - r * 2 + ancho, y + 24)], fill=(10, 70, 200), width=2)
    elif tipo == "marca_agua":
        capa = Image.new("RGB", im.size, (255, 255, 255))
        dc = ImageDraw.Draw(capa)
        R = rng.randint(200, 300)
        dc.ellipse([cx - R, cy - R, cx + R, cy + R], outline=c1, width=18)
        dc.text((cx, cy), nombre.upper(), font=ss._fuente("arialbd.ttf", R * 0.5), fill=c1, anchor="mm")
        a = np.asarray(im).astype(np.float32) * 0.82 + np.asarray(capa).astype(np.float32) * 0.18
        im.paste(Image.fromarray(a.astype(np.uint8)))


TIPOS_LOGO = ["disco_texto", "escudo", "multicolor", "anillo_icono", "anillo_siglas", "banner", "enlace", "marca_agua"]


def _sello(rng: random.Random, rn: np.random.Generator, forma: str, tinta: str, variante: str):
    """Máscara alfa HxW (float 0-1) en lienzo de página, caja de verdad y texto."""
    cm = rng.uniform(3.0, 4.4)
    D = int(cm / 2.54 * 150)
    if forma == "rectangular":
        m, seg = ss._sello_rectangular(rng, int(rng.uniform(5.0, 6.8) / 2.54 * 150), int(rng.uniform(2.3, 3.0) / 2.54 * 150))
    else:
        m, seg = ss._sello_circular(rng, D)
        if forma == "ovalado":
            m = cv2.resize(m, (m.shape[1], int(m.shape[0] * rng.uniform(0.66, 0.80))), interpolation=cv2.INTER_AREA)
    giro = {"completo": rng.uniform(-12, 12), "parcial": rng.uniform(-10, 10), "firma": rng.uniform(-10, 10),
            "girado": rng.choice([-1, 1]) * rng.uniform(30, 90)}[variante]
    mh, mw = m.shape
    diag = int(math.hypot(mh, mw)) + 8
    lienzo = np.zeros((diag, diag), np.uint8)
    lienzo[(diag - mh) // 2:(diag - mh) // 2 + mh, (diag - mw) // 2:(diag - mw) // 2 + mw] = m
    lienzo = cv2.warpAffine(lienzo, cv2.getRotationMatrix2D((diag / 2, diag / 2), giro, 1.0), (diag, diag), flags=cv2.INTER_CUBIC)
    ys, xs = np.nonzero(lienzo > 40)
    lienzo = lienzo[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    alfa = ss._textura(rn, lienzo, False) * rng.uniform(0.7, 1.0)
    h2, w2 = alfa.shape
    if variante == "parcial":
        fuera = rng.uniform(0.25, 0.40)
        eje = rng.choice(["x", "y"])
        lado = rng.choice([0, 1])
        px = rng.randint(80, W - w2 - 80)
        py = rng.randint(300, H - h2 - 80)
        if eje == "x":
            px = -int(fuera * w2) if lado == 0 else W - w2 + int(fuera * w2)
        else:
            py = -int(fuera * h2) if lado == 0 else H - h2 + int(fuera * h2)
            py = max(py, -int(fuera * h2))
    else:
        px = rng.randint(60, W - w2 - 60)
        py = rng.randint(120, H - h2 - 60)
    can = np.zeros((H, W), np.float32)
    xa, ya, xb, yb = max(px, 0), max(py, 0), min(px + w2, W), min(py + h2, H)
    can[ya:yb, xa:xb] = alfa[ya - py:yb - py, xa - px:xb - px]
    caja = [int(xa), int(ya), int(xb), int(yb)]
    partes = [seg[k] for k in ("arco_sup", "arco_inf") if seg.get(k)] + seg.get("centro", []) + seg.get("lineas", [])
    return can, caja, " ".join(partes), (px, py, w2, h2)


def _firma(rng: random.Random, caja) -> np.ndarray:
    x0, y0, x1, y1 = caja
    lienzo = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(lienzo)
    n = 16
    pts = [(x0 + i / (n - 1) * (x1 - x0) + rng.uniform(-8, 8),
            (y0 + y1) / 2 + math.sin(i / (n - 1) * rng.uniform(6, 12)) * (y1 - y0) * 0.30 + rng.uniform(-10, 10)) for i in range(n)]
    d.line(pts, fill=255, width=3, joint="curve")
    return np.asarray(lienzo).astype(np.float32) / 255.0


def _mult(base: np.ndarray, alfa: np.ndarray, rgb) -> np.ndarray:
    return base * (1 - alfa[..., None]) + base * (np.array(rgb, np.float32) / 255.0)[None, None, :] * alfa[..., None]


def _degradar(img: np.ndarray, rn: np.random.Generator, rng: random.Random) -> np.ndarray:
    img = cv2.GaussianBlur(img, (0, 0), rng.choice([0.6, 1.0, 1.6]))
    img = np.clip(img.astype(np.float32) + rn.normal(0, rng.choice([3, 6]), img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.choice([55, 70, 85])])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _con_logo(rng: random.Random, im: Image.Image, forzar: str | None = None) -> str:
    tipo = forzar or rng.choice(TIPOS_LOGO)
    if tipo in ("enlace",):
        cx, cy = rng.randint(300, 800), rng.randint(180, 230)
    elif tipo == "marca_agua":
        cx, cy = rng.randint(400, 800), rng.randint(600, 1100)
    elif rng.random() < 0.7:
        cx, cy = rng.randint(160, 620), rng.randint(90, 170)       # membrete
    else:
        cx, cy = rng.randint(200, 900), rng.randint(1500, 1620)    # pie
    _logo(rng, tipo, im, cx, cy)
    return tipo


def generar(salida: Path, base: int, por_celda: int, sin_sello: int) -> list[dict]:
    salida.mkdir(parents=True, exist_ok=True)
    verdad, k = [], 0
    tintas = list(TINTAS)
    for forma in FORMAS:
        for var in VARIANTES:
            for t in tintas:
                for _ in range(por_celda):
                    sem = base + k
                    rng, rn = random.Random(sem), np.random.default_rng(sem)
                    im = _pagina(rng)
                    if rng.random() < 0.5:
                        _con_logo(rng, im)
                    img = np.asarray(im).astype(np.float32)
                    alfa, caja, texto, geo = _sello(rng, rn, forma, t, var)
                    img = _mult(img, alfa, TINTAS[t])
                    if var == "firma":
                        img = _mult(img, _firma(rng, caja), (30, 30, 70))
                    out = _degradar(np.clip(img, 0, 255).astype(np.uint8)[..., ::-1].copy(), rn, rng)
                    nombre = f"s{k:04d}.png"
                    (salida / nombre).write_bytes(cv2.imencode(".png", out)[1].tobytes())
                    verdad.append({"id": nombre, "cond": "sello",
                                   "sellos": [{"caja": caja, "forma": forma, "tinta": t, "variante": var, "texto": texto}]})
                    k += 1
    for j in range(sin_sello):
        sem = base + 5000 + j
        rng, rn = random.Random(sem), np.random.default_rng(sem)
        im = _pagina(rng)
        tipos = [_con_logo(rng, im, TIPOS_LOGO[j % len(TIPOS_LOGO)])]
        if j % 3 == 0:
            tipos.append(_con_logo(rng, im))
        out = _degradar(np.asarray(im)[..., ::-1].copy(), rn, rng)
        nombre = f"n{j:04d}.png"
        (salida / nombre).write_bytes(cv2.imencode(".png", out)[1].tobytes())
        verdad.append({"id": nombre, "cond": "sin_" + tipos[0], "sellos": []})
    (salida / "verdad.json").write_text(json.dumps(verdad, ensure_ascii=False), encoding="utf-8")
    return verdad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--semilla-base", type=int, required=True)
    ap.add_argument("--por-celda", type=int, default=1)
    ap.add_argument("--sin-sello", type=int, default=40)
    a = ap.parse_args()
    v = generar(a.salida, a.semilla_base, a.por_celda, a.sin_sello)
    print(f"{len(v)} páginas, {sum(len(p['sellos']) for p in v)} sellos en {a.salida}")
