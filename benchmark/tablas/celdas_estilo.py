"""Banco de tablas ESCANEADAS con negrita y subíndices/superíndices CONOCIDOS: mide el estilo de las celdas del Word.

Genera tablas sintéticas (8 familias de letra, 22-34 px, rejilla o no, filas sombreadas, desenfoque, ruido, JPEG, giro) con
la verdad exacta por celda, pasa cada imagen por el OCR (con caché en disco: el OCR se paga una vez) y puntúa:

* ``negrita``: P / R / F1 de ``CeldaDoc.negrita`` sobre las celdas cuyo texto coincide con la verdad;
* ``indices``: celdas con índices que salen EXACTAS, y celdas planas con índices falsos (deben ser 0).

Uso (desde la raíz del repo; ``LEGERE_MODELOS`` apunta a los modelos)::

    python benchmark/tablas/celdas_estilo.py --carpeta TRABAJO [--n 80] [--semilla 31] [--json r.json]

``LEGERE_NEGRITA_CELDAS=trazo`` mide la negrita antigua; ``LEGERE_INDICES_CELDAS=1`` enciende los índices (apagados por omisión).
Las fuentes salen de ``%WINDIR%/Fonts`` (Windows) o de ``LEGERE_FUENTES``.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
FD = (os.environ.get("LEGERE_FUENTES") or os.path.join(os.environ.get("WINDIR", ""), "Fonts")) + "/"
FAM = [("arial.ttf", "arialbd.ttf"), ("times.ttf", "timesbd.ttf"), ("calibri.ttf", "calibrib.ttf"),
       ("verdana.ttf", "verdanab.ttf"), ("tahoma.ttf", "tahomabd.ttf"), ("georgia.ttf", "georgiab.ttf"),
       ("segoeui.ttf", "segoeuib.ttf"), ("cambria.ttc", "cambriab.ttf")]
PAL = "producto cantidad precio total muestra grupo valor media desviacion region ventas costo ingreso nivel tiempo masa volumen indice tasa edad peso altura serie lote unidad".split()
FORM = ["H_{2}O", "CO_{2}", "Na_{2}SO_{4}", "Ca(OH)_{2}", "x^{2}", "m^{3}", "R^{2} = 0.98", "Fe^{3+}", "NH_{4}Cl", "10^{-3}",
        "cm^{2}", "H_{2}SO_{4}", "Al_{2}O_{3}", "kg/m^{3}"]


def trozos(spec):
    out = []; i = 0
    while i < len(spec):
        m = re.match(r"([_^])\{([^}]*)\}", spec[i:])
        if m: out.append((m.group(2), "sub" if m.group(1) == "_" else "sup")); i += m.end()
        else:
            j = i
            while j < len(spec) and not (spec[j] in "_^" and j + 1 < len(spec) and spec[j + 1] == "{"): j += 1
            out.append((spec[i:j], "n")); i = j
    return out
def gen(i, rng):
    reg, neg = rng.choice(FAM); px = rng.choice([22, 26, 30, 34]); 
    fr, fb = ImageFont.truetype(FD + reg, px), ImageFont.truetype(FD + neg, px)
    fs_r, fs_b = ImageFont.truetype(FD + reg, int(px * 0.66)), ImageFont.truetype(FD + neg, int(px * 0.66))
    nf, nc = rng.randint(4, 9), rng.randint(2, 5)
    celdas = []
    for r in range(nf):
        fila = []
        for c in range(nc):
            if r == 0: spec = rng.choice(PAL).capitalize() + (" " + rng.choice(PAL) if rng.random() < .4 else "")
            elif c == 0: spec = rng.choice(PAL).capitalize() + (" " + rng.choice(PAL) if rng.random() < .3 else "")
            else:
                u = rng.random()
                spec = (rng.choice(FORM) if u < .12 else f"{rng.uniform(0, 999):.{rng.choice([0,1,2])}f}" if u < .75 else rng.choice(PAL))
            b = (r == 0 and rng.random() < .8) or (c == 0 and r > 0 and rng.random() < .15) or (r > 0 and rng.random() < .04)
            fila.append((spec, b))
        celdas.append(fila)
    ancho_col = []
    d0 = ImageDraw.Draw(Image.new("L", (10, 10)))
    for c in range(nc):
        w = 0
        for r in range(nf):
            spec, b = celdas[r][c]
            tw = sum(d0.textlength(t, font=(fb if b else fr) if k == "n" else (fs_b if b else fs_r)) for t, k in trozos(spec))
            w = max(w, tw)
        ancho_col.append(int(w + 2 * px * 0.6))
    alto_f = int(px * 2.0); mx = 40
    W, H = sum(ancho_col) + 2 * mx, nf * alto_f + 2 * mx
    im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im)
    rejilla = rng.random() < .7
    sombra = rng.random() < .5
    gris_fila = rng.choice([205, 220, 232])
    if sombra:
        for r in range(1, nf, 2): d.rectangle([mx, mx + r * alto_f, mx + sum(ancho_col), mx + (r + 1) * alto_f], fill=gris_fila)
    xs = [mx]; [xs.append(xs[-1] + w) for w in ancho_col]
    ys = [mx + r * alto_f for r in range(nf + 1)]
    if rejilla:
        for y in ys: d.line([(xs[0], y), (xs[-1], y)], fill=0, width=2)
        for x in xs: d.line([(x, ys[0]), (x, ys[-1])], fill=0, width=2)
    else:
        for y in (ys[0], ys[1], ys[-1]): d.line([(xs[0], y), (xs[-1], y)], fill=0, width=2)
    truth = []
    for r in range(nf):
        for c in range(nc):
            spec, b = celdas[r][c]; x = xs[c] + px * 0.6; yb = ys[r] + alto_f * 0.5 + px * 0.35
            plano = ""; seg = []
            for t, k in trozos(spec):
                f = (fb if b else fr) if k == "n" else (fs_b if b else fs_r)
                dy = 0 if k == "n" else (int(px * .22) if k == "sub" else -int(px * .38))
                d.text((x, yb + dy), t, font=f, fill=0, anchor="ls"); x += d0.textlength(t, font=f)
                seg.append((t, k)); plano += t
            truth.append({"r": r, "c": c, "texto": plano, "negrita": b, "trozos": seg})
    # degradación escaneo
    k = rng.random()
    if rng.random() < .8: im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.1)))
    a = np.asarray(im).astype(np.float32)
    a += np.random.default_rng(i).normal(0, rng.uniform(2, 9), a.shape)
    a = np.clip(a * rng.uniform(.85, 1.0) + rng.uniform(0, 20), 0, 255).astype(np.uint8)
    im = Image.fromarray(a).convert("RGB")
    im = im.rotate(rng.uniform(-.4, .4), fillcolor=(255, 255, 255), resample=Image.BICUBIC)
    b = io.BytesIO(); im.save(b, "JPEG", quality=rng.choice([40, 55, 70, 85])); im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return im, truth, {"px": px, "fam": reg, "rejilla": rejilla, "sombra": sombra}


def norm(s: str) -> str:
    return "".join(ch for ch in s if not ch.isspace()).lower()


def preparar(carpeta: Path, n: int, semilla: int) -> list[dict]:
    meta_f = carpeta / "meta.json"
    if meta_f.exists():
        return json.load(open(meta_f))
    carpeta.mkdir(parents=True, exist_ok=True)
    rng = random.Random(semilla)
    meta = []
    for i in range(n):
        im, tr, info = gen(i, rng)
        f = f"s{i:03d}.png"
        im.save(carpeta / f)
        meta.append({"f": f, "truth": tr, "info": info})
    json.dump(meta, open(meta_f, "w"))
    return meta


def ocr_con_cache(carpeta: Path, meta: list[dict]) -> None:
    from legereocr import Legere
    cache = carpeta / "cache"
    cache.mkdir(exist_ok=True)
    ocr = None
    for m in meta:
        dest = cache / (Path(m["f"]).stem + ".pkl")
        if dest.exists():
            continue
        ocr = ocr or Legere()
        doc, imgs = ocr._doc_e_imagenes(str(carpeta / m["f"]), None, None, con_figuras=True, imagen_nativas=True)
        with imgs:
            pickle.dump((doc, {p.indice: np.array(imgs.get(p.indice)) for p in doc.paginas}), open(dest, "wb"))


def kinds_truth(tr: dict) -> list[str]:
    ks: list[str] = []
    for t, k in tr["trozos"]:
        ks += [k] * len([ch for ch in t if not ch.isspace()])
    return ks


def kinds_pred(c) -> list[str]:
    ks = []
    for ln in c.lineas:
        r = c.indices.get(id(ln), [])
        for i, ch in enumerate(ln.texto):
            if not ch.isspace():
                ks.append(next((kk for a, b, kk in r if a <= i < b), "n"))
    return ks


def medir(carpeta: Path, meta: list[dict]) -> dict:
    from legereocr.salidas.tablas_doc import tablas_de_pagina
    tp = fp = fn = tn = 0
    idx = dict(n_idx=0, exactas=0, n_planas=0, falsos=0)
    for m in meta:
        doc, imgs = pickle.load(open(carpeta / "cache" / (Path(m["f"]).stem + ".pkl"), "rb"))
        v: dict[str, list] = {}
        for tr in m["truth"]:
            if norm(tr["texto"]):
                v.setdefault(norm(tr["texto"]), []).append(tr)
        for pg in doc.paginas:
            for t in tablas_de_pagina(pg, imgs.get(pg.indice)):
                for c in t.celdas:
                    k = norm(c.texto)
                    if not k or k not in v or len({(x["negrita"], tuple(kinds_truth(x))) for x in v[k]}) > 1:
                        continue
                    tr = v[k][0]
                    if c.negrita and tr["negrita"]:
                        tp += 1
                    elif c.negrita:
                        fp += 1
                    elif tr["negrita"]:
                        fn += 1
                    else:
                        tn += 1
                    kt, kp = kinds_truth(tr), kinds_pred(c)
                    if len(kt) != len(kp):
                        continue
                    if any(x != "n" for x in kt):
                        idx["n_idx"] += 1
                        idx["exactas"] += kt == kp
                    else:
                        idx["n_planas"] += 1
                        idx["falsos"] += any(x != "n" for x in kp)
    P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"negrita": dict(n=tp + fp + fn + tn, tp=tp, fp=fp, fn=fn, P=round(P, 3), R=round(R, 3),
                            F1=round(2 * P * R / max(1e-9, P + R), 3)), "indices": idx}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--semilla", type=int, default=31)
    ap.add_argument("--json")
    a = ap.parse_args()
    carpeta = Path(a.carpeta)
    meta = preparar(carpeta, a.n, a.semilla)
    ocr_con_cache(carpeta, meta)
    r = medir(carpeta, meta)
    print(json.dumps(r))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
