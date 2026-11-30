r"""Bancos de la VERIFICACION independiente del desbloqueo JPEG (28-oct-2026): fuentes que el autor no uso y semillas nuevas.

  fresco: XFUND TRAIN (6 por idioma x 5 idiomas = 30; el GT propio solo tiene gt_001..043, todas usadas por el autor) degradados con ``banco_duro`` en j4 j8 j12 j16 j25 xe.
  real:   JPEG real recomprimido con PIL (libjpeg, croma 4:2:0) q10/q15/q20 y doble JPEG (30 y luego 10) sobre otras
          paginas (XFUND TRAIN indices 6-10 de es y fr) y fotos SmartDoc recomprimidas (sdpil).

Uso: python -I -X utf8 banco_jpeg_verif.py --salida <dir> [--semilla 123000]
Variables: LEGERE_CORPUS_GT (corpus GT), LEGERE_DESCARGAS (carpeta con ``xfund_train_v3`` y ``smartdoc_qa``).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banco_duro as bd  # noqa: E402

CUAR = Path(os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta LEGERE_DESCARGAS"))
CONDS = ["j4", "j8", "j12", "j16", "j25", "xe"]
IDIOMAS = ("es", "fr", "de", "it", "pt")


def xfund_train(idioma, indices, salida):
    datos = json.loads((CUAR / "xfund_train_v3" / f"{idioma}.train.json").read_text(encoding="utf-8"))["documents"]
    out = []
    with zipfile.ZipFile(CUAR / "xfund_train_v3" / f"{idioma}.train.zip") as z:
        for k in indices:
            doc = datos[k]
            nombre = doc["img"]["fname"]
            if Path(nombre).name != nombre:
                continue
            img = cv2.imdecode(np.frombuffer(z.read(nombre), np.uint8), cv2.IMREAD_GRAYSCALE)
            lin = sorted(doc["document"], key=lambda r: (r["box"][1] // 20, r["box"][0]))
            gt = salida / "gt" / f"{Path(nombre).stem}.txt"
            gt.parent.mkdir(parents=True, exist_ok=True)
            gt.write_text("\n".join(r["text"] for r in lin if r["text"].strip()), encoding="utf-8")
            out.append((Path(nombre).stem, img, str(gt)))
    return out


def gt_paginas(desde, n, variante):
    man = {i["id"]: i for i in json.loads((bd.CORPUS / "manifest.json").read_text(encoding="utf-8"))["items"]}
    for k in range(desde, desde + n):
        pid = f"gt_{k:03d}"
        ruta = bd.CORPUS / man[pid]["variantes"][variante]["archivo"]
        yield pid, cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_GRAYSCALE), str(bd.CORPUS / man[pid]["gt"])


def pil_jpeg(gris, q, sub="4:2:0"):
    b = io.BytesIO()
    Image.fromarray(gris).convert("RGB").save(b, "JPEG", quality=q, subsampling=0 if sub == "4:4:4" else 2)
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--semilla", type=int, default=123000)
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    fuentes = []
    for idi in IDIOMAS:
        fuentes += xfund_train(idi, range(0, 6), a.salida)
    fresco = []
    for ip, (pid, gris, gt) in enumerate(fuentes):
        g01 = gris.astype(np.float32) / 255.0
        for ic, cond in enumerate(CONDS):
            rng = np.random.default_rng(a.semilla + ip * 100 + ic)
            out = bd.degradar(g01, cond, rng)
            d = a.salida / "fresco" / cond
            d.mkdir(parents=True, exist_ok=True)
            ruta = d / f"{pid}.png"
            cv2.imencode(".png", out)[1].tofile(str(ruta))
            fresco.append({"id": f"{pid}__{cond}", "cond": cond, "base": pid, "img": str(ruta), "gt": gt})
    (a.salida / "fresco.json").write_text(json.dumps(fresco), encoding="utf-8")
    real = []
    fu2 = []
    for idi in ("es", "fr"):
        fu2 += xfund_train(idi, range(6, 11), a.salida)
    for pid, gris, gt in fu2:
        for cond, pasos in (("pil10", [10]), ("pil15", [15]), ("pil20", [20]), ("dbl", [30, 10])):
            data = None
            cur = gris
            for q in pasos:
                data = pil_jpeg(cur, q)
                cur = np.array(Image.open(io.BytesIO(data)).convert("L"))
            d = a.salida / "real" / cond
            d.mkdir(parents=True, exist_ok=True)
            ruta = d / f"{pid}.jpg"
            ruta.write_bytes(data)
            real.append({"id": f"{pid}__{cond}", "cond": cond, "base": pid, "img": str(ruta), "gt": gt})
    import re
    for f in sorted((CUAR / "smartdoc_qa" / "img").glob("*.jpg"))[::3][:10]:
        m = re.search(r"_D(\d+)_(L\d)_", f.name)
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        b = io.BytesIO()
        Image.fromarray(img[:, :, ::-1]).save(b, "JPEG", quality=15, subsampling=2)
        d = a.salida / "real" / "sdpil"
        d.mkdir(parents=True, exist_ok=True)
        ruta = d / (f.stem + ".jpg")
        ruta.write_bytes(b.getvalue())
        real.append({"id": f"{f.stem}__sdpil", "cond": "sdpil", "base": f.stem, "img": str(ruta),
                     "gt": str(CUAR / "smartdoc_qa" / "gt" / f"page_{m.group(1)}.txt")})
    (a.salida / "real.json").write_text(json.dumps(real), encoding="utf-8")
    print(len(fresco), "frescas;", len(real), "reales")


if __name__ == "__main__":
    main()
