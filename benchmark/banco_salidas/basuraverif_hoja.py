"""Hoja de contactos de las lineas apartadas: recorte de la imagen | lectura del OCR | via (W Word, M Markdown) | clase automatica.
Uso: python basuraverif_hoja.py CARPETA_TRABAJO BANCO SUBBANCO SALIDA_DIR [N_MAX] [ORDEN]    ORDEN: conf (por confianza descendente, defecto) | azar
Lee apartadas_BANCO.json y manifiesto_BANCO.json. Los PNG van FUERA del repo. Variable opcional: LEGERE_FUENTE (ruta de una fuente con CJK)."""
from __future__ import annotations
import json, os, random, sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

POR_HOJA = 24
COL_W, FILA_H = 760, 78


def fuente(tam):
    for r in (os.environ.get("LEGERE_FUENTE"), os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "msyh.ttc")):
        if r and Path(r).is_file():
            return ImageFont.truetype(r, tam)
    return ImageFont.load_default()


def hoja(items, rutas, salida):
    f = fuente(15)
    cols = 2
    filas = (len(items) + cols - 1) // cols
    im = Image.new("RGB", (COL_W * cols, FILA_H * filas), "white")
    d = ImageDraw.Draw(im)
    cache = {}
    for k, it in enumerate(items):
        col, fila = k // filas, k % filas
        x0, y0 = col * COL_W, fila * FILA_H
        if it["id"] not in cache:
            cache = {it["id"]: Image.open(rutas[it["id"]]).convert("RGB")}
        src = cache[it["id"]]
        sx, sy = src.width / it["W"], src.height / it["H"]
        a, b, c, e = it["caja"]
        m = max(3, 0.25 * (e - b))
        rec = src.crop((max(0, int((a - m) * sx)), max(0, int((b - m) * sy)), min(src.width, int((c + m) * sx)), min(src.height, int((e + m) * sy))))
        esc = min(44 / max(rec.height, 1), 420 / max(rec.width, 1), 4.0)
        rec = rec.resize((max(1, int(rec.width * esc)), max(1, int(rec.height * esc))))
        im.paste(rec, (x0 + 34, y0 + 4))
        d.rectangle([x0 + 34, y0 + 4, x0 + 34 + rec.width, y0 + 4 + rec.height], outline=(200, 0, 0))
        d.text((x0 + 2, y0 + 8), str(it["n"]), fill=(0, 0, 255), font=f)
        d.text((x0 + 34, y0 + 52), f"{it['conf']:.2f} {it['via']} {it['clase'] or '-'}  {it['texto'][:60]}", fill=(0, 0, 0), font=f)
        d.line([x0, y0 + FILA_H - 1, x0 + COL_W, y0 + FILA_H - 1], fill=(220, 220, 220))
    im.save(salida)


def main():
    trab = Path(sys.argv[1]); banco, sub, sal = sys.argv[2], sys.argv[3], Path(sys.argv[4]); sal.mkdir(parents=True, exist_ok=True)
    nmax = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
    orden = sys.argv[6] if len(sys.argv) > 6 else "conf"
    man = {m["id"]: m["ruta"] for m in json.loads((trab / f"manifiesto_{banco}.json").read_text("utf8"))}
    ap = [x for x in json.loads((trab / f"apartadas_{banco}.json").read_text("utf8")) if x["banco"] == sub]
    via = os.environ.get("VIA")                      # «M» o «W»: solo las apartadas por esa salida
    if via:
        ap = [x for x in ap if via in x["via"]]
    if orden == "azar":
        random.Random(5).shuffle(ap)
    else:
        ap.sort(key=lambda x: -x["conf"])
    ap = ap[:nmax]
    for n, x in enumerate(ap):
        x["n"] = n
    for h in range(0, len(ap), POR_HOJA):
        hoja(ap[h:h + POR_HOJA], man, sal / f"{sub}_{h // POR_HOJA:02d}.png")
    print(sub, len(ap), "lineas en", (len(ap) + POR_HOJA - 1) // POR_HOJA, "hojas")


if __name__ == "__main__":
    main()
