"""Generador PROPIO de la verificacion: renglones con verdad en los casos de riesgo del recorte (ajustar_vertical).

  python -I benchmark/invertido/verif_generar.py DIR_SALIDA [--paginas 30] [--semilla 7]

Categorias (una lista de trabajo gen_<cat>.json por categoria, ~8 renglones por pagina, 96-300 dpi):
  cuerpo        control: texto normal negro sobre blanco
  negrita_borr  cabeceras en negrita con desenfoque (minusculas casi macizas)
  banda_clara / banda_media / banda_oscura   renglones sobre franja gris con letra negra
  banda_96_8pt  franja gris medio, 96 dpi, 8-9 pt (el caso de riesgo medido por el autor)
  reglas_finas  celdas de tabla con reglas finas pegadas al texto (arriba y abajo)
  subrayado     subrayado pegado a las colas
  tachado       raya a media altura
Texto: palabras genericas inventadas (sin datos reales). Solo PIL; fuentes del sistema (Arial/Times/Calibri/Verdana).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

PALABRAS = ("supplier status species city report reference description series type matching organism serial number "
            "total amount invoice date customer product quantity price tax summary section general notes address "
            "contract schedule payment balance account method sample result analysis control review approved pending "
            "category weight height length volume region district office manager department project budget").split()
FUENTES = {"arial": ("arial.ttf", "arialbd.ttf"), "times": ("times.ttf", "timesbd.ttf"),
           "calibri": ("calibri.ttf", "calibrib.ttf"), "verdana": ("verdana.ttf", "verdanab.ttf")}
DIRFUENTES = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
DPIS = (96, 120, 150, 200, 300)


def frase(rng, n=None):
    return " ".join(rng.choice(PALABRAS) for _ in range(n or rng.randint(2, 6)))


def degradar(pag, rng, dpi):
    """Escaneo malo: desenfoque, bajada y subida de resolucion, JPEG fuerte, contraste reducido."""
    import io
    pag = pag.filter(ImageFilter.GaussianBlur(rng.uniform(0.7, 1.5) * max(0.8, dpi / 150)))
    k = rng.uniform(0.55, 0.8)
    w, h = pag.size
    pag = pag.resize((int(w * k), int(h * k)), Image.BILINEAR).resize((w, h), Image.BICUBIC)
    b = io.BytesIO()
    pag.save(b, "JPEG", quality=rng.randint(30, 60))
    pag = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    c = rng.uniform(0.75, 1.0)
    return Image.eval(pag, lambda v: int(128 + (v - 128) * c))


def render(cat: str, rng: random.Random, dpi: int, duro: bool = False):
    W, H = int(8.27 * dpi), int(11.69 * dpi)
    pag = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(pag)
    fam = rng.choice(list(FUENTES))
    pt = rng.uniform(8, 9) if cat == "banda_96_8pt" else (rng.uniform(7.5, 10.5) if duro else rng.uniform(8, 13))
    px = max(8, round(pt * dpi / 72))
    negrita = cat == "negrita_borr" or (cat in ("banda_clara", "banda_media", "banda_oscura") and rng.random() < 0.3)
    nombre_f = "ariblk.ttf" if (duro and cat == "negrita_borr" and rng.random() < 0.5) else FUENTES[fam][1 if negrita else 0]
    fuente = ImageFont.truetype(str(DIRFUENTES / nombre_f), px)
    paso = int(px * rng.uniform(2.1, 2.8))
    x0 = int(0.8 * dpi)
    y = int(0.8 * dpi)
    gt = []
    while y + paso < H - 0.8 * dpi and len(gt) < 8:
        txt = frase(rng)
        bb = d.textbbox((0, 0), txt, font=fuente)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        tx, ty = x0 + int(px * 0.5), y + (paso - h) // 2 - bb[1]
        if cat.startswith("banda"):
            nivel = {"banda_clara": rng.randint(205, 235), "banda_media": rng.randint(130, 175),
                     "banda_oscura": rng.randint(70, 105), "banda_96_8pt": rng.randint(115, 170)}[cat]
            d.rectangle([x0, y, x0 + w + px, y + paso], fill=(nivel, nivel, nivel))
        elif cat == "reglas_finas":
            ancho = max(1, dpi // 200)
            d.rectangle([x0, y, x0 + w + px, y + ancho - 1], fill=(40, 40, 40))
            d.rectangle([x0, y + paso - ancho, x0 + w + px, y + paso - 1], fill=(40, 40, 40))
        d.text((tx, ty), txt, font=fuente, fill=(0, 0, 0))
        caja = [tx + bb[0], ty + bb[1], tx + bb[0] + w, ty + bb[1] + h]
        if cat == "subrayado":
            yy = caja[3] + 1
            d.rectangle([caja[0], yy, caja[2], yy + max(1, dpi // 150)], fill=(0, 0, 0))
        elif cat == "tachado":
            yy = (caja[1] + caja[3]) // 2
            d.rectangle([caja[0], yy, caja[2], yy + max(1, dpi // 150)], fill=(0, 0, 0))
        gt.append({"texto": txt, "caja": caja})
        y += paso + int(px * rng.uniform(0.3, 1.0))
    if duro:
        pag = degradar(pag, rng, dpi)
    elif cat == "negrita_borr":
        pag = pag.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.0) * max(1.0, dpi / 150)))
    elif rng.random() < 0.4:
        pag = pag.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.6)))
    return pag, gt, {"dpi": dpi, "pt": round(pt, 1), "fuente": fam, "negrita": negrita}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("salida", type=Path)
    ap.add_argument("--paginas", type=int, default=30)
    ap.add_argument("--semilla", type=int, default=7)
    ap.add_argument("--duro", action="store_true", help="degradado fuerte (escaneo malo, 96-150 dpi, 7.5-10.5 pt)")
    a = ap.parse_args()
    cats = ["cuerpo", "negrita_borr", "banda_clara", "banda_media", "banda_oscura", "banda_96_8pt", "reglas_finas",
            "subrayado", "tachado"]
    a.salida.mkdir(parents=True, exist_ok=True)
    for cat in cats:
        rng = random.Random(f"{a.semilla}-{cat}-{a.duro}")
        trabajo = []
        for i in range(a.paginas):
            dpi = 96 if cat == "banda_96_8pt" else (DPIS[:3] if a.duro else DPIS)[i % (3 if a.duro else len(DPIS))]
            pag, gt, meta = render(cat, rng, dpi, a.duro)
            ruta = a.salida / f"{cat}_{i:03d}.png"
            pag.save(ruta)
            trabajo.append({"clave": f"{cat}_{i:03d}", "banco": cat, "ruta": str(ruta), "gt": gt, "meta": meta})
        (a.salida / f"gen_{cat}.json").write_text(json.dumps(trabajo), encoding="utf-8")
        print(cat, len(trabajo), "paginas", sum(len(t["gt"]) for t in trabajo), "renglones")
    return 0


if __name__ == "__main__":
    sys.exit(main())
