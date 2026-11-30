"""Banco sintetico de texto justificado (1, 2 y 3 columnas; varias fuentes y tamanos).

Mide CER, guiones bajos y palabras pegadas por configuracion. Texto 100 % sintetico.
Uso: python benchmark/justificado/banco.py [--salida r.json] [--n 2]
Antes del arreglo: CER medio 0.101 (1 col 0.0005, 2 col 0.141, 3 col 0.161; 430 guiones bajos). Despues: 0.0034.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

PALABRAS = ("administracion contrato obra suministro entidad proveedor servicio informe periodo valor total "
            "municipio proceso entrega garantia plazo ejecucion supervision pago factura acta objeto "
            "cumplimiento revision oficina seguimiento reporte anexo clausula").split()
FUENTES = {"arial": "arial.ttf", "times": "times.ttf", "cour": "cour.ttf", "verdana": "verdana.ttf",
           "georgia": "georgia.ttf"}
W, H = 1654, 2339  # A4 a 200 dpi


def _texto(rng: random.Random, n: int) -> list[str]:
    return [rng.choice(PALABRAS) + ("," if rng.random() < 0.08 else "") for _ in range(n)]


def _justificar(draw, fuente, palabras, ancho, x, y, alto_linea, max_y):
    """Reparte palabras en lineas justificadas (la ultima va a la izquierda). Devuelve lineas GT."""
    lineas, i = [], 0
    while i < len(palabras) and y + alto_linea < max_y:
        j, w = i, 0.0
        while j < len(palabras):
            wj = draw.textlength(palabras[j], font=fuente)
            sp = draw.textlength(" ", font=fuente)
            if j > i and w + sp + wj > ancho:
                break
            w += (sp if j > i else 0) + wj
            j += 1
        grupo = palabras[i:j]
        ultima = j >= len(palabras)
        if len(grupo) > 1 and not ultima:
            suma = sum(draw.textlength(p, font=fuente) for p in grupo)
            hueco = (ancho - suma) / (len(grupo) - 1)
        else:
            hueco = draw.textlength(" ", font=fuente)
        cx = x
        for p in grupo:
            draw.text((cx, y), p, font=fuente, fill=0)
            cx += draw.textlength(p, font=fuente) + hueco
        lineas.append(" ".join(grupo))
        y += alto_linea
        i = j
    return lineas


def generar(ncol: int, fuente: str, tam: int, semilla: int):
    rng = random.Random(semilla)
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(f"C:/Windows/Fonts/{FUENTES[fuente]}", tam)
    margen, medianil = 150, 50
    ancho = (W - 2 * margen - medianil * (ncol - 1)) / ncol
    gt = []
    for k in range(ncol):
        x = margen + k * (ancho + medianil)
        lineas = _justificar(d, f, _texto(rng, 900), ancho, x, 200, int(tam * 1.5), H - 200)
        gt.append("\n".join(lineas))
    return img, gt


def cer(ref: str, hip: str) -> float:
    r = " ".join(ref.split())
    h = " ".join(hip.split())
    return Levenshtein.distance(r, h) / max(1, len(r))


def correr(configs, leg, salida_img: Path | None = None):
    res = []
    for ncol, fu, tam, sem in configs:
        img, gt = generar(ncol, fu, tam, sem)
        if salida_img:
            img.save(salida_img / f"j_{ncol}_{fu}_{tam}_{sem}.png")
        tmp = (salida_img or Path(".")) / f"_t_{ncol}_{fu}_{tam}_{sem}.png"
        img.save(tmp)
        doc = leg.analizar(str(tmp))
        lineas = doc.paginas[0].lineas
        hip = "\n".join(l.texto for l in lineas)
        ref = "\n".join(gt)
        nlin_gt = sum(g.count("\n") + 1 for g in gt)
        res.append({"ncol": ncol, "fuente": fu, "tam": tam, "semilla": sem,
                    "cer": round(cer(ref, hip), 4), "guion_bajo": hip.count("_"),
                    "lineas_gt": nlin_gt, "lineas_ocr": len(lineas),
                    "pal_gt": len(ref.split()), "pal_ocr": len(hip.split())})
        tmp.unlink()
    return res


def configs_default(n):
    cfg = []
    for ncol in (1, 2, 3):
        for fu in ("arial", "times", "cour", "verdana", "georgia"):
            for tam in (26, 32):
                for s in range(n):
                    cfg.append((ncol, fu, tam, 100 * ncol + s))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--perfil", default="auto")
    a = ap.parse_args()
    from legereocr import Legere
    import tempfile
    tmpd = Path(tempfile.mkdtemp(prefix="just_"))
    with Legere(perfil=a.perfil) as leg:
        res = correr(configs_default(a.n), leg, tmpd)
    for ncol in (1, 2, 3):
        sub = [r for r in res if r["ncol"] == ncol]
        print(ncol, "cols  CER medio", round(sum(r["cer"] for r in sub) / len(sub), 4),
              " _:", sum(r["guion_bajo"] for r in sub), " lin gt/ocr:", sum(r["lineas_gt"] for r in sub),
              sum(r["lineas_ocr"] for r in sub), " pal gt/ocr:", sum(r["pal_gt"] for r in sub),
              sum(r["pal_ocr"] for r in sub))
    print("global CER", round(sum(r["cer"] for r in res) / len(res), 4))
    if a.salida:
        Path(a.salida).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
