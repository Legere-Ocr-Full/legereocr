"""Banco SINTETICO con verdad para verificar `LEGERE_MONO_PASO` (semilla 3200).

Para cada familia monoespaciada del paquete de fuentes y una muestra IGUAL de proporcionales (la mitad estrechas o
condensadas) dibuja un bloque de prosa, un ticket y un formulario, en cuatro variantes (limpia grande, limpia chica,
foto, borrosa). La verdad es `isFixedPitch` de la tabla `post` o anchos de avance iguales (a, i, m, W), leida del archivo.

Uso:  LEGERE_FUE2_COMPLETO=<carpeta del paquete> python monoverif_sintetico.py <salida> [--solo-lista]
Escribe <salida>/img/*.png|jpg y <salida>/manifiesto.json (id, familia, tipo, variante, mono). Texto inventado.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

SEMILLA = int(os.environ.get("MONOVERIF_SEMILLA", "3200"))
RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
PAQ = Path(os.environ["LEGERE_FUE2_COMPLETO"])
MANIFIESTO = Path(os.environ["LEGERE_FUE2_MANIFIESTO"])

PAL = ("acuerdo proyecto resultado analisis metodo informe sistema proceso cantidad valor periodo entrega revision documento "
       "articulo seccion tabla figura modelo datos medida prueba muestra control fecha nombre direccion telefono total "
       "descripcion unidad precio contrato servicio objeto plazo the results method system process value report section "
       "network layer output input feature error accuracy baseline paper study Maria Jose Pedro Bogota Medellin Colombia "
       "Universidad Facultad Ingenieria cliente factura pago entrega almacen pedido producto").split()
ART = ("Arroz", "Leche entera", "Pan tajado", "Aceite", "Huevos x12", "Azucar", "Cafe molido", "Jabon", "Atun lata", "Queso", "Pollo", "Papel higienico")


def verdad_mono(ruta: Path) -> bool:
    f = TTFont(str(ruta), fontNumber=0, lazy=True)
    if f["post"].isFixedPitch:
        return True
    cm, hm = f.getBestCmap(), f["hmtx"]
    try:
        anchos = {hm[cm[ord(c)]][0] for c in "aimWl"}
    except KeyError:
        return False
    return len(anchos) == 1


def ejes(ruta: Path):
    f = TTFont(str(ruta), fontNumber=0, lazy=True)
    return [(a.axisTag, a.minValue, a.defaultValue, a.maxValue) for a in f["fvar"].axes] if "fvar" in f else []


def cargar(ruta: Path, px: int, estrecha: bool):
    ft = ImageFont.truetype(str(ruta), px)
    ex = ejes(ruta)
    if ex:
        vals = [(mn if (t == "wdth" and estrecha) else d) for t, mn, d, mx in ex]
        try:
            ft.set_variation_by_axes(vals)
        except Exception:
            pass
    return ft


def oraciones(r: random.Random, n: int) -> str:
    return " ".join(" ".join(r.choice(PAL) for _ in range(r.randint(8, 16))).capitalize() + "." for _ in range(n))


def ajustar(d, texto, ft, ancho):
    res, ln = [], ""
    for w in texto.split():
        t = (ln + " " + w).strip()
        if d.textlength(t, font=ft) <= ancho:
            ln = t
        else:
            res.append(ln)
            ln = w
    if ln:
        res.append(ln)
    return res


def prosa(r, ft, px, W=1240, H=1754):
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    y = 110
    d.text((100, y), oraciones(r, 1)[:42].upper(), font=ft, fill=0)
    y += int(px * 2.6)
    for _ in range(40):
        for l in ajustar(d, oraciones(r, r.randint(3, 6)), ft, W - 200):
            if y > H - 120:
                break
            d.text((100, y), l, font=ft, fill=0)
            y += int(px * 1.35)
        y += int(px * 0.7)
    return im


def ticket(r, ft, px, W=640, H=1100):
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    y = 40
    for t in ("TIENDA " + r.choice(PAL).upper(), "NIT 900123456-7", "FACTURA " + str(r.randint(1000, 9999)), "-" * 28):
        d.text(((W - d.textlength(t, font=ft)) / 2, y), t, font=ft, fill=0)
        y += int(px * 1.5)
    total = 0
    for _ in range(14):
        a = r.choice(ART) + " " + r.choice(PAL)
        p = r.randint(1, 90) * 100
        total += p
        d.text((30, y), a[:22], font=ft, fill=0)
        s = f"{p:,}".replace(",", ".")
        d.text((W - 30 - d.textlength(s, font=ft), y), s, font=ft, fill=0)
        y += int(px * 1.5)
    for t, v in (("SUBTOTAL", total), ("TOTAL A PAGAR", total)):
        d.text((30, y), t, font=ft, fill=0)
        s = f"{v:,}".replace(",", ".")
        d.text((W - 30 - d.textlength(s, font=ft), y), s, font=ft, fill=0)
        y += int(px * 1.5)
    d.text((30, y + 20), "Gracias por su compra " + r.choice(PAL), font=ft, fill=0)
    return im


def formulario(r, ft, px, W=1240, H=1754):
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    d.text((100, 100), "FORMULARIO DE " + r.choice(PAL).upper(), font=ft, fill=0)
    y = 100 + int(px * 3)
    rot = ("Nombre completo", "Direccion", "Telefono", "Ciudad", "Fecha de entrega", "Cantidad", "Valor total", "Observaciones",
           "Cliente", "Referencia", "Responsable", "Cargo")
    for i, e in enumerate(rot * 2):
        x = 100 if i % 2 == 0 else 660
        d.text((x, y), e + ":", font=ft, fill=0)
        xl = x + d.textlength(e + ": ", font=ft)
        v = r.choice(PAL).capitalize() + " " + str(r.randint(10, 9999))
        d.text((xl + 8, y), v, font=ft, fill=0)
        d.line((xl, y + px + 6, x + 500, y + px + 6), fill=90, width=1)
        if i % 2 == 1:
            y += int(px * 2.2)
    return im


def degradar(im: Image.Image, modo: str, r: random.Random):
    a = np.asarray(im.convert("L"), np.uint8)
    if modo == "limpia":
        return a, "png"
    h, w = a.shape
    if modo == "foto":
        ang = r.uniform(-0.8, 0.8)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        a = cv2.warpAffine(a, M, (w, h), borderValue=235)
        g = np.linspace(0.78, 1.0, w)[None, :] * np.linspace(0.9, 1.0, h)[:, None]
        a = np.clip(a.astype(np.float32) * g * 0.93 + 8, 0, 255)
        a = a + np.random.default_rng(SEMILLA + w).normal(0, 6, a.shape)
        a = cv2.GaussianBlur(np.clip(a, 0, 255).astype(np.uint8), (0, 0), 0.8)
        return a, "jpg"
    a = cv2.GaussianBlur(a, (0, 0), 1.7)
    a = cv2.resize(cv2.resize(a, (int(w * 0.7), int(h * 0.7)), interpolation=cv2.INTER_AREA), (w, h))
    a = np.clip(a.astype(np.float32) + np.random.default_rng(SEMILLA + h).normal(0, 4, a.shape), 0, 255).astype(np.uint8)
    return a, "jpg"


def elegir():
    r = random.Random(SEMILLA)
    ents = [e for e in json.load(open(MANIFIESTO, encoding="utf8"))["entradas"]
            if e["estilo"] == "Regular" and not e["cursiva"]]
    # una cara por familia; dentro de una familia, el archivo regular
    por_fam = {}
    for e in ents:
        por_fam.setdefault(e["familia"], e)
    mono, prop, estr = [], [], []
    for fam, e in sorted(por_fam.items()):
        ruta = PAQ / e["archivo"]
        if not ruta.exists():
            continue
        try:
            m = verdad_mono(ruta)
        except Exception:
            continue
        ex = ejes(ruta)
        angosta = any(t == "wdth" and mn < 90 for t, mn, d, mx in ex) or any(
            s in fam.lower() for s in ("narrow", "condensed", "cond", "compress", "abel", "anton", "oswald", "bebas"))
        (mono if m else (estr if angosta else prop)).append((fam, e["archivo"], m, angosta, False))
    # estrechas por eje wdth: extra
    for fam, e in sorted(por_fam.items()):
        ruta = PAQ / e["archivo"]
        if ruta.exists() and any(t == "wdth" and mn < 90 for t, mn, d, mx in ejes(ruta)) and not verdad_mono(ruta):
            estr.append((fam + " [wdth min]", e["archivo"], False, True, True))
    n = len(mono)
    r.shuffle(prop)
    r.shuffle(estr)
    sel = mono + estr[: (n + 1) // 2] + prop[: n - min(len(estr), (n + 1) // 2)]
    return sel


def main():
    out = Path(sys.argv[1])
    sel = elegir()
    if "--solo-lista" in sys.argv:
        for s in sel:
            print(s[0], "MONO" if s[2] else ("estrecha" if s[3] else "prop"))
        print(len(sel), sum(1 for s in sel if s[2]))
        return
    (out / "img").mkdir(parents=True, exist_ok=True)
    r = random.Random(SEMILLA)
    man = []
    VAR = (("limpia", 26), ("limpia", 18), ("foto", 22), ("borrosa", 22))
    for fam, arch, m, angosta, por_eje in sel:
        for tipo, fn, anchopx in (("prosa", prosa, None), ("ticket", ticket, None), ("form", formulario, None)):
            for vi, (modo, px) in enumerate(VAR):
                ft = cargar(PAQ / arch, px, por_eje)
                rr = random.Random(f"{SEMILLA}{fam}{tipo}{vi}")
                im = fn(rr, ft, px)
                a, ext = degradar(im, modo, rr)
                ident = f"{fam.replace(' ', '').replace('[', '').replace(']', '')}_{tipo}_{vi}"
                ruta = out / "img" / f"{ident}.{ext}"
                cv2.imencode("." + ext, a, [cv2.IMWRITE_JPEG_QUALITY, 60] if ext == "jpg" else [])[1].tofile(str(ruta))
                man.append({"id": ident, "familia": fam, "tipo": tipo, "variante": modo, "px": px, "mono": bool(m),
                            "estrecha": bool(angosta), "imagen": str(ruta)})
    json.dump(man, open(out / "manifiesto.json", "w", encoding="utf8"))
    print(len(man), "paginas")


if __name__ == "__main__":
    main()
