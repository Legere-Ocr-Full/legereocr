"""Banco ADVERSARIO sintetico de orden y lectura (generador independiente de banco.py).

Casos donde el cambio de "partir cajas en huecos anchos" + "renglon de 3 alturas" puede romper el orden:
  * cols:  2 y 3 columnas justificadas con medianil ANGOSTO (1.5, 2 y 3 alturas del cuerpo de letra);
  * form:  formularios etiqueta -> valor con hueco de 2, 3 y 5 alturas (2 pares por renglon);
  * tabla: tablas SIN rayas de 3 a 5 columnas con huecos de 2, 3 y 4 alturas;
  * plano: una columna sin justificar (control; Courier incluida);
  * letra de 8, 10 y 12 pt a 150 y 300 dpi; Arial, Times y Courier (monoespaciada).
Metricas por pagina: CER sensible al orden, CER de bolsa de palabras (sin orden) y numero de lineas. Todo el texto es
sintetico. Uso:

  python -I benchmark/justificado/adversario.py correr SALIDA.json [--paquete DIR] [--modelos DIR] [--perfil equilibrado]
                                                [--familia cols|form|tabla] [--paso N]
  python -I benchmark/justificado/adversario.py comparar ANTES.json DESPUES.json   (IC95 pareado, bootstrap 2000x)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

VOCAB = ("Quarterly revenue north region maintenance schedule 4,215 invoice Orlando shipment delivered "
         "reviewed approved pending cargo Lima 2026 warehouse inventory supplier Harvest notice budget "
         "counter window paper station Garden office forward filed policy Delta 87 clerk record Monday "
         "yellow market planned signed 1,090 report Tribunal minutes window travel Section 12 amount "
         "balance refund Valley owner mailing public county Order unit pallet access Harbor lines "
         "transfer sample normal annual closed Spring").split()
ETIQUETAS = ("Nombre", "Cargo", "Ciudad", "Fecha", "Total", "Oficina", "Estado", "Codigo", "Turno", "Zona",
             "Plazo", "Cuenta")
FUENTES = {"arial": "arial.ttf", "times": "times.ttf", "cour": "cour.ttf"}


def _fuente(nombre: str, px: int):
    from PIL import ImageFont
    return ImageFont.truetype(f"C:/Windows/Fonts/{FUENTES[nombre]}", px)


def _ancho(f, s: str) -> int:
    return int(round(f.getlength(s)))


def _lienzo(dpi: int):
    from PIL import Image, ImageDraw
    w, h = int(8.5 * dpi), int(11 * dpi)
    img = Image.new("L", (w, h), 255)
    return img, ImageDraw.Draw(img), w, h


def _palabras(rng: random.Random, n: int) -> list[str]:
    return [rng.choice(VOCAB) for _ in range(n)]


def pagina_cols(ncol, gutter_k, fuente, pt, dpi, semilla):
    rng = random.Random(semilla)
    img, d, W, H = _lienzo(dpi)
    px = round(pt * dpi / 72)
    f = _fuente(fuente, px)
    margen = int(0.9 * dpi)
    gut = int(round(gutter_k * px))
    cw = (W - 2 * margen - gut * (ncol - 1)) // ncol
    paso = int(px * 1.4)
    espacio = max(1, _ancho(f, " "))
    cols = []
    for k in range(ncol):
        x0 = margen + k * (cw + gut)
        y, pal, lineas = margen, _palabras(rng, 4000), []
        i = 0
        while y + paso < H - margen and i < len(pal):
            fila, ancho_f = [], 0
            while i < len(pal):
                w = _ancho(f, pal[i])
                nuevo = ancho_f + (espacio if fila else 0) + w
                if fila and nuevo > cw:
                    break
                fila.append(pal[i])
                ancho_f = nuevo
                i += 1
            if len(fila) > 1 and i < len(pal):
                libre = cw - sum(_ancho(f, p) for p in fila)
                huecos = len(fila) - 1
                base, resto = divmod(libre, huecos)
                x = x0
                for j, p in enumerate(fila):
                    d.text((x, y), p, font=f, fill=0)
                    x += _ancho(f, p) + base + (1 if j < resto else 0)
            else:
                x = x0
                for p in fila:
                    d.text((x, y), p, font=f, fill=0)
                    x += _ancho(f, p) + espacio
            lineas.append(" ".join(fila))
            y += paso
        cols.append("\n".join(lineas))
    return img, "\n".join(cols)


def pagina_plano(fuente, pt, dpi, semilla):
    """Una columna, texto corrido SIN justificar (espacio normal de la fuente): control de que no se parta de mas."""
    rng = random.Random(semilla)
    img, d, W, H = _lienzo(dpi)
    px = round(pt * dpi / 72)
    f = _fuente(fuente, px)
    margen = int(0.9 * dpi)
    cw, paso, espacio = W - 2 * margen, int(px * 1.4), max(1, _ancho(f, " "))
    pal, i, y, lineas = _palabras(rng, 4000), 0, margen, []
    while y + paso < H - margen:
        fila, ancho_f = [], 0
        while i < len(pal):
            nuevo = ancho_f + (espacio if fila else 0) + _ancho(f, pal[i])
            if fila and nuevo > cw:
                break
            fila.append(pal[i])
            ancho_f = nuevo
            i += 1
        d.text((margen, y), " ".join(fila), font=f, fill=0)
        lineas.append(" ".join(fila))
        y += paso
    return img, "\n".join(lineas)


def pagina_form(gap_k, fuente, pt, dpi, semilla):
    """Renglones 'Etiqueta: valor' + hueco de gap_k alturas + 'Etiqueta: valor' (2 pares por renglon)."""
    rng = random.Random(semilla)
    img, d, W, H = _lienzo(dpi)
    px = round(pt * dpi / 72)
    f = _fuente(fuente, px)
    margen = int(0.9 * dpi)
    paso = int(px * 2.0)
    gap = int(round(gap_k * px))
    gt, y = [], margen
    while y + paso < H - margen:
        x = margen
        fila = []
        for _ in range(2):
            et = rng.choice(ETIQUETAS) + ":"
            val = " ".join(_palabras(rng, rng.randint(1, 2)))
            d.text((x, y), et, font=f, fill=0)
            x += _ancho(f, et) + gap
            d.text((x, y), val, font=f, fill=0)
            x += _ancho(f, val) + gap * 3
            fila.append(et + " " + val)
        gt.append(" ".join(fila))
        y += paso
    return img, "\n".join(gt)


def pagina_tabla(ncol, gap_k, fuente, pt, dpi, semilla):
    rng = random.Random(semilla)
    img, d, W, H = _lienzo(dpi)
    px = round(pt * dpi / 72)
    f = _fuente(fuente, px)
    margen = int(0.9 * dpi)
    paso = int(px * 1.6)
    gap = int(round(gap_k * px))
    anchos = [max(_ancho(f, "Quarterly 4,215") for _ in range(1)) + rng.randint(0, px * 2) for _ in range(ncol)]
    gt, y = [], margen
    while y + paso < H - margen:
        x, fila = margen, []
        for c in range(ncol):
            celda = " ".join(_palabras(rng, rng.randint(1, 2)))
            d.text((x, y), celda, font=f, fill=0)
            x += anchos[c] + gap
            fila.append(celda)
        gt.append(" ".join(fila))
        y += paso
    return img, "\n".join(gt)


def configuraciones(familia: str | None = None):
    cfg = []
    for dpi in (150, 300):
        for pt in (8, 10, 12):
            for fu in ("arial", "times", "cour"):
                for nc in (2, 3):
                    for g in (1.5, 2.0, 3.0):
                        cfg.append(("cols", dict(ncol=nc, gutter_k=g, fuente=fu, pt=pt, dpi=dpi)))
            for fu in ("arial", "cour"):
                for g in (2.0, 3.0, 5.0):
                    cfg.append(("form", dict(gap_k=g, fuente=fu, pt=pt, dpi=dpi)))
                for g in (2.0, 3.0, 4.0):
                    cfg.append(("tabla", dict(ncol=3 + (int(g) % 3), gap_k=g, fuente=fu, pt=pt, dpi=dpi)))
    for dpi in (150, 300):
        for pt in (8, 10, 12):
            for fu in ("arial", "times", "cour"):
                cfg.append(("plano", dict(fuente=fu, pt=pt, dpi=dpi)))
    return [c for c in cfg if familia in (None, c[0])]


def generar(fam, kw, semilla):
    return {"cols": pagina_cols, "plano": pagina_plano, "form": pagina_form, "tabla": pagina_tabla}[fam](**kw, semilla=semilla)


def cer(ref: str, hip: str) -> float:
    from rapidfuzz.distance import Levenshtein
    r, h = " ".join(ref.split()), " ".join(hip.split())
    return Levenshtein.distance(r, h) / max(1, len(r))


def cer_bolsa(ref: str, hip: str) -> float:
    """Error de palabras SIN orden: (faltan + sobran) / palabras del GT."""
    a, b = Counter(ref.split()), Counter(hip.split())
    return (sum((a - b).values()) + sum((b - a).values())) / max(1, sum(a.values()))


def correr(a) -> int:
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS_DIR"]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    if a.paquete:
        sys.path.insert(0, str(Path(a.paquete).resolve()))
    from legereocr import Legere
    import legereocr
    print("paquete:", Path(legereocr.__file__).parent, flush=True)
    kw = {"perfil": a.perfil}
    if a.modelos:
        kw["modelos_dir"] = str(a.modelos)
    todas = configuraciones()
    cfg = [(i, c) for i, c in enumerate(todas) if c[0] == (a.familia or c[0])][:: a.paso]
    res, tmp = [], Path(tempfile.mkdtemp(prefix="adv_"))
    with Legere(**kw) as leg:
        for n, (i0, (fam, k)) in enumerate(cfg):
            img, gt = generar(fam, k, 1000 + i0)
            ruta = tmp / "p.png"
            img.save(ruta)
            doc = leg.analizar(str(ruta))
            lineas = doc.paginas[0].lineas
            hip = "\n".join(l.texto for l in lineas)
            res.append({"id": f"{fam}|" + "|".join(f"{x}={y}" for x, y in k.items()), "fam": fam, **k,
                        "cer": cer(gt, hip), "bolsa": cer_bolsa(gt, hip), "n_lineas": len(lineas),
                        "guion_bajo": hip.count("_")})
            print(f"  {n + 1}/{len(cfg)}", flush=True) if (n + 1) % 20 == 0 else None
    Path(a.salida).write_text(json.dumps(res), encoding="utf-8")
    return 0


def _ic(delta, n=2000):
    import numpy as np
    d = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(42)
    med = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def comparar(a) -> int:
    A = {r["id"]: r for r in json.loads(Path(a.antes).read_text(encoding="utf-8"))}
    B = {r["id"]: r for r in json.loads(Path(a.despues).read_text(encoding="utf-8"))}
    ids = [i for i in A if i in B]

    def fila(nombre, sel):
        x = [i for i in ids if sel(A[i])]
        if not x:
            return
        for met in ("cer", "bolsa"):
            ma = sum(A[i][met] for i in x) / len(x)
            mb = sum(B[i][met] for i in x) / len(x)
            m, lo, hi = _ic([B[i][met] - A[i][met] for i in x])
            sig = "S" if (lo > 0 or hi < 0) else "ns"
            print(f"{nombre:28s} n={len(x):3d} {met:5s} antes {ma:.4f} despues {mb:.4f}  delta {m:+.4f} [{lo:+.4f},{hi:+.4f}] {sig}")

    fila("TODO", lambda r: True)
    for fam in ("cols", "plano", "form", "tabla"):
        fila(fam, lambda r, f=fam: r["fam"] == f)
    for nc in (2, 3):
        for g in (1.5, 2.0, 3.0):
            fila(f"cols {nc}c medianil {g}", lambda r, nc=nc, g=g: r["fam"] == "cols" and r["ncol"] == nc and r["gutter_k"] == g)
    for fu in ("arial", "times", "cour"):
        fila(f"plano {fu}", lambda r, fu=fu: r["fam"] == "plano" and r["fuente"] == fu)
        fila(f"fuente {fu}", lambda r, fu=fu: r["fuente"] == fu)
    for dpi in (150, 300):
        for pt in (8, 10, 12):
            fila(f"{pt}pt {dpi}dpi", lambda r, pt=pt, dpi=dpi: r["pt"] == pt and r["dpi"] == dpi)
    for fam in ("form", "tabla"):
        for g in (2.0, 3.0, 4.0, 5.0):
            fila(f"{fam} gap {g}", lambda r, fam=fam, g=g: r["fam"] == fam and r["gap_k"] == g)
    peores = sorted(ids, key=lambda i: A[i]["cer"] - B[i]["cer"])[:8]
    print("\npeores (cer antes -> despues):")
    for i in peores:
        print(f"  {i}  {A[i]['cer']:.3f} -> {B[i]['cer']:.3f}   bolsa {A[i]['bolsa']:.3f} -> {B[i]['bolsa']:.3f}  lineas {A[i]['n_lineas']}->{B[i]['n_lineas']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("correr")
    c.add_argument("salida")
    c.add_argument("--paquete")
    c.add_argument("--modelos")
    c.add_argument("--perfil", default="equilibrado")
    c.add_argument("--familia", choices=["cols", "plano", "form", "tabla"])
    c.add_argument("--paso", type=int, default=1)
    k = sub.add_parser("comparar")
    k.add_argument("antes")
    k.add_argument("despues")
    a = ap.parse_args()
    return correr(a) if a.cmd == "correr" else comparar(a)


if __name__ == "__main__":
    sys.exit(main())
