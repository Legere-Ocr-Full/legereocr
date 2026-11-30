"""Firmas visuales en paginas REALES (solo lectura): por que ninguna sale en `si` y que criterio las separaria.

Corre `firmas_visuales` sobre las ultimas paginas de los PDF del corpus (ruta por LEGERE_CORPUS_REAL, carpetas
separadas por «;»), y para cada rotulo guarda rasgos de la zona (tinta sin explicar, figuras por clase, lecturas
cortas, area de la figura firma mas cercana) en un JSON FUERA del repo, mas montajes de recortes para etiquetar a ojo.
En consola y en el informe solo conteos.

  firmas_real.py correr --salida DIR [--max-pdfs 120] [--ultimas 2]
  firmas_real.py conteos --salida DIR [--etiquetas et.json]     (et.json: {"id": "firmado"|"vacio"|"ambiguo"})
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def correr(salida, max_pdfs, ultimas):
    sys.path.insert(0, str(RAIZ))
    os.environ.setdefault("LEGERE_MODELOS", str(RAIZ / "modelos"))
    import numpy as np
    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw
    from legereocr import Legere, firmado as fm
    carpetas = [p for p in os.environ.get("LEGERE_CORPUS_REAL", "").split(";") if p]
    if not carpetas:
        raise SystemExit("defina LEGERE_CORPUS_REAL")
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(p for c in carpetas for p in Path(c).rglob("*.pdf"))
    random.Random(135000).shuffle(pdfs)
    leg = Legere(firmas_visuales=True, sellos=True)
    rx_rot = fm.rotulos_efectivos()
    filas, recortes, n_pdf, n_pag = [], [], 0, 0
    for ruta in pdfs[:max_pdfs]:
        try:
            d = pdfium.PdfDocument(str(ruta))
            total = len(d)
            if total == 0:
                continue
            doc = leg.analizar(ruta, paginas=slice(max(0, total - ultimas), total), relaciones=False)
            n_pdf += 1
            for p in doc.paginas:
                n_pag += 1
                fv = p.diagnostico.get("firmas_visuales")
                if not fv or not fv.get("rotulos"):
                    continue
                pg = d[p.indice]
                img = pg.render(scale=p.ancho / pg.get_width()).to_pil().convert("RGB")
                gris = np.asarray(img.convert("L"))
                figs = fm.analizar_figuras(p, np.asarray(img)[:, :, ::-1], modelos_dir=str(RAIZ / "modelos"))[0]
                clases = Counter(f.clase for f in figs)
                for r in fv["rotulos"]:
                    x0, y0, x1, y1 = r["caja"]
                    h = max(1, y1 - y0)
                    arriba = (x0 - 2 * h, y0 - 8 * h, min(p.ancho, max(x1, x0 + 10 * h) + .35 * p.ancho), y1)
                    derecha = (x1, y0 - 2 * h, min(p.ancho, x1 + .35 * p.ancho), y1 + 2 * h)
                    cajas = [ln.caja for ln in p.lineas if ln.texto.strip() and tuple(ln.caja) != tuple(r["caja"])]
                    tinta = max(fm._tinta_sin_explicar(gris, arriba, cajas), fm._tinta_sin_explicar(gris, derecha, cajas))
                    cortas = [ln for ln in p.lineas if tuple(ln.caja) != tuple(r["caja"]) and fm._parece_garabato(ln)
                              and (fm._dentro(fm._centro(ln.caja), arriba) or fm._dentro(fm._centro(ln.caja), derecha))]
                    otras = [f for f in figs if f.clase not in ("firma", "sello")
                             and (fm._dentro(fm._centro(f.caja), arriba) or fm._dentro(fm._centro(f.caja), derecha))]
                    en_zona = [f for f in figs if fm._dentro(fm._centro(f.caja), arriba) or fm._dentro(fm._centro(f.caja), derecha)]
                    caja_f = None
                    if r["figura"] is not None:
                        fr = fv["figuras"][r["figura"]]["caja"]
                        caja_f = [(fr[2] - fr[0]) / h, (fr[3] - fr[1]) / h]
                    box = tuple(int(max(0, v)) for v in (arriba[0], arriba[1], derecha[2], derecha[3]))
                    recortes.append((len(recortes), r["estado"], img.crop(box)))
                    filas.append(dict(id=len(recortes) - 1, estado=r["estado"], tinta=round(tinta, 4), n_cortas=len(cortas),
                                      n_otras=len(otras), n_figs_zona=len(en_zona), caja_figura_en_h=caja_f,
                                      clases_pagina=dict(clases), paginas_con_sello=int(clases.get("sello", 0) > 0)))
            d.close()
        except Exception as exc:                                    # noqa: BLE001
            print("error", type(exc).__name__, flush=True)
    for k in range(0, len(recortes), 6):
        lienzo = Image.new("RGB", (1500, 3 * 330), "white")
        dr = ImageDraw.Draw(lienzo)
        for j, (i, est, cr) in enumerate(recortes[k:k + 6]):
            cr = cr.copy()
            cr.thumbnail((740, 300))
            x, y = (j % 2) * 750, (j // 2) * 330
            lienzo.paste(cr, (x + 5, y + 25))
            dr.text((x + 5, y + 5), f"#{i}", fill=(200, 0, 0))
            dr.rectangle([x, y, x + 748, y + 328], outline=(150, 150, 150))
        lienzo.save(salida / f"montaje_{k // 6:02d}.png")
    (salida / "filas.json").write_text(json.dumps(filas))
    print(f"PDFs {n_pdf}, paginas {n_pag}, rotulos {len(filas)}:", dict(Counter(f['estado'] for f in filas)))


def conteos(salida, etiquetas):
    filas = json.loads((Path(salida) / "filas.json").read_text())
    print("estados:", dict(Counter(f["estado"] for f in filas)))
    print("con tinta >= 0.012:", sum(f["tinta"] >= .012 for f in filas), "| con lectura corta en zona:",
          sum(f["n_cortas"] > 0 for f in filas), "| con otra figura en zona:", sum(f["n_otras"] > 0 for f in filas))
    if etiquetas:
        et = json.loads(Path(etiquetas).read_text())
        tab = Counter((f["estado"], et.get(str(f["id"]), "?")) for f in filas)
        print("estado x etiqueta:", {f"{a}/{b}": n for (a, b), n in sorted(tab.items())})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["correr", "conteos"])
    ap.add_argument("--salida", required=True)
    ap.add_argument("--max-pdfs", type=int, default=120)
    ap.add_argument("--ultimas", type=int, default=2)
    ap.add_argument("--etiquetas")
    a = ap.parse_args()
    correr(a.salida, a.max_pdfs, a.ultimas) if a.modo == "correr" else conteos(a.salida, a.etiquetas)
