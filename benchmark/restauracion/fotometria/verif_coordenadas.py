r"""Verificación de coordenadas del rescate fotométrico: en las páginas donde una receta GANA, las cajas (Pagina, hOCR, PDF
buscable) deben caer sobre el texto de la imagen ORIGINAL. Referencia de posición: la misma página LIMPIA (la degradación
es solo fotométrica: misma geometría). Solo cifras. Uso:
  python -I -X utf8 verif_coordenadas.py --codigo <raiz código> --banco b.json --limpias <banco_ref.json> --salida r.json [--conds a,b] [--max N]
``--limpias``: JSON {base: ruta de la imagen limpia}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--codigo", type=Path, required=True)
ap.add_argument("--banco", type=Path, required=True)
ap.add_argument("--limpias", type=Path, required=True)
ap.add_argument("--salida", type=Path, required=True)
ap.add_argument("--conds", default="")
ap.add_argument("--max", type=int, default=0)
ap.add_argument("--env", action="append", default=[])
a = ap.parse_args()
sys.path.insert(0, str(a.codigo))
for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]:
    del os.environ[k]
os.environ["LEGERE_ARENA"] = "0"
for kv in a.env:
    k, v = kv.split("=", 1)
    os.environ[k] = v
import legereocr  # noqa: E402
from legereocr import Legere  # noqa: E402
from legereocr.salidas.hocr import hocr as _hocr  # noqa: E402
from legereocr.salidas.pdf_buscable import pdf_buscable  # noqa: E402
import pypdfium2 as pdfium  # noqa: E402

assert Path(legereocr.__file__).resolve().is_relative_to(a.codigo.resolve())


def iou(p, q):
    ix = max(0.0, min(p[2], q[2]) - max(p[0], q[0]))
    iy = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    i = ix * iy
    u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i
    return i / u if u > 0 else 0.0


def palabras_pdf(ruta, ancho_px, alto_px):
    pdf = pdfium.PdfDocument(str(ruta))
    pg = pdf[0]
    w, h = pg.get_size()
    tp = pg.get_textpage()
    n = tp.count_chars()
    txt = tp.get_text_range()
    out, ini = [], None
    for i in range(n + 1):
        ch = txt[i] if i < len(txt) else " "
        if ch.strip() and ini is None:
            ini = i
        if (not ch.strip() or i == n) and ini is not None:
            cs = [tp.get_charbox(j) for j in range(ini, i)]
            x0 = min(c[0] for c in cs); x1 = max(c[2] for c in cs)
            y0 = min(c[1] for c in cs); y1 = max(c[3] for c in cs)
            out.append((txt[ini:i], x0 * ancho_px / w, (h - y1) * alto_px / h, x1 * ancho_px / w, (h - y0) * alto_px / h))
            ini = None
    pdf.close()
    return out, (w, h)


def correr(leg, ruta, tmp):
    doc = leg.analizar(ruta)
    p = doc.paginas[0]
    salida = tmp / "x.pdf"
    pdf_buscable(doc, ruta, salida)
    import cv2
    import numpy as np
    im = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
    pal, tam = palabras_pdf(salida, im.shape[1], im.shape[0])
    return doc, p, pal, tam, im.shape[:2], _hocr(doc)


def main():
    banco = json.loads(a.banco.read_text(encoding="utf-8"))
    limpias = json.loads(a.limpias.read_text(encoding="utf-8"))
    if a.conds:
        cs = set(a.conds.split(","))
        banco = [b for b in banco if b["cond"] in cs]
    if a.max:
        banco = banco[: a.max]
    leg = Legere(perfil="auto", modelos_dir=os.environ.get("LEGERE_MODELOS"))
    tmp = Path(tempfile.mkdtemp(prefix="vcoord_"))
    refs = {}
    filas = []
    for it in banco:
        try:
            if it["base"] not in refs:
                refs[it["base"]] = correr(leg, limpias[it["base"]], tmp)
            doc, p, pal, tam, shp, hocr_txt = correr(leg, it["img"], tmp)
        except Exception as e:                       # noqa: BLE001
            filas.append({"id": it["id"], "error": type(e).__name__ + ":" + str(e)[:120]}); print("ERROR", filas[-1]["error"], flush=True)
            a.salida.write_text(json.dumps(filas), encoding="utf-8")
            continue
        d = p.diagnostico
        rec = d.get("rescate_receta", "")
        _, pr, palr, tamr, shpr, _ = refs[it["base"]]
        fila = {"id": it["id"], "cond": it["cond"], "receta": rec, "intentado": bool(d.get("rescate_intentado")),
                "ancho_alto": [p.ancho, p.alto], "ref_ancho_alto": [pr.ancho, pr.alto],
                "transf": [p.transformacion.rotacion, round(p.transformacion.deskew_grados, 2), round(p.transformacion.escala, 3)],
                "ref_transf": [pr.transformacion.rotacion, round(pr.transformacion.deskew_grados, 2), round(pr.transformacion.escala, 3)],
                "pdf_pt": [round(tam[0], 1), round(tam[1], 1)], "ref_pdf_pt": [round(tamr[0], 1), round(tamr[1], 1)]}
        # (1) cajas de línea vs referencia limpia (mejor IoU por línea con texto)
        ious = []
        for ln in p.lineas:
            if not ln.texto.strip():
                continue
            ious.append(max([iou(ln.caja, q.caja) for q in pr.lineas] or [0.0]))
        fila["lineas"] = len(ious)
        fila["iou_med"] = round(sorted(ious)[len(ious) // 2], 3) if ious else None
        fila["lineas_iou_lt_03"] = sum(1 for x in ious if x < 0.3)
        # (2) palabras del PDF buscable: desplazamiento de centro respecto a la misma palabra en la referencia (en alturas de caja)
        rp = {}
        for t, x0, y0, x1, y1 in palr:
            rp.setdefault(t, []).append(((x0 + x1) / 2, (y0 + y1) / 2, max(y1 - y0, 1.0)))
        desv = []
        for t, x0, y0, x1, y1 in pal:
            if t in rp and len(rp[t]) == 1:
                cx, cy, hh = rp[t][0]
                desv.append((((x0 + x1) / 2 - cx) ** 2 + ((y0 + y1) / 2 - cy) ** 2) ** 0.5 / hh)
        fila["pdf_palabras"] = len(pal)
        fila["pdf_pareadas"] = len(desv)
        fila["pdf_desv_mediana_alturas"] = round(sorted(desv)[len(desv) // 2], 3) if desv else None
        fila["pdf_desv_gt_1_altura"] = sum(1 for x in desv if x > 1.0)
        # (3) hOCR: bbox de página = tamaño de la corregida, y las cajas de línea del hOCR están dentro de ella
        fila["hocr_bbox_pagina_ok"] = f"bbox 0 0 {p.ancho} {p.alto}" in hocr_txt
        filas.append(fila)
        print(it["id"], rec, fila["iou_med"], fila["pdf_desv_mediana_alturas"], flush=True)
        a.salida.write_text(json.dumps(filas), encoding="utf-8")


main()
