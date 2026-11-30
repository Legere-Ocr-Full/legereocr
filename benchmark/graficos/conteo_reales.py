"""Experimento decisivo 1: cuántas cajas ``chart`` hay en documentos reales.

    python benchmark/graficos/conteo_reales.py omni --salida CARPETA_FUERA_DEL_REPO
    python benchmark/graficos/conteo_reales.py real  --salida CARPETA_FUERA_DEL_REPO

- ``omni``: las páginas de OmniDocBench que hay en local (``LEGERE_OMNI_BASE`` o benchmark/externos/datos/omnidocbench).
- ``real``: corpus real A (``LEGERE_CORPUS_REAL``, SOLO LECTURA; PDF a ~110 dpi con pdfium).

Detecta con PP-DocLayout-S (el layout de Legere) y cuenta por clase; recorta cada caja ``chart`` (y ``image`` en ``image/``) a
``--salida/<fuente>/NNN.jpg`` para revisarlas a ojo (esa carpeta queda FUERA del repo y no se versiona).
En el repo solo van conteos: ``cache/conteo_<fuente>.json``. La revisión a ojo se anota luego en
``cache/revision_<fuente>.json`` con ``revisar.py`` (solo conteos: imprime valores / no / no es gráfico).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))


def paginas_omni():
    base = Path(os.environ.get("LEGERE_OMNI_BASE") or RAIZ / "benchmark" / "externos" / "datos" / "omnidocbench")
    for p in sorted((base / "images").glob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            yield p.name, cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def paginas_real(dpi: int = 110):
    import pypdfium2 as pdfium
    base = Path(os.environ["LEGERE_CORPUS_REAL"])
    for k, p in enumerate(sorted(x for x in base.rglob("*") if x.is_file())):
        if p.suffix.lower() == ".pdf":
            try:
                doc = pdfium.PdfDocument(str(p))
            except Exception:
                yield f"doc{k:02d}-error", None
                continue
            for i in range(len(doc)):
                bm = doc[i].render(scale=dpi / 72).to_numpy()
                yield f"doc{k:02d}-p{i:03d}", cv2.cvtColor(np.ascontiguousarray(bm[..., :3]), cv2.COLOR_RGB2BGR)
            doc.close()
        elif p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            yield f"doc{k:02d}-img", cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    from legereocr.tablas.detector import DetectorLayout
    ap = argparse.ArgumentParser()
    ap.add_argument("fuente", choices=["omni", "real"])
    ap.add_argument("--salida", required=True)
    ap.add_argument("--umbral", type=float, default=0.5)
    a = ap.parse_args()
    modelos = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    det = DetectorLayout(modelos / "pp_doclayout_s.onnx")
    carpeta = Path(a.salida) / a.fuente
    carpeta.mkdir(parents=True, exist_ok=True)
    gen = paginas_omni() if a.fuente == "omni" else paginas_real()
    clases, n_pag, n_err = Counter(), 0, 0
    por_pagina: list[int] = []
    cajas = n_img = 0
    for nombre, img in gen:
        if img is None:
            n_err += 1
            continue
        n_pag += 1
        regs = det.regiones(img, a.umbral)
        clases.update(r.clase for r in regs)
        ch = [r for r in regs if r.clase == "chart"]
        por_pagina.append(len(ch))
        for r in ch:
            x0, y0, x1, y1 = (int(v) for v in r.caja)
            cv2.imwrite(str(carpeta / f"{cajas:03d}.jpg"), img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 85])
            cajas += 1
        for r in (r for r in regs if r.clase == "image"):
            x0, y0, x1, y1 = (int(v) for v in r.caja)
            (carpeta / "image").mkdir(exist_ok=True)
            cv2.imwrite(str(carpeta / "image" / f"{n_img:03d}.jpg"), img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 85])
            n_img += 1
    res = {"fuente": a.fuente, "paginas": n_pag, "no_abiertos": n_err, "umbral": a.umbral,
           "cajas_chart": cajas, "cajas_image": n_img, "paginas_con_chart": sum(1 for c in por_pagina if c),
           "clases": dict(clases.most_common())}
    (AQUI / "cache").mkdir(exist_ok=True)
    (AQUI / "cache" / f"conteo_{a.fuente}.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
