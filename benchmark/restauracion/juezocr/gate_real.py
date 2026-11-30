r"""Compuerta de borrosidad (SIN OCR) sobre imagenes reales: falsos positivos y tiempo por pagina. SOLO imprime conteos y metricas agregadas;
guarda por pagina (fuente, indice, medios, sigma_borde, anisotropia, banderas) en un JSONL que debe quedar FUERA del repo (no lleva nombres ni
rutas, solo la fuente y el orden).
Variables: LEGERE_CORPUS_REAL (PDF/imagenes reales, solo lectura), LEGERE_DESCARGAS (descargas publicas: cord_v2*, wildreceipt_verif,
xfund_x, doclaynet/muestra300, smartdoc_qa).
Uso: python -I -X utf8 gate_real.py --salida g.jsonl [--fuentes real,cord,wr,dln,xfund,smartdoc] [--max N]"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("LEGERE_ARENA", "0")
from legereocr.pre import deconvolucion as D, desenfoque as DS  # noqa: E402

EXT = {".jpg", ".jpeg", ".png"}


def archivos(carpeta: Path):
    for f in sorted(carpeta.rglob("*")):
        if f.is_file() and f.suffix.lower() in EXT:
            yield lambda f=f: __import__("legereocr.ingesta.imagenes", fromlist=["x"]).leer_imagen(f)


def fuente_real(raiz: Path):
    from legereocr.ingesta.pdf import iterar_paginas_pdf
    for f in sorted(raiz.rglob("*")):
        if not f.is_file():
            continue
        if f.suffix.lower() == ".pdf":
            try:
                for p in iterar_paginas_pdf(f):
                    yield p.cargar_imagen
            except Exception:                                                  # noqa: BLE001  (cifrado, corrupto)
                continue
        elif f.suffix.lower() in EXT:
            yield lambda f=f: __import__("legereocr.ingesta.imagenes", fromlist=["x"]).leer_imagen(f)


def fuente_cord(descargas: Path):
    import pyarrow.parquet as pq
    for carpeta in ("cord_v2", "cord_v2_ajuste", "cord_v2_train"):
        for ruta in sorted((descargas / carpeta).glob("*.parquet")):
            pf = pq.ParquetFile(ruta)
            for lote in pf.iter_batches(batch_size=16, columns=["image"]):
                for fila in lote.to_pylist():
                    b = fila["image"]["bytes"]
                    yield lambda b=b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def medir(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t0 = time.perf_counter()
    cal, med, d = DS.es_borrosa(g)
    t_es = time.perf_counter() - t0
    t0 = time.perf_counter()
    f = min(1.0, D.LADO_TRABAJO / max(g.shape))
    gt = g if f >= 1.0 else cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    wt = D.a_w(gt)
    c = D.compuerta(wt, gt)
    t_comp = time.perf_counter() - t0
    return {"alto": g.shape[0], "ancho": g.shape[1], "calibrada": bool(cal), "medios": round(float(med), 3), "motivo": d.get("motivo"),
            "propia": bool(c["propia"]), "abre": bool(c["abre"]), "sigma_borde": c["sigma_borde"], "anisotropia": c["anisotropia"],
            "t_es_borrosa": round(t_es, 4), "t_compuerta": round(t_comp, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--fuentes", default="real,cord,wr,dln,xfund,smartdoc")
    ap.add_argument("--max", type=int, default=0, help="tope por fuente (0 = todas)")
    a = ap.parse_args()
    real = os.environ.get("LEGERE_CORPUS_REAL")
    cu = Path(os.environ.get("LEGERE_DESCARGAS", ""))
    gens = {
        "real": lambda: fuente_real(Path(real)) if real else iter(()),
        "cord": lambda: fuente_cord(cu),
        "wr": lambda: archivos(cu / "wildreceipt_verif" / "ext"),
        "dln": lambda: archivos(cu / "doclaynet" / "muestra300"),
        "xfund": lambda: archivos(cu / "xfund_x"),
        "smartdoc": lambda: archivos(cu / "smartdoc_qa" / "img"),
    }
    hechos = {}
    if a.salida.exists():
        for l in a.salida.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            hechos[r["fuente"]] = max(hechos.get(r["fuente"], -1), r["i"])
    with a.salida.open("a", encoding="utf-8") as fh:
        for fu in a.fuentes.split(","):
            for i, cargar in enumerate(gens[fu]()):
                if a.max and i >= a.max:
                    break
                if i <= hechos.get(fu, -1):
                    continue
                try:
                    img = cargar()
                    r = medir(img)
                except Exception as e:                                             # noqa: BLE001
                    r = {"error": type(e).__name__}
                r.update(fuente=fu, i=i)
                fh.write(json.dumps(r) + "\n")
                fh.flush()
            print("fuente", fu, "lista", flush=True)


if __name__ == "__main__":
    main()
