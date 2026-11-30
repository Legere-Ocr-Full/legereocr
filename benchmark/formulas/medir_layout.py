r"""¿Qué layout detecta las fórmulas? PP-DocLayout-S (clase ``formula``) vs PP-DocLayoutV3.

Sobre las páginas presentes de OmniDocBench compara las regiones de fórmula en bloque que propone cada
red con las ``equation_isolated`` del GT: recall y precisión a IoU 0.5, más el costo del layout por página.
V3 también marca ``inline_formula`` (se informa aparte: el GT de OmniDocBench no las trae como cajas).

    .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\medir_layout.py --v3 modelos\formulas\doclayoutv3\inference.onnx --salida r.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def emparejar(pred: list, gt: list, umbral: float = 0.5) -> tuple[int, int, int]:
    """(aciertos, falsos_positivos, falsos_negativos) con asignación voraz por IoU."""
    usados, ok = set(), 0
    for p in pred:
        mejor, j_mejor = 0.0, -1
        for j, g in enumerate(gt):
            if j in usados:
                continue
            v = iou(p, g)
            if v > mejor:
                mejor, j_mejor = v, j
        if mejor >= umbral:
            usados.add(j_mejor)
            ok += 1
    return ok, len(pred) - ok, len(gt) - ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", default=str(RAIZ / "benchmark/externos/datos/omnidocbench"))
    ap.add_argument("--v3", default="")
    ap.add_argument("--modelos", default=str(RAIZ / "modelos"))
    ap.add_argument("--salida", required=True)
    ap.add_argument("--umbral-s", type=float, default=0.5)
    ap.add_argument("--umbral-v3", type=float, default=0.4)
    a = ap.parse_args()

    from legereocr.motores.sesiones import crear_sesion
    from legereocr.post.orden_red import detectar_regiones
    from legereocr.tablas.detector import DetectorLayout

    datos = Path(a.datos)
    gt = json.loads((datos / "OmniDocBench.json").read_text(encoding="utf8"))
    tengo = set(os.listdir(datos / "images"))
    det_s = DetectorLayout(Path(a.modelos) / "pp_doclayout_s.onnx")
    ses_v3 = crear_sesion(Path(a.v3)) if a.v3 else None
    acum = {"S": [0, 0, 0], "V3": [0, 0, 0]}
    tiempos = {"S": [], "V3": []}
    inline_v3 = paginas = pag_con_formula_pred = pag_sin_gt = fp_pag_sin_formulas = 0
    for p in gt:
        nombre = os.path.basename(p["page_info"]["image_path"])
        if nombre not in tengo:
            continue
        img = cv2.imdecode(np.fromfile(str(datos / "images" / nombre), np.uint8), 1)
        cajas = []
        for e in p["layout_dets"]:
            if e["category_type"] == "equation_isolated":
                xs, ys = e["poly"][0::2], e["poly"][1::2]
                cajas.append((min(xs), min(ys), max(xs), max(ys)))
        t = time.perf_counter()
        rs = [r.caja for r in det_s.regiones(img, a.umbral_s) if r.clase == "formula"]
        tiempos["S"].append(time.perf_counter() - t)
        t = time.perf_counter()
        regs = detectar_regiones(img, ses_v3, a.umbral_v3) if ses_v3 else []
        tiempos["V3"].append(time.perf_counter() - t)
        rv = [r.caja for r in regs if r.clase == "display_formula"]
        inline_v3 += sum(r.clase == "inline_formula" for r in regs)
        for clave, pred in (("S", rs), ("V3", rv)):
            for i, v in enumerate(emparejar(pred, cajas)):
                acum[clave][i] += v
        paginas += 1
        if not cajas:
            pag_sin_gt += 1
            fp_pag_sin_formulas += bool(rs)
    res = {"paginas": paginas, "paginas_sin_formulas_gt": pag_sin_gt,
           "paginas_sin_formulas_con_deteccion_S": fp_pag_sin_formulas, "inline_v3_total": inline_v3}
    for clave, (ok, fp, fn) in acum.items():
        if clave == "V3" and not a.v3:
            continue
        res[clave] = {"aciertos": ok, "falsos_pos": fp, "falsos_neg": fn,
                      "precision": round(ok / max(ok + fp, 1), 4), "recall": round(ok / max(ok + fn, 1), 4),
                      "seg_pagina_mediana": round(float(np.median(tiempos[clave])), 3)}
    Path(a.salida).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
