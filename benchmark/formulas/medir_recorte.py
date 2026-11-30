r"""Calidad de reconocimiento de fórmulas a nivel de RECORTE sobre OmniDocBench.

Recorta cada ``equation_isolated`` (caja del GT) de las páginas presentes en ``--datos``, la reconoce
con ``legereocr.formulas`` y compara con el LaTeX del GT tras una normalización propia y mínima
(sin delimitadores, espacios, llaves, eft/ight, estilos de fuente). Métricas: edit distance
normalizada por la longitud mayor (0 = idéntico; es la métrica de fórmulas del evaluador oficial,
pero con normalización más simple), exactas y BLEU-4 de tokens LaTeX. Las cifras con el evaluador
oficial completo salen de ``benchmark/externos/correr.py`` (ver ``medir_pagina.py``).

Uso (el modelo, ya verificado, en ``--modelo``; nada descargado se ejecuta)::

    .venv/Scripts/python.exe -I -X utf8 benchmark/formulas/medir_recorte.py --modelo CARPETA --salida r.json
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import metricas  # noqa: E402
from metricas import bleu4, ed_normalizada, normalizar  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--datos", default=str(RAIZ / "benchmark/externos/datos/omnidocbench"))
    ap.add_argument("--salida", required=True)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--modo", default="estirar", choices=["relleno", "estirar"])
    ap.add_argument("--margen", type=float, default=0.02, help="margen del recorte (fracción de la caja)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--hilos", type=int, default=4)
    a = ap.parse_args()

    from legereocr.formulas.reconocedor import ReconocedorFormulas

    datos = Path(a.datos)
    gt = json.loads((datos / "OmniDocBench.json").read_text(encoding="utf8"))
    tengo = set(os.listdir(datos / "images"))
    rec = ReconocedorFormulas(a.modelo, hilos=a.hilos, max_tokens=a.max_tokens)
    filas = []
    for p in gt:
        nombre = os.path.basename(p["page_info"]["image_path"])
        if nombre not in tengo:
            continue
        img = None
        for e in p["layout_dets"]:
            if e["category_type"] != "equation_isolated" or e.get("ignore"):
                continue
            if img is None:
                img = cv2.imdecode(np.fromfile(str(datos / "images" / nombre), np.uint8), 1)
            xs, ys = e["poly"][0::2], e["poly"][1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            mx, my = (x1 - x0) * a.margen, (y1 - y0) * a.margen
            c = img[max(0, int(y0 - my)):int(y1 + my), max(0, int(x0 - mx)):int(x1 + mx)]
            t = time.perf_counter()
            latex, conf = rec.reconocer(c, a.modo)
            dt = time.perf_counter() - t
            ng, npd = normalizar(e["latex"]), normalizar(latex)
            filas.append({"pagina": nombre, "id": e["anno_id"], "seg": round(dt, 3), "conf": round(conf, 3),
                          "ed": round(ed_normalizada(npd, ng), 4), "bleu": round(bleu4(npd, ng), 4),
                          "exacto": npd == ng, "len_gt": len(ng), "len_pred": len(npd),
                          "fuente": p["page_info"]["page_attribute"].get("data_source")})
            if a.max and len(filas) >= a.max:
                break
        if a.max and len(filas) >= a.max:
            break
    resumen = {"modelo": a.modelo, "modo": a.modo, **metricas.resumir(filas)}
    Path(a.salida).write_text(json.dumps({"resumen": resumen, "filas": filas}, ensure_ascii=False, indent=1),
                              encoding="utf8")
    print(json.dumps(resumen, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
