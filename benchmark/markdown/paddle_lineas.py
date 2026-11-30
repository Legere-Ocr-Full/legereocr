"""Vuelca las líneas OCR (cajas, textos, puntajes) y el layout que PP-StructureV3 usa en cada página de OmniDocBench.

Sirve para comparar a Paddle con Legere al nivel de línea (detección y reconocimiento), no solo del Markdown final.
Se corre con el Python del venv de Paddle, bajo el tope de memoria::

    python -I benchmark/con_tope.py --gb 14 -- ^
        <venv-paddle>/Scripts/python.exe -X utf8 benchmark/markdown/paddle_lineas.py --particion prueba

Salida (gitignorada, datos de investigación): ``benchmark/externos/datos/omnidocbench/cache_md/paddle_lineas_<particion>.json``.
Solo cifras en pantalla.
"""
from __future__ import annotations

import sys
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("LEGERE_OMNI_DATOS") or RAIZ / "benchmark" / "externos" / "datos" / "omnidocbench")
SALIDA = Path(os.environ.get("LEGERE_OMNI_SALIDA") or BASE / "cache_md")
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "paddlex_v3"))


def paginas(particion: str) -> list[str]:
    nombres = sorted(p.name for p in (BASE / "images").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    impar = lambda n: bool(hashlib.sha1(n.encode("utf8")).digest()[-1] & 1)  # noqa: E731
    return [n for n in nombres if impar(n) == (particion == "prueba")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--particion", choices=["ajuste", "prueba"], required=True)
    ap.add_argument("--hilos", type=int, default=8)
    a = ap.parse_args()
    from paddleocr import PPStructureV3
    pipe = PPStructureV3(use_doc_unwarping=False, use_formula_recognition=False, use_chart_recognition=False,
                         use_seal_recognition=False, use_table_recognition=True, engine="onnxruntime",
                         engine_config={"intra_op_num_threads": a.hilos, "enable_cpu_mem_arena": False})
    SALIDA.mkdir(parents=True, exist_ok=True)
    destino = SALIDA / f"paddle_lineas_{a.particion}.json"
    salida = json.loads(destino.read_text(encoding="utf8")) if destino.exists() else {}
    t0 = time.perf_counter()
    for i, n in enumerate(paginas(a.particion), 1):
        if n in salida:
            continue
        res = list(pipe.predict(str(BASE / "images" / n)))[0]
        oc = res["overall_ocr_res"]
        lay = res["layout_det_res"]
        salida[n] = {
            "textos": [str(t) for t in oc["rec_texts"]],
            "cajas": [[float(v) for v in b] for b in oc["rec_boxes"]],
            "puntajes": [float(s) for s in oc["rec_scores"]],
            "layout": [[b["label"], *[float(v) for v in b["coordinate"]]] for b in lay["boxes"]],
        }
        if i % 10 == 0:
            destino.write_text(json.dumps(salida, ensure_ascii=False), encoding="utf8")
            print(f"  {i} páginas, {time.perf_counter() - t0:.0f} s", flush=True)
    destino.write_text(json.dumps(salida, ensure_ascii=False), encoding="utf8")
    print("páginas", len(salida), f"{time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
