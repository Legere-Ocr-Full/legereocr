"""PaddleOCR 3.7 (engine onnxruntime) sobre la lista de ``armar_banco.py``: texto y s/pág (el CER se puntúa aparte con ``puntuar_fotos.py`` en el venv de Legere: este venv no trae rapidfuzz) con y sin el
PP-DocPreprocessor (doc_ori + UVDoc). Corre en el venv de Paddle (``<venv-paddle>``).

Variantes: ``sin`` (doc_ori y UVDoc apagados), ``uvdoc`` (doc_ori + UVDoc encendidos, lo que trae Paddle
por defecto). Escribe JSONL (reanudable). Uso:
  python benchmark/fotos/medir_paddle_fotos.py --banco b.json --salida r.jsonl --variante uvdoc [--max N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--variante", choices=["sin", "uvdoc"], required=True)
    ap.add_argument("--hilos", type=int, default=12)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--plana", action="store_true", help="leer la textura plana (uvdoc) en vez de la foto")
    a = ap.parse_args()
    from paddleocr import PaddleOCR

    uv = a.variante == "uvdoc"
    ocr = PaddleOCR(engine="onnxruntime",
                    engine_config={"intra_op_num_threads": a.hilos, "enable_cpu_mem_arena": False},
                    use_doc_orientation_classify=uv, use_doc_unwarping=uv, use_textline_orientation=False)
    items = json.loads(Path(a.banco).read_text(encoding="utf-8"))
    if a.plana:
        items = [i for i in items if i.get("plana")]
    if a.max:
        items = items[: a.max]
    sal = Path(a.salida)
    hechos = {json.loads(l)["id"] for l in sal.read_text(encoding="utf-8").splitlines() if l.strip()} \
        if sal.exists() else set()
    with sal.open("a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in hechos:
                continue
            ruta = it["plana"] if a.plana else it["img"]
            t = time.perf_counter()
            try:
                res = ocr.predict(ruta)
                lineas = []
                for p in res:
                    lineas += p.get("rec_texts") or []
                texto = "\n".join(x for x in lineas if x)
                reg = {"id": it["id"], "banco": it["banco"], "seg": round(time.perf_counter() - t, 2),
                       "texto": texto}
            except Exception as e:
                reg = {"id": it["id"], "banco": it["banco"], "error": type(e).__name__ + str(e)[:100]}
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            print(reg.get("id"), reg.get("seg"), reg.get("error"), flush=True)


if __name__ == "__main__":
    main()
