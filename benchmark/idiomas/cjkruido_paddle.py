"""Paddle (PP-OCRv5 por defecto, ONNX Runtime) sobre el banco CJK con ruido: escribe el CER de página por imagen.

    COMPARATIVA_PY_PADDLE -I... benchmark/idiomas/cjkruido_paddle.py TRABAJO SALIDA.jsonl [--conds fuerte,fuerte0]
Se corre con el python del venv de Paddle (``COMPARATIVA_PY_PADDLE``), bajo ``benchmark/con_tope.py``.
"""
from __future__ import annotations
import argparse, json, unicodedata
from pathlib import Path


def cer(g, h):
    try:
        from rapidfuzz.distance import Levenshtein
        dist = Levenshtein.distance
    except ImportError:      # el venv de Paddle no trae rapidfuzz
        def dist(a, b):
            prev = list(range(len(b) + 1))
            for i, ca in enumerate(a, 1):
                cur = [i]
                for j, cb in enumerate(b, 1):
                    cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
                prev = cur
            return prev[-1]
    n = lambda t: "".join(unicodedata.normalize("NFC", t).split())
    g, h = n(g), n(h)
    return dist(g, h) / max(1, len(g))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path); ap.add_argument("salida", type=Path); ap.add_argument("--conds", default="fuerte,fuerte0")
    a = ap.parse_args()
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(engine="onnxruntime", engine_config={"intra_op_num_threads": 8, "enable_cpu_mem_arena": False},
                    use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)
    banco = [b for b in json.loads((a.trabajo / "banco_ruido.json").read_text(encoding="utf-8")) if b["cond"] in a.conds.split(",")]
    with a.salida.open("w", encoding="utf-8") as out:
        for b in banco:
            r = list(ocr.predict(b["png"]))[0]
            r = r.get("overall_ocr_res", r)
            lin = list(r["rec_texts"])
            out.write(json.dumps({"var": "paddle", "id": b["id"], "iso": b["iso"], "cond": b["cond"], "base": b["base"],
                                  "cer": round(cer("".join(b["lineas"]), "".join(lin)), 5), "n": len(lin), "ngt": len(b["lineas"])},
                                 ensure_ascii=False) + "\n")
            out.flush()

if __name__ == "__main__":
    main()
