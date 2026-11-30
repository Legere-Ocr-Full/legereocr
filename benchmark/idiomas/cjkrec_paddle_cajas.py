"""Paddle 3.x (ORT; por defecto PP-OCRv6 medium det+rec) de página completa sobre el banco CJK con ruido: guarda cajas y textos por página.

    COMPARATIVA_PY_PADDLE -I benchmark/idiomas/cjkrec_paddle_cajas.py TRABAJO SALIDA.json [--conds fuerte,fuerte0]
Bajo ``benchmark/con_tope.py``. Las cajas (polígonos de detección) sirven para el cruce detector x reconocedor.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path); ap.add_argument("salida", type=Path); ap.add_argument("--conds", default="fuerte,fuerte0")
    a = ap.parse_args()
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(engine="onnxruntime", engine_config={"intra_op_num_threads": 8, "enable_cpu_mem_arena": False},
                    use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)
    banco = [b for b in json.loads((a.trabajo / "banco_ruido.json").read_text(encoding="utf-8")) if b["cond"] in a.conds.split(",")]
    res = {}
    for b in banco:
        r = list(ocr.predict(b["png"]))[0]
        r = r.get("overall_ocr_res", r)
        polys = [[[float(x), float(y)] for x, y in p] for p in r["rec_polys"]]
        res[b["id"]] = {"textos": list(r["rec_texts"]), "polys": polys, "scores": [float(s) for s in r["rec_scores"]]}
    args = {"parametros_det": str(getattr(ocr, "_pipeline", "") or "")[:0]}
    a.salida.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")

if __name__ == "__main__":
    main()
