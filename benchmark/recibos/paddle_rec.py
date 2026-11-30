"""Lee con el reconocedor de PaddleOCR 3.x los recortes que dejó ``oraculo_det.py --volcar`` (mismas cajas de la verdad).

Corre con el python del venv de Paddle (no el del repo), por RUTA de archivo (la vía array falla en Windows):

    <python-paddle> -X utf8 benchmark/recibos/paddle_rec.py --recortes CARPETA --modelo PP-OCRv5_server_rec --salida r.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recortes", required=True)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    from paddleocr import TextRecognition

    m = TextRecognition(model_name=a.modelo)
    out = {}
    for f in sorted(Path(a.recortes).glob("*.png")):
        r = m.predict(str(f))[0]
        out[f.stem] = {"t": r["rec_text"], "s": float(r["rec_score"])}
    Path(a.salida).write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
    print("listo", len(out), file=sys.stderr)


if __name__ == "__main__":
    main()
