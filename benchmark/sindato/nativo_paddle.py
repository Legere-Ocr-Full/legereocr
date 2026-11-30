"""A.6: Paddle (PP-OCRv5, ONNX Runtime) sobre las imágenes del banco de ``nativo_banco.py``.

    python -I benchmark/con_tope.py --gb 8 -- ^
        <venv_paddle>/Scripts/python.exe -X utf8 benchmark/sindato/nativo_paddle.py --banco CARPETA --salida X.jsonl

Texto = líneas reconocidas en el orden que entrega PaddleOCR (arriba abajo por bloques de su detector).
Una página por llamada. Tiempos «con carga».
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--hilos", type=int, default=6)
    ap.add_argument("--casos", default="")
    a = ap.parse_args()
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.environ.get("LEGERE_PADDLEX_CACHE", ""))
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(engine="onnxruntime", engine_config={"intra_op_num_threads": a.hilos, "enable_cpu_mem_arena": False},
                    use_doc_unwarping=False)
    verdad = json.loads((a.banco / "verdad.json").read_text(encoding="utf8"))
    casos = [c for c in a.casos.split(",") if c]
    with a.salida.open("w", encoding="utf8") as fh:
        for caso, v in verdad.items():
            if casos and caso not in casos:
                continue
            for i in range(len(v["paginas"])):
                t0 = time.perf_counter()
                res = list(ocr.predict(str(a.banco / "png" / f"{caso}_{i:02d}.png")))
                textos = []
                for r in res:
                    textos += [t for t in (r.get("rec_texts") or []) if t]
                fh.write(json.dumps({"caso": caso, "pagina": i, "texto": "\n".join(textos), "origen": "ocr",
                                     "seg": round(time.perf_counter() - t0, 3)}, ensure_ascii=False) + "\n")
                fh.flush()
            print(caso, "ok", flush=True)


if __name__ == "__main__":
    main()
