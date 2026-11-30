r"""PaddleOCR 3.7 (ONNX Runtime, sin doc_ori ni UVDoc: no restaura) sobre un banco de ``banco.py``/``armar_smartdoc.py``.

Corre en el venv de Paddle (``<venv-paddle>``); mismo JSONL que ``medir_banco.py`` para puntuar con ``puntuar.py``.
Uso: python medir_paddle_banco.py --banco b.json --salida p.jsonl [--hilos 8] [--max N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(engine="onnxruntime",
                    engine_config={"intra_op_num_threads": a.hilos, "enable_cpu_mem_arena": False},
                    use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)
    items = json.loads(Path(a.banco).read_text(encoding="utf-8"))
    if a.max:
        items = items[: a.max]
    sal = Path(a.salida)
    hechos = {json.loads(l)["id"] for l in sal.read_text(encoding="utf-8").splitlines() if l.strip()} \
        if sal.exists() else set()
    with sal.open("a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in hechos:
                continue
            t = time.perf_counter()
            try:
                lineas = []
                for p in ocr.predict(it["img"]):
                    lineas += p.get("rec_texts") or []
                reg = {"id": it["id"], "cond": it["cond"], "seg": round(time.perf_counter() - t, 2),
                       "texto": "\n".join(x for x in lineas if x)}
            except Exception as e:                                     # noqa: BLE001
                reg = {"id": it["id"], "cond": it["cond"], "error": type(e).__name__ + str(e)[:80]}
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            print(reg["id"], reg.get("seg"), reg.get("error"), flush=True)


if __name__ == "__main__":
    main()
