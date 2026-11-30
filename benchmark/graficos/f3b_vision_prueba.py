"""Compara variantes de la visión (fp32 vs cuantizadas): error relativo de los embeddings y tiempo intercalado.

    python -I benchmark/graficos/f3b_vision_prueba.py --modelo SAFETENSORS --onnx CARPETA_ONNX --banco CARPETA \
        --variantes a.onnx,b.onnx [--n 4] [--hilos 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f3_chart2table import entrada  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--banco", required=True)
    ap.add_argument("--variantes", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--hilos", type=int, default=8)
    a = ap.parse_args()
    import onnxruntime as ort
    from PIL import Image
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.modelo)
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.hilos
    rutas = [str(Path(a.onnx) / "vision.onnx")] + a.variantes.split(",")
    ses = [ort.InferenceSession(r, so, providers=["CPUExecutionProvider"]) for r in rutas]
    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))[: a.n]
    t = [[] for _ in ses]
    err = [[] for _ in ses]
    for e in banco:
        pv, _ = entrada(Image.open(Path(a.banco) / e["archivo"]).convert("RGB"), tok)
        ref = None
        for k, s in enumerate(ses):
            t0 = time.perf_counter()
            o = s.run(None, {"pixel_values": pv})[0]
            t[k].append(time.perf_counter() - t0)
            if k == 0:
                ref = o
            else:
                err[k].append(float(np.linalg.norm(o - ref) / np.linalg.norm(ref)))
    for k, r in enumerate(rutas):
        print(Path(r).name, f"mediana {np.median(t[k]):.2f} s", f"err rel {np.mean(err[k]):.3f}" if k else "")


if __name__ == "__main__":
    main()
