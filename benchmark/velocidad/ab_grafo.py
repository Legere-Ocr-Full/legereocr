"""A/B intercalado de la cirugia del grafo (LEGERE_GRAFO=1 vs 0) por ``crear_sesion``.

    python benchmark/velocidad/ab_grafo.py rec|det [RONDAS] [--tensores recortes.pkl]

Rec: lotes reales capturados (lista de arrays NCHW en un pickle PROPIO; sin el, un lote aleatorio
16x3x48x480). Det: 1x3x1280x960 aleatorio. Requiere LEGERE_MODELOS. Con carga en el servidor
solo valen las razones (mediana y minimo), no los milisegundos. Corridas pesadas: bajo
``benchmark/con_tope.py --gb 8``.
"""
from __future__ import annotations

import os
import pickle
import statistics
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
os.environ["LEGERE_MOTOR"] = "ort"

import onnxruntime as ort  # noqa: E402

from legereocr.motores.sesiones import crear_sesion  # noqa: E402


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--modelo" in sys.argv:
        args.remove(sys.argv[sys.argv.index("--modelo") + 1])
    que = args[0] if args else "rec"
    rondas = int(args[1]) if len(args) > 1 else 14
    modelos = Path(os.environ["LEGERE_MODELOS"])
    modelo = modelos / ("latin_PP-OCRv5_rec_mobile.onnx" if que == "rec" else "PP-OCRv6_tiny_det.onnx")
    if "--modelo" in sys.argv:      # p. ej. --modelo ch_PP-OCRv5_rec_mobile
        modelo = modelos / (sys.argv[sys.argv.index("--modelo") + 1] + ".onnx")
    if "--tensores" in sys.argv:
        with open(sys.argv[sys.argv.index("--tensores") + 1], "rb") as f:
            entradas = [c for c in pickle.load(f) if c.shape[0] >= 8][:10]
    elif que == "rec":
        entradas = [np.random.default_rng(0).random((16, 3, 48, 480), dtype=np.float32)]
    else:
        entradas = [np.random.default_rng(0).random((1, 3, 1280, 960), dtype=np.float32)]
    perfil = types.SimpleNamespace(intra_op=8, arena=False, spinning=False, motor="ort", dispositivo="cpu")
    ses = {}
    for flag in ("0", "1"):
        os.environ["LEGERE_GRAFO"] = flag
        cache = Path(tempfile.mkdtemp(prefix="ab_"))
        crear_sesion(modelo, perfil, dir_cache=cache)
        s = crear_sesion(modelo, perfil, dir_cache=cache)      # desde cache, como en uso real
        n = s.get_inputs()[0].name
        for x in entradas[:2]:
            s.run(None, {n: x})
        ses[flag] = (s, n)
    t = {"0": [], "1": []}
    for r in range(rondas):
        for flag in (("0", "1") if r % 2 == 0 else ("1", "0")):
            s, n = ses[flag]
            a = time.perf_counter()
            for x in entradas:
                s.run(None, {n: x})
            t[flag].append((time.perf_counter() - a) / len(entradas))
    print("ort", ort.__version__, que, "(con carga si el servidor no esta quieto)")
    for flag, nom in (("0", "original"), ("1", "con cirugia")):
        print(f"{nom:12s} mediana {statistics.median(t[flag]) * 1000:8.1f} ms  min {min(t[flag]) * 1000:8.1f}")
    print(f"razon mediana {statistics.median(t['1']) / statistics.median(t['0']):.3f}  "
          f"razon min {min(t['1']) / min(t['0']):.3f}")


if __name__ == "__main__":
    main()
