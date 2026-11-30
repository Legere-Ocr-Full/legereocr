"""Descompone el costo de PP-Chart2Table en ORT: visión, prefill y decodificación por ficha (F3b, H2).

    python -I benchmark/graficos/f3b_perfil.py --modelo SAFETENSORS --onnx CARPETA_ONNX --imagen PNG [--hilos 8]
"""
from __future__ import annotations

import argparse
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
    ap.add_argument("--imagen", required=True)
    ap.add_argument("--hilos", type=int, default=8)
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoTokenizer
    import onnxruntime as ort
    from f3_c2t_ort import GenOrt, FICHA_IMAGEN, NL, NH, HD, PARAR
    tok = AutoTokenizer.from_pretrained(a.modelo)
    g = GenOrt(a.onnx, a.hilos)
    pv, ids = entrada(Image.open(a.imagen).convert("RGB"), tok)
    for rep in range(2):
        t0 = time.perf_counter()
        img = g.vis.run(None, {"pixel_values": pv})[0]
        t1 = time.perf_counter()
        ids0 = ids[0]
        emb = np.asarray(g.fichas[ids0], np.float32)[None].copy()
        emb[0, ids0 == FICHA_IMAGEN] = img[0]
        n = emb.shape[1]
        past = {f"past_{i}_{k}": np.zeros((1, NH, 0, HD), np.float32) for i in range(NL) for k in ("k", "v")}
        mask = np.triu(np.full((n, n), -np.inf, np.float32), 1)[None, None]
        pos = np.arange(n, dtype=np.int64)[None]
        r = g.dec.run(None, {"inputs_embeds": emb, "attention_mask": mask, "position_ids": pos, **past})
        t2 = time.perf_counter()
        pasos = []
        for _ in range(60):
            sig = int(np.argmax(r[0][0, -1]))
            past = {nm.replace("pres_", "past_"): v for nm, v in zip(g.nombres[1:], r[1:])}
            tot = r[1].shape[2] + 1
            e = np.asarray(g.fichas[sig], np.float32)[None, None]
            m = np.zeros((1, 1, 1, tot), np.float32)
            p = np.array([[tot - 1]], np.int64)
            s0 = time.perf_counter()
            r = g.dec.run(None, {"inputs_embeds": e, "attention_mask": m, "position_ids": p, **past})
            pasos.append(time.perf_counter() - s0)
        print(f"rep{rep}: vision {t1-t0:.2f}s prefill({n} fichas) {t2-t1:.2f}s paso mediana {np.median(pasos)*1000:.0f} ms "
              f"(len cache {tot})", flush=True)


if __name__ == "__main__":
    main()
