"""Generación voraz de PP-Chart2Table sobre ONNX Runtime (visión + decodificador con caché), sin torch en el bucle."""
from __future__ import annotations

from pathlib import Path

import numpy as np

FICHA_IMAGEN = 151859
PARAR = (151645, 151643)
NL, NH, HD = 24, 16, 64


class GenOrt:
    def __init__(self, carpeta: str, hilos: int = 8) -> None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = hilos
        c = Path(carpeta)
        self.vis = ort.InferenceSession(str(c / "vision.onnx"), so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(c / "decoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.fichas = np.load(c / "fichas.npy", mmap_mode="r")
        self.nombres = [o.name for o in self.dec.get_outputs()]

    def generar(self, pv: np.ndarray, ids: np.ndarray, tok, max_tokens: int = 600) -> str:
        img = self.vis.run(None, {"pixel_values": pv})[0]
        ids0 = ids[0]
        emb = np.asarray(self.fichas[ids0], np.float32)[None].copy()
        emb[0, ids0 == FICHA_IMAGEN] = img[0]
        n = emb.shape[1]
        past = {f"past_{i}_{k}": np.zeros((1, NH, 0, HD), np.float32) for i in range(NL) for k in ("k", "v")}
        mask = np.triu(np.full((n, n), -np.inf, np.float32), 1)[None, None]
        pos = np.arange(n, dtype=np.int64)[None]
        gen: list[int] = []
        for _ in range(max_tokens):
            r = self.dec.run(None, {"inputs_embeds": emb, "attention_mask": mask, "position_ids": pos, **past})
            sig = int(np.argmax(r[0][0, -1]))
            if sig in PARAR:
                break
            gen.append(sig)
            past = {nm.replace("pres_", "past_"): v for nm, v in zip(self.nombres[1:], r[1:])}
            tot = r[1].shape[2] + 1
            emb = np.asarray(self.fichas[sig], np.float32)[None, None]
            mask = np.zeros((1, 1, 1, tot), np.float32)
            pos = np.array([[tot - 1]], np.int64)
        return tok.decode(gen, skip_special_tokens=True)
