"""Generador voraz de PP-Chart2Table en ORT con tope de fichas y corte por repetición (F3b, H2).

Igual que ``f3_c2t_ort.GenOrt`` (mismos grafos exportados, solo API pública de ORT), más: tope de fichas
configurable por llamada, corte cuando la salida entra en bucle (el modelo voraz repite filas hasta el tope),
y tiempos por fase (visión, prefill, decodificación) y fichas generadas.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

FICHA_IMAGEN = 151859
PARAR = (151645, 151643)
NL, NH, HD = 24, 16, 64


def en_bucle(gen: list[int], minimo: int = 6, repeticiones: int = 3) -> int:
    """Longitud del periodo si los últimos tokens repiten ``repeticiones`` veces un bloque de >= ``minimo``; si no 0."""
    n = len(gen)
    for p in range(minimo, n // repeticiones + 1):
        if all(gen[n - 1 - j] == gen[n - 1 - j - p] and gen[n - 1 - j] == gen[n - 1 - j - 2 * p]
               for j in range(p)):
            return p
    return 0


class GenOrt:
    def __init__(self, carpeta: str, hilos: int = 8, vision: str | None = None) -> None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = hilos
        c = Path(carpeta)
        self.vis = ort.InferenceSession(vision or str(c / "vision.onnx"), so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(c / "decoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.fichas = np.load(c / "fichas.npy", mmap_mode="r")
        self.nombres = [o.name for o in self.dec.get_outputs()]

    def generar(self, pv: np.ndarray, ids: np.ndarray, tok, max_tokens: int = 600, cortar_bucle: bool = True):
        t0 = time.perf_counter()
        img = self.vis.run(None, {"pixel_values": pv})[0]
        t1 = time.perf_counter()
        ids0 = ids[0]
        emb = np.asarray(self.fichas[ids0], np.float32)[None].copy()
        emb[0, ids0 == FICHA_IMAGEN] = img[0]
        n = emb.shape[1]
        past = {f"past_{i}_{k}": np.zeros((1, NH, 0, HD), np.float32) for i in range(NL) for k in ("k", "v")}
        mask = np.triu(np.full((n, n), -np.inf, np.float32), 1)[None, None]
        pos = np.arange(n, dtype=np.int64)[None]
        gen: list[int] = []
        motivo = "tope"
        t2 = t1
        for k in range(max_tokens):
            r = self.dec.run(None, {"inputs_embeds": emb, "attention_mask": mask, "position_ids": pos, **past})
            if k == 0:
                t2 = time.perf_counter()
            sig = int(np.argmax(r[0][0, -1]))
            if sig in PARAR:
                motivo = "fin"
                break
            gen.append(sig)
            if cortar_bucle and k % 8 == 7:
                p = en_bucle(gen)
                if p:
                    del gen[len(gen) - 2 * p:]          # deja una sola copia del bloque repetido
                    motivo = "bucle"
                    break
            past = {nm.replace("pres_", "past_"): v for nm, v in zip(self.nombres[1:], r[1:])}
            tot = r[1].shape[2] + 1
            emb = np.asarray(self.fichas[sig], np.float32)[None, None]
            mask = np.zeros((1, 1, 1, tot), np.float32)
            pos = np.array([[tot - 1]], np.int64)
        t3 = time.perf_counter()
        info = {"s_vision": round(t1 - t0, 2), "s_prefill": round(t2 - t1, 2), "s_dec": round(t3 - t2, 2),
                "fichas": len(gen), "motivo": motivo}
        return tok.decode(gen, skip_special_tokens=True), info
