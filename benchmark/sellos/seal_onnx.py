"""Etapa 2 de la vía (b): lee con el reconocedor de LegereOCR los recortes que dejó ``paddle_sellos.py b``."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

SALIDAS = Path(__file__).resolve().parent / "salidas"


class LectorSealOnnx:
    def __init__(self, motores):
        self._rec = motores[1]
        self._indice: dict[tuple[str, int], list[str]] = {}
        for f in json.loads((SALIDAS / "b_indice.json").read_text(encoding="utf-8")):
            self._indice.setdefault((f["id"], f["sello"]), []).append(f["corte"])

    def leer(self, pid: str, k: int, c) -> dict:
        textos = []
        cortes = [cv2.imdecode(np.fromfile(str(SALIDAS / "b_cortes" / n), np.uint8), cv2.IMREAD_COLOR)
                  for n in sorted(self._indice.get((pid, k), []))]
        if cortes:
            cajas = [np.array([[0, 0], [x.shape[1], 0], [x.shape[1], x.shape[0]], [0, x.shape[0]]], np.float32)
                     for x in cortes]
            for lr in self._rec.reconocer(cortes[0], cajas, recortes=cortes):
                if lr.texto.strip() and lr.confianza >= 0.5:
                    textos.append(lr.texto.strip())
        return {"caja": [int(v) for v in c.caja], "texto": " ".join(textos), "forma": c.forma}
