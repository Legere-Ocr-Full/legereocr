"""Servidor de TableFormer con torch (venv de Docling) para la fase 1: una línea JSON por petición, por stdin/stdout.

Petición: ``{"png": ruta}`` (imagen BGR de la tabla). Respuesta: ``{"otsl": [...], "cajas": [[x0,y0,x1,y1]...] (normalizadas),
"s": segundos}`` o ``{"error": ...}``. El stdout es SOLO el protocolo. Lo lanza ``cliente_tf.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
_salida = sys.stdout
sys.stdout = sys.stderr            # cualquier print de las librerías va a stderr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["fast", "accurate"], default="fast")
    ap.add_argument("--hilos", type=int, default=8)
    a = ap.parse_args()
    import cv2
    import numpy as np
    import torch
    torch.set_num_threads(a.hilos)
    from extraer_estructura import cargar_predictor, predecir
    pred = cargar_predictor(Path(os.environ["DOCLING_ARTIFACTS_PATH"]), a.modo, a.hilos)
    _salida.write(json.dumps({"listo": True}) + "\n")
    _salida.flush()
    for linea in sys.stdin:
        linea = linea.strip()
        if not linea:
            continue
        try:
            png = json.loads(linea)["png"]
            img = cv2.imdecode(np.fromfile(png, np.uint8), cv2.IMREAD_COLOR)
            t0 = time.perf_counter()
            otsl, cajas, sync = predecir(pred, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            r = {"otsl": otsl, "cajas": cajas, "sync": bool(sync), "s": round(time.perf_counter() - t0, 3)}
        except Exception as e:  # noqa: BLE001
            r = {"error": f"{type(e).__name__}: {e}"[:200]}
        _salida.write(json.dumps(r) + "\n")
        _salida.flush()


if __name__ == "__main__":
    main()
