"""Paddle sobre una lista de imágenes con VIGILANTE: tiempo máximo por imagen y reintento sin la imagen colgada.

Paddle se colgó dos veces en recibos (sin excepción, sin salida). Este script lanza ``benchmark/fase0/correr_paddle.py``
como proceso hijo, vigila que el JSONL de salida crezca y, si pasa ``--timeout`` segundos sin una imagen nueva, mata SOLO a
ese hijo (por su PID y su árbol), lo relanza y el marcador ``_en_curso`` de ``correr_paddle`` registra la imagen
colgada como error y la salta. Va bajo ``benchmark/con_tope.py --gb 8``.

    python -I benchmark/con_tope.py --gb 8 -- <python-del-venv-de-paddle> -X utf8 benchmark/recibos/paddle_vigilado.py \
        --config mejor --trabajo TRABAJO.json --salida CARPETA [--sufijo _cord] [--timeout 150]

Variables PP_* de ``correr_paddle.py`` (PP_ENGINE=onnxruntime, PP_DET_LADO, ...) pasan al hijo tal cual.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trabajo", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--sufijo", default="")
    ap.add_argument("--timeout", type=float, default=150.0, help="segundos sin imagen nueva antes de matar al hijo")
    ap.add_argument("--arranque", type=float, default=420.0, help="plazo para la carga del modelo y la primera imagen")
    ap.add_argument("--reintentos", type=int, default=12)
    a = ap.parse_args()
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PP_TRABAJO=a.trabajo, PP_SALIDA_DIR=str(salida), PP_SUFIJO=a.sufijo)
    jsonl = salida / f"resultados_paddle_{a.config}{a.sufijo}.jsonl"
    for intento in range(a.reintentos + 1):
        hijo = subprocess.Popen([sys.executable, "-X", "utf8", str(RAIZ / "benchmark" / "fase0" / "correr_paddle.py"),
                                 "--config", a.config], env=env, cwd=str(RAIZ))
        ultimo = time.time()
        tam = jsonl.stat().st_size if jsonl.exists() else 0
        plazo = a.arranque
        while hijo.poll() is None:
            time.sleep(2)
            nuevo = jsonl.stat().st_size if jsonl.exists() else 0
            if nuevo != tam:
                tam, ultimo, plazo = nuevo, time.time(), a.timeout
            elif time.time() - ultimo > plazo:
                print(f"[vigilante] sin imagen nueva en {plazo:.0f} s: se mata al hijo {hijo.pid} (intento {intento})", flush=True)
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(hijo.pid)], capture_output=True)
                hijo.wait()
                break
        else:
            print(f"[vigilante] hijo terminó con código {hijo.returncode}", flush=True)
            if hijo.returncode == 0:
                return 0
    print("[vigilante] reintentos agotados", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
