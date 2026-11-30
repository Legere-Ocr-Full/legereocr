"""PP-Chart2Table (PaddleX 3.x) sobre una submuestra del banco: guarda la salida cruda por gráfico.

Se corre con el python del venv de Paddle (``COMPARATIVA_PY_PADDLE``), siempre bajo con_tope.py y con -I:

    python -I benchmark/graficos/paddle_chart2table.py --modelo RUTA_DEL_MODELO [--cada 5] [--n 60]

``--modelo`` es la carpeta del modelo descargada a la carpeta local de datos. La submuestra son
los gráficos de índice múltiplo de ``--cada`` (determinista). Salida: cache/paddle_c2t.json
(id -> {texto, segundos}). Se reanuda: salta lo ya hecho.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--banco", default=str(AQUI / "banco"))
    ap.add_argument("--cada", type=int, default=5)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--ids", default=None, help="archivo con un id por línea (sustituye a --cada/--n)")
    ap.add_argument("--salida", default=str(AQUI / "cache" / "paddle_c2t.json"))
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--bf16", action="store_true", help="dejar la dtype por defecto de PaddleX (bfloat16 en CPU)")
    a = ap.parse_args()
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(a.hilos)
    import cv2
    import numpy as np
    from paddlex import create_model
    if not a.bf16:
        import paddlex.inference.models.doc_vlm.predictor as pred
        pred.is_bfloat16_available = lambda device: False      # float32: bf16 en CPU es lento y salio ilegible

    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))
    if a.ids:
        quiero = set(Path(a.ids).read_text(encoding="utf8").split())
        ids = [e for e in banco if e["id"] in quiero]
    else:
        ids = [e for i, e in enumerate(banco) if i % a.cada == 0][: a.n]
    ids.sort(key=lambda e: e.get("degradacion", "ninguna") != "ninguna")      # los limpios primero (diagnostico temprano)
    sal = Path(a.salida)
    sal.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(sal.read_text(encoding="utf8")) if sal.exists() else {}
    modelo = create_model("PP-Chart2Table", model_dir=a.modelo, device="cpu", cpu_threads=a.hilos)
    for e in ids:
        if e["id"] in out:
            continue
        img = cv2.imdecode(np.fromfile(str(Path(a.banco) / e["archivo"]), np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        res = next(iter(modelo.predict({"image": img}, max_new_tokens=a.max_tokens)))
        out[e["id"]] = {"texto": str(res["result"]), "segundos": round(time.perf_counter() - t0, 1)}
        sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
        print(e["id"], out[e["id"]]["segundos"], flush=True)


if __name__ == "__main__":
    main()
