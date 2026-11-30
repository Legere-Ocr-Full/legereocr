"""Ruta real ``Legere.leer_grafico(img, modelo=True)`` con la puerta: miniatura, un gráfico legible, la matriz vacía y
la puerta apagada.

    python -I e2e_puerta.py MODELOS BANCO_POSITIVOS SALIDA_JSON      # BANCO con verdad.json (p. ej. sintA)
Bajo benchmark/con_tope.py --gb 8.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_WT") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))
import cv2  # noqa: E402
import numpy as np  # noqa: E402


def resumen(g, t) -> dict:
    return {"tipo": g.tipo, "origen": g.origen, "celdas": len(g.tabla(True)), "avisos": g.avisos[:3], "segundos": round(t, 1)}


def main() -> None:
    from legereocr import Legere
    modelos, banco, sal = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    ver = json.loads((banco / "verdad.json").read_text(encoding="utf8"))
    e = next(x for x in ver if x["tipo"] == "lineas")                 # F2 no lee líneas: pasa por el modelo
    img = cv2.imdecode(np.fromfile(str(banco / e["archivo"]), np.uint8), cv2.IMREAD_COLOR)
    leg = Legere(modelos_dir=modelos)
    res = {}
    for nombre, im in (("grafico_lineas", img), ("miniatura_40x30", cv2.resize(img, (40, 30), interpolation=cv2.INTER_AREA))):
        t0 = time.perf_counter()
        res[nombre] = resumen(leg.leer_grafico(im, modelo=True), time.perf_counter() - t0)
        print(nombre, res[nombre], flush=True)
    os.environ["LEGERE_GRAFICOS_ANCLAJE"] = "0"
    t0 = time.perf_counter()
    res["miniatura_40x30_sin_puerta"] = resumen(leg.leer_grafico(cv2.resize(img, (40, 30), interpolation=cv2.INTER_AREA), modelo=True),
                                                time.perf_counter() - t0)
    print("miniatura sin puerta", res["miniatura_40x30_sin_puerta"], flush=True)
    del os.environ["LEGERE_GRAFICOS_ANCLAJE"]
    try:
        leg.leer_grafico(np.zeros((0, 0, 3)), modelo=True)
        res["matriz_vacia"] = "sin error"
    except Exception as exc:  # noqa: BLE001
        res["matriz_vacia"] = f"{type(exc).__name__}: {exc}"
    print(res["matriz_vacia"], flush=True)
    sal.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
