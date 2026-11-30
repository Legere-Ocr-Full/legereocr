"""Quién está activo cuando el working set llega al pico (muestreo a 20 ms + inferencias activas por modelo).

    LEGERE_REPO_DATOS=<raíz con datos> python ovram2_pico.py --banco gt --n 20 --salida r.json
Anota, por cada conjunto de modelos en inferencia, el WS máximo visto, y el WS máximo en reposo (sin inferencias).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rendimiento"))
import _comun as C  # noqa: E402
from ovram import paginas  # noqa: E402

activas: Counter = Counter()
cand = threading.Lock()
maximos: dict[str, float] = {}
parar = False


def muestrear():
    while not parar:
        with cand:
            clave = ",".join(sorted(k for k, v in activas.items() if v)) or "reposo"
        ws = C.memoria_proceso()["ws_mb"]
        if ws > maximos.get(clave, 0):
            maximos[clave] = ws
        time.sleep(0.02)


def main():
    global parar
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", default="gt")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    from legereocr.motores import openvino_motor as om
    orig = om.SesionOpenVINO.run

    def run(self, s, f):
        k = self._ruta.stem
        with cand:
            activas[k] += 1
        try:
            return orig(self, s, f)
        finally:
            with cand:
                activas[k] -= 1

    om.SesionOpenVINO.run = run
    from legereocr import Legere
    ocr = Legere(perfil="equilibrado")
    th = threading.Thread(target=muestrear, daemon=True)
    th.start()
    for r in paginas(a.banco, a.n):
        ocr.analizar(r)
    parar = True
    ocr.cerrar()
    top = dict(sorted(maximos.items(), key=lambda kv: -kv[1])[:12])
    Path(a.salida).write_text(json.dumps(top, indent=1), encoding="utf-8")
    print(json.dumps(top, indent=1))


if __name__ == "__main__":
    main()
