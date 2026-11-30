"""Desglose de la RAM de OpenVINO: working set tras importar, Core, leer y compilar cada modelo, 1a página y N páginas.

    LEGERE_REPO_DATOS=<raiz> python ovram_desglose.py --banco gt --n 10 --salida d.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rendimiento"))
import _comun as C  # noqa: E402
import ovram  # noqa: E402

C.salida_utf8()


def ws():
    return C.memoria_proceso()["ws_mb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", default="gt")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    ev = [("inicio", ws())]
    import numpy  # noqa: F401
    import cv2  # noqa: F401
    ev.append(("tras numpy+cv2", ws()))
    import openvino  # noqa: F401
    ev.append(("tras import openvino", ws()))
    from legereocr.motores import openvino_motor as om
    om._obtener_core()
    ev.append(("tras ov.Core()", ws()))
    orig = om.SesionOpenVINO.__init__

    def tracer(self, ruta, sha, hilos):
        antes = ws()
        orig(self, ruta, sha, hilos)
        ev.append((f"modelo {Path(ruta).name} (leer+compilar, {hilos} hilos)", ws(), round(ws() - antes, 1)))
    om.SesionOpenVINO.__init__ = tracer
    from legereocr import Legere
    ocr = Legere(perfil="equilibrado")
    ev.append(("tras Legere() (ctor)", ws()))
    rutas = ovram.paginas(a.banco, a.n)
    for i, r in enumerate(rutas, 1):
        ocr.analizar(r)
        if i in (1, 2, 3, 5, 10, 20, 40):
            ev.append((f"tras {i} páginas", ws(), C.memoria_proceso()["pico_ws_mb"]))
    ev.append(("final", ws(), C.memoria_proceso()["pico_ws_mb"]))
    Path(a.salida).write_text(json.dumps(ev), encoding="utf-8")
    for e in ev:
        print(e)
    ocr.cerrar()


main()
