"""E1: RAM tras cada página junto con peticiones (InferRequest) creadas, formas distintas vistas y máximo por modelo.

    LEGERE_REPO_DATOS=<raiz> python ovram_e1.py --banco gt --n 20 --salida e1.json   (variantes por entorno LEGERE_OV_*)
Si el RSS salta cuando aparece una forma MÁXIMA nueva -> peticiones con búfer del máximo (H1); si crece con cada forma
nueva, aunque sea chica -> caché de ejecutores por forma (H2).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rendimiento"))
import _comun as C  # noqa: E402
import ovram  # noqa: E402

C.salida_utf8()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", default="gt")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    from legereocr.motores import openvino_motor as om
    est = {"peticiones": 0, "formas": {}, "maximo": {}}
    cand = threading.Lock()
    orig = om.SesionOpenVINO.run

    def run(self, salidas, alimentacion):
        nombre = self._ruta.name
        for v in alimentacion.values():
            with cand:
                est["formas"].setdefault(nombre, set()).add(tuple(v.shape))
                m = est["maximo"].get(nombre, 0)
                est["maximo"][nombre] = max(m, int(v.size))
        previo = len(getattr(self._local, "p", None) or {})
        r = orig(self, salidas, alimentacion)
        if len(self._local.p) > previo:
            with cand:
                est["peticiones"] += 1
        return r
    om.SesionOpenVINO.run = run
    from legereocr import Legere
    ocr = Legere(perfil="equilibrado")
    filas = []
    for i, r in enumerate(ovram.paginas(a.banco, a.n), 1):
        ocr.analizar(r)
        with cand:
            fila = {"pag": i, "ws_mb": C.memoria_proceso()["ws_mb"], "peticiones": est["peticiones"],
                    "formas": {k: len(v) for k, v in est["formas"].items()},
                    "max_elems": dict(est["maximo"])}
        filas.append(fila)
        print(json.dumps(fila), flush=True)
    Path(a.salida).write_text(json.dumps(filas), encoding="utf-8")
    ocr.cerrar()


if __name__ == "__main__":
    main()
