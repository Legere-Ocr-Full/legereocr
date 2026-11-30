"""Corre el corpus GT de fase 0 con UNA configuración (motor/detector/perfil) y guarda texto + tiempos.

Una configuración por proceso. Reusa ``benchmark/fase0/correr_legere.py`` (misma medición de texto) y
añade el tiempo de CPU del proceso por imagen (la pared es ruidosa con el host cargado).

    python cer_gt.py --nombre ov_eq --perfil equilibrado --motor openvino --salida r.json [--det det_v6_medium] [--n 0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
sys.argv, _argv = [sys.argv[0]], sys.argv            # correr_legere parsea sys.argv al importarse
import correr_legere as CL                           # noqa: E402
sys.argv = _argv

from legereocr import Legere                         # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--motor", default="")
    ap.add_argument("--det", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()

    env = {}
    if a.motor:
        env["LEGERE_MOTOR"] = a.motor
    if a.det:
        env["LEGERE_DET_MODELO"] = a.det
    CL._sanear_entorno(env)                          # ENV_BASE (NIVEL2=0, ARENA=0) + palancas
    manifest = json.loads((CL.DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"][:a.n] if a.n else manifest["items"]
    ocr = Legere(perfil=a.perfil, modelos_dir=CL.MODELOS)
    primera = CL.DIR_CORPUS / items[0]["variantes"]["limpia"]["archivo"]
    t0 = time.perf_counter()
    ocr.analizar(primera)
    calentamiento = round(time.perf_counter() - t0, 2)
    res = {}
    for item in items:
        for variante in CL.VARIANTES:
            c0 = time.process_time()
            reg = CL.medir_imagen(ocr, item, variante)
            reg["cpu_ms"] = round((time.process_time() - c0) * 1000, 1)
            res[f"{item['id']}__{variante}"] = {
                k: reg[k] for k in ("texto", "tiempo_ms", "cpu_ms", "n_lineas")}
    meta = {"nombre": a.nombre, "perfil": ocr.perfil.nombre, "det": ocr.perfil.det_modelo,
            "motor_pedido": ocr.perfil.motor, "calentamiento_s": calentamiento,
            "motor_env": os.environ.get("LEGERE_MOTOR")}
    a.salida.write_text(json.dumps({"meta": meta, "res": res}, ensure_ascii=False), encoding="utf-8")
    t = [v["tiempo_ms"] for v in res.values()]
    c = [v["cpu_ms"] for v in res.values()]
    print(f"{a.nombre}: {len(res)} imgs, pared media {sum(t)/len(t):.0f} ms, cpu media {sum(c)/len(c):.0f} ms")
    ocr.cerrar()


if __name__ == "__main__":
    main()
