"""Costo de la estructura de TableFormer: ONNX (sin torch) contra torch, INTERCALADOS por tabla en la misma corrida.

Mide solo la estructura (no el OCR): ``EstructuraTableFormer.rejilla`` (ONNX Runtime) frente a ``cliente_tf`` (proceso torch del
venv de Docling, ``TF_PYTHON``). Las dos usan los mismos hilos. Tiempos CON CARGA de la máquina: valen como cociente, no como cifra.

    LEGERE_MUESTRAS=... TF_PYTHON=... DOCLING_ARTIFACTS_PATH=... python -I -X utf8 costo_onnx.py --onnx CARPETA --n 10 --salida c.json
Bajo ``benchmark/con_tope.py --gb 8``.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa" / "tablas_rivales"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10, help="tablas por banco")
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--sin-torch", action="store_true")
    ap.add_argument("--variantes", default="fp32", help="coma: fp32, paso (INT8 solo el paso), todo (INT8 de las tres partes)")
    ap.add_argument("--hilos-paso", type=int, default=1)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    from legereocr.tablas.tableformer import EstructuraTableFormer

    class P:
        intra_op = a.hilos
    muestras = comun.carpeta_muestras(None)
    mapa = {"fp32": (), "paso": ("paso",), "todo": ("encoder", "paso", "bbox")}
    variantes = {v: EstructuraTableFormer(a.onnx, P(), int8=mapa[v], hilos_paso=a.hilos_paso) for v in a.variantes.split(",")}
    onnx = variantes[next(iter(variantes))]
    torch_ = None
    if not a.sin_torch:
        from cliente_tf import EstructuraTableFormer as ClienteTorch
        torch_ = ClienteTorch("fast", hilos=a.hilos)
    filas = []
    primera = comun.preparar(comun.cargar_imagen(muestras, "fintabnet", comun.items(muestras, "fintabnet", 1)[0]["id"]), "auto")
    for v in variantes.values():
        v.rejilla(primera)
    print("warm onnx", flush=True)
    if torch_:
        torch_.rejilla(primera); print("warm torch", flush=True)
    for banco in comun.BANCOS:
        for it in comun.items(muestras, banco, a.n):
            img = comun.preparar(comun.cargar_imagen(muestras, banco, it["id"]), "auto")
            tv, cpu = {}, {}
            for nombre, v in variantes.items():
                t0, c0 = time.perf_counter(), time.process_time()
                v.rejilla(img)
                tv[nombre], cpu[nombre] = round(time.perf_counter() - t0, 3), round(time.process_time() - c0, 3)
            t_onnx = tv[next(iter(tv))]
            pasos = onnx.ultimo.get("pasos")
            t_torch = None
            if torch_:
                t0 = time.perf_counter()
                torch_.rejilla(img)
                t_torch = time.perf_counter() - t0
            filas.append({"banco": banco, "id": it["id"], "onnx": round(t_onnx, 3), "torch": t_torch and round(t_torch, 3),
                          "variantes": tv, "cpu": cpu, "pasos": pasos, "px": list(img.shape[:2])})
            print(banco, filas[-1]["onnx"], filas[-1]["torch"], pasos, flush=True)
    if torch_:
        torch_.cerrar()
    por_var = {v: {"mediana_s": st.median(f["variantes"][v] for f in filas), "mediana_cpu_s": st.median(f["cpu"][v] for f in filas),
                   "total_s": round(sum(f["variantes"][v] for f in filas), 2)} for v in variantes}
    res = {"variantes": por_var, "n": len(filas), "hilos": a.hilos, "mediana_onnx": st.median(f["onnx"] for f in filas),
           "p90_onnx": sorted(f["onnx"] for f in filas)[int(0.9 * len(filas))]}
    if torch_:
        res.update(mediana_torch=st.median(f["torch"] for f in filas),
                   p90_torch=sorted(f["torch"] for f in filas)[int(0.9 * len(filas))],
                   cociente_medianas=res["mediana_onnx"] / st.median(f["torch"] for f in filas))
    a.salida.write_text(json.dumps({"resumen": res, "filas": filas}, indent=1), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
