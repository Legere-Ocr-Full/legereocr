"""Paridad de la secuencia OTSL y de las cajas: ONNX (``legereocr.tablas.tableformer``) contra la referencia en torch.

La referencia es el jsonl que escribe ``extraer_estructura.py`` (venv de Docling, torch). Mismo preprocesado de recortes
(``comun.preparar``). Se reportan: secuencias identicas, distancia de edicion cuando difieren y error maximo de cajas.

    LEGERE_MUESTRAS=... python -I -X utf8 paridad_onnx.py --ref otsl_fast.jsonl --onnx CARPETA --n 100 --salida p.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa" / "tablas_rivales"))
import comun  # noqa: E402


def edicion(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--hilos", type=int, default=0)
    ap.add_argument("--int8", default="", help="partes en INT8 dinamico: encoder,paso,bbox")
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    import numpy as np
    from legereocr.tablas.tableformer import EstructuraTableFormer
    muestras = comun.carpeta_muestras(None)
    refs = [json.loads(x) for x in a.ref.read_text(encoding="utf-8").splitlines() if x.strip()]
    refs = [r for r in refs if "otsl" in r]
    # repartido por bancos para que las 100 cubran los cuatro
    por_banco: dict[str, list] = {}
    for r in refs:
        por_banco.setdefault(r["banco"], []).append(r)
    k = max(1, a.n // max(1, len(por_banco)))
    elegidas = [r for b in por_banco.values() for r in b[:k]]
    perfil = None
    if a.hilos:
        class P:  # noqa: D401
            intra_op = a.hilos
        perfil = P()
    tf = EstructuraTableFormer(a.onnx, perfil, int8=tuple(x for x in a.int8.split(",") if x))
    res, iguales, ts = [], 0, []
    for r in elegidas:
        img = comun.preparar(comun.cargar_imagen(muestras, r["banco"], r["id"]), "auto")
        t0 = time.perf_counter()
        otsl, cajas, info = tf.predecir(img, topes=False)
        dt = time.perf_counter() - t0
        ts.append(dt)
        ok = otsl == r["otsl"]
        iguales += ok
        e = 0 if ok else edicion(otsl, r["otsl"])
        emax = None
        if cajas and r.get("cajas") and len(cajas) == len(r["cajas"]):
            emax = float(np.abs(np.asarray(cajas) - np.asarray(r["cajas"])).max())
        res.append({"banco": r["banco"], "id": r["id"], "igual": ok, "edicion": e, "n_ref": len(r["otsl"]), "n_onnx": len(otsl),
                    "cajas_ref": len(r.get("cajas", [])), "cajas_onnx": len(cajas), "err_caja_max": emax,
                    "s_onnx": round(dt, 3), "s_torch": r.get("s")})
        print(r["banco"], r["id"][:20], "IGUAL" if ok else f"DIF ed={e}", emax, f"{dt:.2f}s vs {r.get('s')}s", flush=True)
    n = len(res)
    errs = [x["err_caja_max"] for x in res if x["err_caja_max"] is not None]
    resumen = {"n": n, "secuencias_identicas": iguales, "edicion_total": sum(x["edicion"] for x in res),
               "err_caja_max": max(errs) if errs else None, "mediana_err_caja_max": float(np.median(errs)) if errs else None,
               "cajas_distinto_numero": sum(1 for x in res if x["cajas_ref"] != x["cajas_onnx"]),
               "mediana_s_onnx": float(np.median(ts)), "mediana_s_torch": float(np.median([x["s_torch"] for x in res if x["s_torch"]]))}
    a.salida.write_text(json.dumps({"resumen": resumen, "filas": res}, indent=1), encoding="utf-8")
    print(json.dumps(resumen))


if __name__ == "__main__":
    main()
