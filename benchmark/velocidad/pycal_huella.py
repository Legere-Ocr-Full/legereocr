r"""Huella de salida (sha256 del Documento sin tiempos) y perfil cProfile de la latencia de una pagina suelta.

  python -I -X utf8 benchmark/velocidad/pycal_huella.py huella TRABAJO.json SALIDA.json [--limite N]
  python -I -X utf8 benchmark/velocidad/pycal_huella.py perfil TRABAJO.json SALIDA.pstats [--limite N]

TRABAJO.json = lista de preparar_muestra.py (o de preparar_xfund.py). Un worker x 8 hilos, bucle de analizar.
"""
from __future__ import annotations

import argparse
import cProfile
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("PYCAL_RAIZ") or str(RAIZ))   # PYCAL_RAIZ: otro arbol (la base) para comparar
CLAVES_TIEMPO = ("tiempos_ms", "tiempos", "tiempo_ms")


def limpiar(o):
    if isinstance(o, dict):
        return {k: limpiar(v) for k, v in o.items() if k not in CLAVES_TIEMPO}
    if isinstance(o, (list, tuple)):
        return [limpiar(v) for v in o]
    return o


def huella(doc) -> str:
    d = limpiar(dataclasses.asdict(doc))
    txt = json.dumps(d, ensure_ascii=False, sort_keys=True, default=repr)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def crear():
    os.environ.setdefault("LEGERE_ARENA", "0")
    os.environ["LEGERE_MOTOR"] = "ort"
    from legereocr import Legere
    kw = {"perfil": "equilibrado"}
    m = os.environ.get("LEGERE_MODELOS_DIR") or os.environ.get("LEGERE_MODELOS")
    if m:
        kw["modelos_dir"] = m
    return Legere(**kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["huella", "perfil"])
    ap.add_argument("trabajo", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--intra", type=int, default=8)
    a = ap.parse_args()
    os.environ["LEGERE_WORKERS"] = "1"
    os.environ["LEGERE_INTRA"] = str(a.intra)
    trabajo = json.loads(a.trabajo.read_text(encoding="utf-8"))
    if a.limite:
        trabajo = trabajo[: a.limite]
    import legereocr
    print("paquete:", Path(legereocr.__file__).resolve().parent, file=sys.stderr)
    lg = crear()
    lg.analizar(trabajo[0]["ruta"])          # calienta sesiones
    if a.modo == "huella":
        res = {}
        for t in trabajo:
            t0 = time.perf_counter()
            doc = lg.analizar(t["ruta"])
            res[t["clave"]] = {"h": huella(doc), "s": round(time.perf_counter() - t0, 4)}
        a.salida.write_text(json.dumps(res, indent=0), encoding="utf-8")
    else:
        pr = cProfile.Profile()
        pr.enable()
        for t in trabajo:
            lg.analizar(t["ruta"])
        pr.disable()
        pr.dump_stats(str(a.salida))
    lg.cerrar()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
