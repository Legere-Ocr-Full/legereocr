"""Evalúa fusiones (mejor confianza / ROVER / promedio de posteriores) sobre un subconjunto de vistas con compuerta por
confianza de la base.

    python -I -X utf8 benchmark/vistas/fusion_eval.py DIR [DIR2] --vistas a,b,c [--tipos mejor,rover,promedio]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analizar as A  # noqa: E402
import vistas_lib as V  # noqa: E402


def imprimir(base_cer, res, k):
    print(f"CER base {base_cer:.4f}  (K={k} lecturas por línea gateada)")
    for (t, u), (cer, d, lo, hi, frac) in res.items():
        sig = "*" if hi < 0 or lo > 0 else " "
        print(f"  {t:10s} umbral<{u:<5} gateadas {frac:6.1%}  CER {cer:.4f}  dif {d:+.4f} [{lo:+.4f},{hi:+.4f}]{sig}  costo≈{1 + frac * k:.2f}x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--vistas", required=True)
    ap.add_argument("--tipos", default="mejor,rover,promedio")
    ap.add_argument("--conds", default="")
    a = ap.parse_args()
    lineas = A.cargar(a.dirs)
    if a.conds:
        c = set(a.conds.split(","))
        lineas = [l for l in lineas if l["cond"] in c]
    nombres = ["base"] + (list(V.VISTAS) if a.vistas == "todas" else a.vistas.split(","))
    tabla = A.tabla_ctc_aprox() if "promedio" in a.tipos else None
    base, res = A.evaluar_fusion(lineas, nombres, tuple(a.tipos.split(",")), tabla=tabla)
    imprimir(base, res, len(nombres))


if __name__ == "__main__":
    main()
