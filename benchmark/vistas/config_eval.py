"""Evalua UNA configuracion fija (vistas, regla, umbral, delta) sobre capturas: CER base vs fusionado, IC95 pareado por grupo.

    python -I -X utf8 benchmark/vistas/config_eval.py DIR [DIR2] --vistas e12_clahe --umbral 0.8 [--regla mejor] [--delta 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analizar as A  # noqa: E402
import subconjunto as S  # noqa: E402
import vistas_lib as V  # noqa: E402


def evaluar(L, vistas, umbral, regla="mejor", delta=0.0):
    nombres = ["base"] + vistas
    E, C, T, ngt, grupos = S.preparar(L, nombres)
    sel = list(range(1, len(nombres)))
    e = S.errores(E, C, T, sel, regla, umbral, delta)
    d, lo, hi = V.boot_pareado(e, E[:, 0], ngt, grupos, B=2000)
    gate = C[:, 0] < umbral
    return dict(n=len(L), base=E[:, 0].sum() / ngt.sum(), fus=e.sum() / ngt.sum(), dif=d, lo=lo, hi=hi,
                gate=gate.mean(), mejoran=int((e < E[:, 0]).sum()), empeoran=int((e > E[:, 0]).sum()),
                err_base=int(E[:, 0].sum()), err_fus=int(e.sum()), nchars=int(ngt.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--vistas", required=True)
    ap.add_argument("--umbral", type=float, default=0.8)
    ap.add_argument("--regla", default="mejor")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--conds", default="")
    a = ap.parse_args()
    L = A.cargar(a.dirs)
    if a.conds:
        c = set(a.conds.split(",")); L = [l for l in L if l["cond"] in c]
    r = evaluar(L, a.vistas.split(","), a.umbral, a.regla, a.delta)
    sig = "*" if r["hi"] < 0 or r["lo"] > 0 else " "
    print(f"n={r['n']} chars={r['nchars']} gate={r['gate']:.1%} CER {r['base']:.4f} -> {r['fus']:.4f} "
          f"dif {r['dif']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]{sig} errores {r['err_base']}->{r['err_fus']} "
          f"mejoran {r['mejoran']} empeoran {r['empeoran']}")


if __name__ == "__main__":
    main()
