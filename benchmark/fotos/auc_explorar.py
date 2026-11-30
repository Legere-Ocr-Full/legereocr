r"""AUC de cada senal de relectura (salida de ``explorar_relectura.py``) contra la confianza, para «CER >= 0.3».

    .venv\Scripts\python.exe -I -X utf8 benchmark\fotos\auc_explorar.py expl.json [--cer 0.3]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auc_relectura import auc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--cer", type=float, default=0.3)
    a = ap.parse_args()
    filas = json.loads(Path(a.json).read_text(encoding="utf-8"))
    y = [f["cer"] >= a.cer for f in filas]
    print(f"renglones {len(filas)}, malos {sum(y)}")

    def rep(nombre, v):
        pos = [x for x, t in zip(v, y) if t]
        neg = [x for x, t in zip(v, y) if not t]
        print(f"{nombre:34} AUC {auc(pos, neg):.3f}")
    rep("confianza (-conf)", [-f["conf"] for f in filas])
    nombres = sorted({k for f in filas for k in f["v"]})
    for k in nombres:
        rep(f"d[{k}]", [f["v"].get(k, [0, 1])[0] for f in filas])
        rep(f"-conf[{k}]", [-f["v"].get(k, [0, 1])[1] for f in filas])
    D = lambda f: [f["v"][k][0] for k in f["v"]]
    C = lambda f: [f["v"][k][1] for k in f["v"]]
    rep("d max (todas)", [max(D(f) or [0]) for f in filas])
    rep("d media (todas)", [statistics.fmean(D(f) or [0]) for f in filas])
    rep("conf min entre variantes", [-min(C(f) or [1]) for f in filas])
    rep("conf media variantes", [-statistics.fmean(C(f) or [1]) for f in filas])
    rep("media(conf original, variantes)", [-statistics.fmean([f["conf"]] + (C(f) or [])) for f in filas])
    rep("d media - conf", [statistics.fmean(D(f) or [0]) - f["conf"] for f in filas])
    for u in (0.1, 0.2, 0.3):
        rep(f"frac variantes con d>={u}", [sum(d >= u for d in D(f)) / max(1, len(D(f))) for f in filas])
    # variantes horizontales / de escala por separado
    for grupo in (("x70", "x85", "x115", "x140"), ("e50", "e70", "e85", "e120", "e150"), ("b10", "b20", "otsu", "j25", "clahe")):
        rep(f"d max {grupo[0]}..", [max([f["v"][k][0] for k in grupo if k in f["v"]] or [0]) for f in filas])


if __name__ == "__main__":
    main()
