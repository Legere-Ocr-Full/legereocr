r"""Iteración: aplica k pasadas (0..K) de una fórmula fotométrica, cada una sobre la salida de la anterior, y lee cada paso.

Por (imagen, k) guarda texto, CER, confianza CTC media de la página, y el cambio de la imagen respecto al paso anterior
(criterios de parada: convergencia de la imagen o confianza que deja de subir). JSONL reanudable.
Uso: .venv\Scripts\python.exe -I -X utf8 benchmark\restauracion\fotometria\iterar.py --banco b.json --formula niv --ks 5 --salida o.jsonl
     [--conds c225,ll18] [--pre]   (--pre: con el preprocesado normal de Legere encima; por defecto LEGERE_PRE=0)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cadenas  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, action="append", required=True)
    ap.add_argument("--formula", required=True)
    ap.add_argument("--ks", type=int, default=5)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--conds", default="")
    ap.add_argument("--paginas", default="")
    ap.add_argument("--pre", action="store_true")
    a = ap.parse_args()
    items = [i for b in a.banco for i in json.loads(b.read_text(encoding="utf-8"))]
    if a.conds:
        cs = set(a.conds.split(","))
        items = [i for i in items if i["cond"] in cs]
    if a.paginas:
        items = [i for i in items if i["id"].split("__")[0] in set(a.paginas.split(","))]
    hechos = set()
    if a.salida.exists():
        hechos = {(r["id"], r["k"]) for r in map(json.loads, filter(str.strip, a.salida.read_text(encoding="utf-8").splitlines()))}
    lector = cadenas.Lector(pre=a.pre)
    f = cadenas.FORMULAS[a.formula]
    with a.salida.open("a", encoding="utf-8") as fh:
        for it in items:
            if all((it["id"], k) in hechos for k in range(a.ks + 1)):
                continue
            cur = cadenas.cargar(it["img"])
            previo = None
            for k in range(a.ks + 1):
                cambio = 0.0
                t0 = time.perf_counter()
                if k:
                    nueva = f(cur)
                    cambio = float(np.mean(np.abs(nueva.astype(np.int16) - cur.astype(np.int16)))) / 255.0
                    cur = nueva
                t_f = time.perf_counter() - t0
                if (it["id"], k) in hechos:
                    continue
                if k and cambio == 0.0 and previo is not None:
                    reg = dict(previo)
                else:
                    reg = lector.leer(cur, it["gt"])
                reg.update(id=it["id"], cond=it["cond"], k=k, formula=a.formula, cambio=round(cambio, 5),
                           seg_f=round(t_f, 3), papel=float(np.percentile(cur, 90)), tinta=float(np.percentile(cur, 2)))
                previo = reg
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
            print(it["id"], flush=True)


if __name__ == "__main__":
    main()
