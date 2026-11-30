r"""Búsqueda guiada por el lector: cadenas cortas de operaciones fotométricas puntuadas por la confianza CTC de la página.

Automatiza el ensayo y error del usuario con el editor del celular: en cada paso prueba TODAS las operaciones del catálogo
sobre la mejor imagen hasta ahora, lee la página con el reconocedor y se queda con la que más sube la confianza media
(ponderada por caracteres); para cuando ninguna sube más de ``--delta`` o se llega a ``--prof``. Cada lectura queda en el
JSONL con su confianza Y su CER, para validar si la confianza sirve de guía (correlación y arrepentimiento frente al oráculo).

Uso: .venv\Scripts\python.exe -I -X utf8 benchmark\restauracion\fotometria\busqueda.py --banco b.json --salida o.jsonl
        [--conds c225,ll18] [--paginas gt_029,gt_030] [--ops apl,niv,...] [--prof 3] [--delta 0.003] [--puntaje conf|sumconf]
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
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--conds", default="")
    ap.add_argument("--paginas", default="")
    ap.add_argument("--ops", default="")
    ap.add_argument("--prof", type=int, default=3)
    ap.add_argument("--delta", type=float, default=0.003)
    ap.add_argument("--puntaje", default="conf")
    a = ap.parse_args()
    items = [i for b in a.banco for i in json.loads(b.read_text(encoding="utf-8"))]
    if a.conds:
        items = [i for i in items if i["cond"] in set(a.conds.split(","))]
    if a.paginas:
        items = [i for i in items if i["id"].split("__")[0] in set(a.paginas.split(","))]
    ops = a.ops.split(",") if a.ops else list(cadenas.OPS)
    hechos = set()
    if a.salida.exists():
        hechos = {r["id"] for r in map(json.loads, filter(str.strip, a.salida.read_text(encoding="utf-8").splitlines()))
                  if r.get("final")}
    lector = cadenas.Lector(pre=False)
    clave = lambda r: r[a.puntaje]                                   # noqa: E731
    with a.salida.open("a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in hechos:
                continue
            t0 = time.perf_counter()
            cur = cadenas.cargar(it["img"])
            cadena: list[str] = []
            lecturas = 0
            base = lector.leer(cur, it["gt"])
            actual = base
            historial = [{"cadena": "", "conf": base["conf"], "cer": base["cer"]}]

            def escribir(reg, cad, paso, **extra):
                reg = {k: v for k, v in reg.items() if k != "texto"}
                reg.update(id=it["id"], cond=it["cond"], cadena="+".join(cad), paso=paso, **extra)
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")

            escribir(base, [], 0)
            for paso in range(1, a.prof + 1):
                mejor, mejor_img, mejor_op = None, None, None
                for op in ops:
                    cand = cadenas.OPS[op](cur)
                    if cand.shape == cur.shape and np.array_equal(cand, cur):
                        continue
                    r = lector.leer(cand, it["gt"])
                    lecturas += 1
                    escribir(r, cadena + [op], paso)
                    if mejor is None or clave(r) > clave(mejor):
                        mejor, mejor_img, mejor_op = r, cand, op
                if mejor is None or clave(mejor) <= clave(actual) + (a.delta if a.puntaje == "conf" else 0.0):
                    break
                cadena.append(mejor_op)
                cur, actual = mejor_img, mejor
                historial.append({"cadena": "+".join(cadena), "conf": actual["conf"], "cer": actual["cer"]})
            escribir(actual, cadena, len(cadena), final=True, cer0=base["cer"], conf0=base["conf"], lecturas=lecturas,
                     seg=round(time.perf_counter() - t0, 1))
            fh.flush()
            print(it["id"], "+".join(cadena) or "-", base["cer"], "->", actual["cer"], flush=True)


if __name__ == "__main__":
    main()
