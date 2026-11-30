r"""Oráculo por imagen: lee cada imagen del banco con TODAS las recetas de ``recetas_duras.RECETAS`` (sin ``pre``) y guarda
confianza y CER de cada lectura. El techo con lo que ya existe es el mínimo CER por imagen; la selección por confianza
total (``sumconf``) o por nº de caracteres se evalúa con ``resumen_oraculo.py``.

Uso: .venv\Scripts\python.exe -I -X utf8 benchmark\restauracion\fotometria\oraculo.py --banco b.json --salida o.jsonl
        [--paginas gt_033,gt_034] [--conds r5] [--recetas id,niv]
JSONL reanudable: una línea por (imagen, receta).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cadenas  # noqa: E402
import recetas_duras  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--paginas", default="")
    ap.add_argument("--conds", default="")
    ap.add_argument("--recetas", default="")
    a = ap.parse_args()
    items = json.loads(a.banco.read_text(encoding="utf-8"))
    if a.conds:
        items = [i for i in items if i["cond"] in set(a.conds.split(","))]
    if a.paginas:
        items = [i for i in items if i["base"] in set(a.paginas.split(","))]
    nombres = a.recetas.split(",") if a.recetas else list(recetas_duras.RECETAS)
    hechos = set()
    if a.salida.exists():
        for l in a.salida.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                hechos.add((r["id"], r["receta"]))
    lector = cadenas.Lector(pre=False)
    with a.salida.open("a", encoding="utf-8") as fh:
        for it in items:
            img = cadenas.cargar(it["img"])
            t0 = time.perf_counter()
            for nom in nombres:
                if (it["id"], nom) in hechos:
                    continue
                try:
                    out = recetas_duras.RECETAS[nom](img)
                    r = lector.leer(out, it["gt"])
                except Exception as e:                                          # noqa: BLE001
                    r = {"error": type(e).__name__ + str(e)[:60], "cer": 9.0, "conf": 0.0, "nchar": 0, "sumconf": 0.0, "dist": 1, "n": 1}
                r.pop("texto", None)
                r.update(id=it["id"], cond=it["cond"], receta=nom)
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
            print(it["id"], round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
