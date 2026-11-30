r"""Conteo de sellos en el corpus real (SOLO LECTURA): imprime únicamente cifras, nunca texto ni nombres.

    .venv\Scripts\python.exe -I benchmark\sellos\real_conteo.py RAIZ [--paginas-max 12] [--salida real\conteo.json]

Por archivo: páginas, sellos localizados y sellos con texto leído (confianza >= 0.6 y >= 4 caracteres). El detalle por
archivo se guarda con un índice anónimo (sin ruta) en una carpeta gitignorada.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("raiz", type=Path)
ap.add_argument("--paginas-max", type=int, default=12)
ap.add_argument("--salida", type=Path, default=Path(__file__).resolve().parent / "real" / "conteo.json")
a = ap.parse_args()

from legereocr.api import Legere  # noqa: E402

archivos = sorted(p for p in a.raiz.rglob("*") if p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"))
lg = Legere(sellos=True)
filas, t0 = [], time.perf_counter()
for i, ruta in enumerate(archivos):
    try:
        doc = lg.analizar(ruta, paginas=slice(0, a.paginas_max))
    except Exception as e:  # noqa: BLE001
        filas.append({"n": i, "error": type(e).__name__})
        continue
    pags = doc.paginas
    hallados = [s for p in pags for s in p.diagnostico.get("sellos", [])]
    leidos = [s for s in hallados if s["confianza"] >= 0.6 and len(s["texto"].replace(" ", "")) >= 4]
    filas.append({"n": i, "paginas": len(pags), "con_sello": sum(1 for p in pags if p.diagnostico.get("sellos")),
                  "sellos": len(hallados), "leidos": len(leidos),
                  "formas": {f: sum(1 for s in hallados if s["forma"] == f) for f in ("circular", "ovalado", "rectangular")},
                  "con_fecha": sum(1 for s in leidos if s["fecha"])})
lg.cerrar()
a.salida.parent.mkdir(parents=True, exist_ok=True)
a.salida.write_text(json.dumps(filas), encoding="utf-8")
ok = [f for f in filas if "error" not in f]
print(f"archivos {len(archivos)} (errores {len(filas) - len(ok)}); páginas {sum(f['paginas'] for f in ok)}; "
      f"páginas con sello {sum(f['con_sello'] for f in ok)}; sellos {sum(f['sellos'] for f in ok)}; "
      f"leídos {sum(f['leidos'] for f in ok)}; con fecha {sum(f['con_fecha'] for f in ok)}; "
      f"circulares {sum(f['formas']['circular'] for f in ok)}, ovalados {sum(f['formas']['ovalado'] for f in ok)}, "
      f"rectangulares {sum(f['formas']['rectangular'] for f in ok)}; {time.perf_counter() - t0:.0f} s")
