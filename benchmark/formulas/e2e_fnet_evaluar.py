r"""Solo la evaluación de ``e2e_fnet.py`` (si la corrida se cortó antes): ED de las dos carpetas de predicción.

    python -I -X utf8 benchmark\formulas\e2e_fnet_evaluar.py --etiqueta fnet --datos RUTA [--salida CARPETA]
"""
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
sys.path.insert(0, str(RAIZ / "benchmark" / "formulas"))
import e2e_omnidoc as E   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--etiqueta", required=True)
ap.add_argument("--datos", required=True)
ap.add_argument("--salida", default=str(RAIZ / "benchmark" / "formulas" / "resultados"))
a = ap.parse_args()
E.BASE = B = Path(a.datos)
res = {l: E._evaluar(f"{a.etiqueta}_{l}", B / f"gt_{a.etiqueta}.json", B / "pred" / f"{a.etiqueta}_{l}") for l in ("bucle", "var")}
Path(a.salida, f"e2e_{a.etiqueta}_ed.json").write_text(json.dumps(res, indent=1), encoding="utf8")
print(json.dumps(res))
