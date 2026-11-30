"""Convierte el banco de la SEGUNDA VERIFICACION (`benchmark/verificacion/expediente/v2_casillas.py`, semillas 30000+,
generador de otra mano: etiqueta a la izquierda, glifos Unicode de caja, tablas con rejilla, 14-60 px) al formato de
`ajeno.py` para medirlo con el mismo evaluador.

  externos.py v2 --salida DIR [--n 60]       luego:  ajeno.py grabar --datos DIR --pkl PKL ; ajeno.py dividir ...
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
V2 = AQUI.parent / "verificacion" / "expediente" / "v2_casillas.py"


def convertir_v2(salida, n):
    spec = importlib.util.spec_from_file_location("v2c", V2)
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    tmp = Path(tempfile.mkdtemp(prefix="v2gen_"))
    v2.gen(tmp, n)
    meta = json.loads((tmp / "verdad.json").read_text())
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    out = []
    for m in meta:
        pref = "t" if m["tipo"] == "texto" else "p"
        shutil.copy(tmp / f"{pref}{m['sem']}.png", salida / f"p{m['sem']}.png")
        ver = [{"caja": v["caja"], "estado": v["estado"], "kind": "celda" if False else "cuadro", "marca": v["modo"],
                "lado": v["lado"], "pegada": 0, "familia": "v2_" + m["tipo"], "forma": "cuadrada"} for v in m["verdad"]]
        out.append({"sem": m["sem"], "familia": "texto" if m["tipo"] == "texto" else "v2_" + m["tipo"],
                    "cond": m["cond"], "giro": 0.0, "verdad": ver})
    (salida / "verdad.json").write_text(json.dumps(out))
    shutil.rmtree(tmp, ignore_errors=True)
    print(len(out), "paginas;", sum(len(o["verdad"]) for o in out), "casillas")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("banco")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    convertir_v2(a.salida, a.n)
