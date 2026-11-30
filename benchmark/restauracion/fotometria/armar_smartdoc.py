r"""Banco SmartDoc-QA (30 fotos de celular, 4 luces L2-L4, con verdad por página): ``armar_smartdoc.py --salida banco_sd.json``."""
from __future__ import annotations

import sys
import os
import argparse
import json
import re
from pathlib import Path

DIR = Path(os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "smartdoc_qa"))

ap = argparse.ArgumentParser()
ap.add_argument("--salida", type=Path, required=True)
a = ap.parse_args()
banco = []
for f in sorted((DIR / "img").glob("*.jpg")):
    m = re.search(r"_D(\d+)_(L\d)_", f.name)
    d, luz = m.group(1), m.group(2)
    banco.append({"id": f"D{d}__sd{luz}", "cond": f"sd{luz}", "img": str(f), "gt": str(DIR / "gt" / f"page_{d}.txt")})
a.salida.write_text(json.dumps(banco), encoding="utf-8")
print(len(banco))
