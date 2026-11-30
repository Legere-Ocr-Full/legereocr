"""Lista (separadas por «;») las carpetas con ``verdad.json`` de PlotQA que algún banco anterior usó.

    python -I p2_usados.py RAIZ1 [RAIZ2 ...]      # busca verdad.json con ids p<N> bajo cada raíz
"""
import json
import re
import sys
from pathlib import Path

carpetas = set()
for raiz in sys.argv[1:]:
    for f in Path(raiz).rglob("verdad.json"):
        try:
            d = json.loads(f.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if isinstance(d, list) and any(isinstance(e, dict) and re.fullmatch(r"p\d+", str(e.get("id", ""))) for e in d):
            carpetas.add(str(f.parent))
print(";".join(sorted(carpetas)))
