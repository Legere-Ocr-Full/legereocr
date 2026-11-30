r"""IC95 (bootstrap por página, 5000x, semilla 7) de la razón de tiempo total ON/OFF de ``verif_costo_real.py`` (modo ab).
  python -I -X utf8 ic_costo.py <jsonl> [<jsonl> ...]      (varios archivos = una sola muestra)"""
import json
import random
import sys
from pathlib import Path

filas = {}
for n_arch, ruta in enumerate(sys.argv[1:]):
    for l in Path(ruta).read_text(encoding="utf-8").splitlines():
        if l.strip():
            f = json.loads(l)
            if not f["d_on"].get("error") and not f["d_off"].get("error") and f["seg_off"] > 0:
                filas.setdefault((n_arch, f["i"]), f)
pares = [(f["seg_on"], f["seg_off"]) for f in filas.values()]
razon = lambda p: sum(a for a, _ in p) / sum(b for _, b in p)       # noqa: E731
rng = random.Random(7)
bs = sorted(razon([rng.choice(pares) for _ in pares]) for _ in range(5000))
print(f"n={len(pares)} razon ON/OFF {razon(pares):.3f}x IC95 [{bs[125]:.3f}, {bs[4874]:.3f}] (con carga)")
