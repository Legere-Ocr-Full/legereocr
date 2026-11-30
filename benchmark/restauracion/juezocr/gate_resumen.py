r"""Resume gate_real.py: por fuente, paginas, errores, disparos de la compuerta del juez (``abre``), de la propia, de la calibrada y de la
via de ``aplicar`` (medios > umbral), y tiempos medios/p95. Solo cifras. Uso: python -I gate_resumen.py g.jsonl"""
import json
import sys
from collections import defaultdict

import numpy as np

filas = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
por = defaultdict(list)
for r in filas:
    por[r["fuente"]].append(r)
print("%-9s %5s %4s %7s %7s %9s %9s %9s %9s" % ("fuente", "n", "err", "abre", "propia", "calibr", "fuera_rg", "t_es_ms", "t_comp_ms"))
for fu, rs in por.items():
    ok = [r for r in rs if "error" not in r]
    n = len(ok)
    fr = sum(r["motivo"] == "fuera_de_rango" for r in ok)
    te = np.array([r["t_es_borrosa"] for r in ok if r["motivo"] != "fuera_de_rango"] or [0.0]) * 1000
    tc = np.array([r["t_compuerta"] for r in ok]) * 1000
    print("%-9s %5d %4d %3d %3.0f%% %3d %3.0f%% %3d %3.0f%% %9d %4.0f/%4.0f %4.0f/%4.0f" % (
        fu, n, len(rs) - n, sum(r["abre"] for r in ok), 100 * sum(r["abre"] for r in ok) / max(n, 1),
        sum(r["propia"] for r in ok), 100 * sum(r["propia"] for r in ok) / max(n, 1),
        sum(r["calibrada"] for r in ok), 100 * sum(r["calibrada"] for r in ok) / max(n, 1), fr,
        te.mean(), np.percentile(te, 95), tc.mean(), np.percentile(tc, 95)))
