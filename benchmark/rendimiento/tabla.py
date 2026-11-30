"""Resume un JSON de etapas.py: mediana por etapa (pared y CPU) y % del total."""
import json, statistics, sys
from pathlib import Path

def main(ruta, tipos=None):
    d = json.load(open(ruta, encoding="utf-8"))
    print("perfil", d["perfil"], d["perfil_efectivo"], "host", d["host_antes"], "->", d["host_despues"])
    for tipo, v in d["tipos"].items():
        if tipos and tipo not in tipos:
            continue
        reps = v["reps"]
        pw = statistics.median(r["pared_s"] for r in reps); pc = statistics.median(r["cpu_s"] for r in reps)
        n = reps[0]["n_paginas"]
        print(f"\n### {tipo} ({v['archivo']}, {n} pág): pared {pw:.2f}s (rango {min(r['pared_s'] for r in reps):.2f}-{max(r['pared_s'] for r in reps):.2f}) cpu {pc:.2f}s host_previo {[r['cpu_host_previo_pct'] for r in reps]}")
        claves = set().union(*[r["etapas"].keys() for r in reps])
        filas = []
        for k in claves:
            w = statistics.median(r["etapas"].get(k, {"pared_s": 0})["pared_s"] for r in reps)
            c = statistics.median(r["etapas"].get(k, {"cpu_s": 0})["cpu_s"] for r in reps)
            nn = reps[0]["etapas"].get(k, {"n": 0})["n"]
            filas.append((w, c, nn, k))
        filas.sort(reverse=True)
        for w, c, nn, k in filas[:22]:
            print(f"  {k:34s} pared {w:7.3f}s {100*w/pw:5.1f}%  cpu {c:7.3f}s {100*c/pc:5.1f}%  n={nn}")
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else None)
