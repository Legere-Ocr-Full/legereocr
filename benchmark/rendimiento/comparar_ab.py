"""Resume corridas de ab_e2e.py: mediana/dispersión por configuración (ronda >=1) e igualdad de texto."""
import json, statistics, sys, glob
from collections import defaultdict

def main(patron):
    por = defaultdict(list)
    for ruta in sorted(glob.glob(patron)):
        d = json.load(open(ruta, encoding="utf-8"))
        por[d["nombre"]].append(d)
    ref_sha = None
    print(f"{'config':28s} {'n':>2s} {'s/pág med':>9s} {'rango':>13s} {'cpu s/pág':>9s} {'pico MB':>8s} {'cpu host':>10s} sha")
    for nombre, ds in por.items():
        spp, cpp, pico, host, shas = [], [], [], [], set()
        for d in ds:
            rs = d["rondas"][1:] if len(d["rondas"]) > 1 else d["rondas"]
            for r in rs:
                spp.append(r["s_por_pagina"]); cpp.append(r["cpu_s"] / r["n_paginas"]); shas.add(r["sha_texto"])
            pico.append(d["pico_ws_mb"]); host.append(d["host_antes"]["cpu_host_pct"])
        print(f"{nombre:28s} {len(spp):2d} {statistics.median(spp):9.3f} {min(spp):6.3f}-{max(spp):6.3f} {statistics.median(cpp):9.3f} {statistics.median(pico):8.0f} {statistics.median(host):9.0f}% {','.join(sorted(shas))}")
if __name__ == "__main__":
    main(sys.argv[1])
