"""A/B intercalado de variantes de OpenVINO (RAM pico, velocidad relativa, texto idéntico).

    python ab_ovram.py --py <python con openvino> --banco gt --n 20 --rondas 2 --dir <salida> \
        base= "cache0=LEGERE_OV_PROPS=CPU_RUNTIME_CACHE_CAPACITY=0" ...
Cada argumento ``nombre=VAR=val;VAR2=val`` es una variante (``base=`` sin cambios). Corre A B C A B C ... de a un
proceso, cada uno con ``ovram.py``. Los comandos pesados deben lanzarse bajo ``benchmark/con_tope.py``.
La razón de tiempo es por página emparejada (variante/base, misma ronda), IC95 por bootstrap sobre páginas.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def correr(py, nombre, entorno, banco, n, salida):
    env = dict(os.environ)
    env.update(entorno)
    subprocess.run([py, str(AQUI / "ovram.py"), "--banco", banco, "--n", str(n), "--nombre", nombre,
                    "--salida", str(salida)], env=env, check=True)
    return json.loads(Path(salida).read_text(encoding="utf-8"))


def ic95_razon(base, otra, semilla=7):
    """Razón de tiempos por página emparejada (media geométrica) con IC95 bootstrap."""
    import math
    rs = [math.log(b / a) for a, b in zip(base, otra) if a > 0 and b > 0]
    rng = random.Random(semilla)
    medias = sorted(statistics.fmean(rng.choice(rs) for _ in rs) for _ in range(2000))
    return math.exp(statistics.fmean(rs)), math.exp(medias[50]), math.exp(medias[1949])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", required=True)
    ap.add_argument("--banco", default="gt")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--rondas", type=int, default=2)
    ap.add_argument("--dir", required=True)
    ap.add_argument("variantes", nargs="+")
    a = ap.parse_args()
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    var = {}
    for v in a.variantes:
        nombre, _, resto = v.partition("=")
        var[nombre] = dict(p.split("=", 1) for p in resto.split(";") if "=" in p)
    res = {k: [] for k in var}
    for r in range(a.rondas):
        for nombre, entorno in var.items():
            res[nombre].append(correr(a.py, nombre, entorno, a.banco, a.n, out / f"{a.banco}_{nombre}_{r}.json"))
    primera = next(iter(var))
    resumen = {}
    for nombre, rs in res.items():
        fila = {"pico_mb": [x["pico_ws_mb"] for x in rs], "pared_s": [x["pared_s"] for x in rs],
                "ctor_s": [x["t_ctor_s"] for x in rs], "ws_final": [x["serie"][-1]["ws_mb"] for x in rs],
                "ws_p1": [x["serie"][0]["ws_mb"] for x in rs],
                "identico_a_base": all(x["textos"] == res[primera][0]["textos"] for x in rs)}
        t_base = [p["s"] for x in res[primera] for p in x["serie"]]
        t_var = [p["s"] for x in rs for p in x["serie"]]
        fila["razon_tiempo"] = ic95_razon(t_base, t_var) if len(t_base) == len(t_var) else None
        c_base = [p["cpu"] for x in res[primera] for p in x["serie"]]
        c_var = [p["cpu"] for x in rs for p in x["serie"]]
        fila["razon_cpu"] = ic95_razon(c_base, c_var) if len(c_base) == len(c_var) else None
        resumen[nombre] = fila
    (out / f"resumen_{a.banco}.json").write_text(json.dumps(resumen, indent=1), encoding="utf-8")
    for k, f in resumen.items():
        print(k, "pico", f["pico_mb"], "pared", f["pared_s"], "ident", f["identico_a_base"], "razon", f["razon_tiempo"], "razon_cpu", f["razon_cpu"])


if __name__ == "__main__":
    main()
