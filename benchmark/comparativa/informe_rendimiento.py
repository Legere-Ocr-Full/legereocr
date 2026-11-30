"""Medición y tablas reproducibles de recursos, latencia, costo y Pareto.

``medir`` delega en ``correr_recursos.py`` y conserva todo dentro de ``--salida``.
No exige OpenVINO, VNNI, GPU ni rutas fijas. Los intérpretes se pasan por
opción; Paddle es opcional. ``informe`` también puede leer una corrida anterior.

  python -I benchmark/comparativa/informe_rendimiento.py medir --salida DIR \
      --python-legere .venv/Scripts/python.exe --python-paddle .venv-paddle/Scripts/python.exe
  python -I benchmark/comparativa/informe_rendimiento.py informe DIR \
      --calidad gt_comparacion.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
CELDAS = ["legere-equilibrado-ort", "legere-maximo-ort", "paddle-v5mobile-ort", "paddle-v5server-ort"]
CALIDAD = {
    "legere-equilibrado-ort": "legere-equilibrado",
    "legere-maximo-ort": "legere-maximo",
    "legere-equilibrado-ov": "legere-equilibrado",
    "legere-maximo-ov": "legere-maximo",
    "paddle-v5mobile-ort": "paddle-mejor",
    "paddle-v5server-ort": "paddle-servidor",
}


def cargar(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def percentil(valores: list[float], q: float) -> float | None:
    if not valores:
        return None
    xs = sorted(valores)
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def mediana(valores):
    valores = [x for x in valores if x is not None]
    return statistics.median(valores) if valores else None


def latencias(raw: Path) -> dict[str, list[dict]]:
    salida: dict[str, list[dict]] = {}
    if not raw.exists():
        return salida
    rutas = list(raw.glob("estable_*.jsonl")) + list(raw.glob("resultados_paddle_*_estable_*.jsonl"))
    for ruta in rutas:
        m = re.search(r"estable_(.+)_r\d+_\d+\.jsonl$", ruta.name)
        if not m:
            continue
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            try:
                reg = json.loads(linea)
                if "error" not in reg and "tiempo_ms" in reg:
                    salida.setdefault(m.group(1), []).append(reg)
            except json.JSONDecodeError:
                pass
    return salida


def informe(args) -> int:
    d = args.salida
    estable = cargar(d / "rec_estable.json")
    lat = latencias(d / "raw")
    filas = []
    for celda in dict.fromkeys(r["celda"] for r in estable):
        rs = [r for r in estable if r["celda"] == celda]
        regs = lat.get(celda, [])
        tiempos = [r["tiempo_ms"] / 1000 for r in regs]
        n = sum(r["n_paginas"] for r in rs)
        cpu = sum(sum(r["cpu_proceso_s"]) for r in rs)
        fila = {
            "celda": celda,
            "rondas": len(rs),
            "n_latencias": len(regs),
            "s_pag_mediana": mediana([r.get("s_pag_mediana") for r in rs]),
            "p50_s": percentil(tiempos, 0.50),
            "p90_s": percentil(tiempos, 0.90),
            "p99_s": percentil(tiempos, 0.99),
            "cpu_h_1000": cpu * 1000 / (n * 3600) if n else None,
            "ram_pico_mediana_mb": mediana([r["ram_pico_ws_mb"][0] for r in rs if r["ram_pico_ws_mb"]]),
            "ram_pico_max_mb": max((r["ram_pico_ws_mb"][0] for r in rs if r["ram_pico_ws_mb"]), default=None),
        }
        filas.append(fila)
    lineas = ["# Rendimiento, latencia y costo", "",
              "Percentiles calculados sobre las páginas crudas conservadas; ``n`` muestra la cobertura real, "
              "que puede ser menor que rondas × páginas si faltan JSONL. p99 es exploratorio con muestras pequeñas. "
              "CPU-h/1000 usa la CPU total del proceso dividida por sus páginas; RAM es pico del árbol.", "",
              "| celda | rondas | n | p50 s | p90 s | p99 s | CPU-h/1000 | RAM pico mediana MB | RAM máx MB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for f in filas:
        def fmt(k, nd=3):
            return "-" if f[k] is None else f"{f[k]:.{nd}f}"
        lineas.append(f"| {f['celda']} | {f['rondas']} | {f['n_latencias']} | {fmt('p50_s')} | {fmt('p90_s')} | "
                      f"{fmt('p99_s')} | {fmt('cpu_h_1000')} | {fmt('ram_pico_mediana_mb', 1)} | {fmt('ram_pico_max_mb', 1)} |")
    pareto = []
    if args.calidad:
        calidad = cargar(args.calidad)["agregados"]
        for f in filas:
            clave = CALIDAD.get(f["celda"])
            if clave in calidad:
                p = {**f, "cer_micro": calidad[clave]["global"]["cer_micro"]}
                pareto.append(p)
        lineas += ["", "## Calidad-velocidad", "",
                   "CER y tiempo provienen de corridas distintas sobre la misma configuración; no se interpolan.", "",
                   "| celda | CER micro | s/pág mediana | p90 s | CPU-h/1000 |", "|---|---:|---:|---:|---:|"]
        for p in pareto:
            lineas.append(f"| {p['celda']} | {p['cer_micro']:.5f} | {p['s_pag_mediana']:.3f} | "
                          f"{p['p90_s']:.3f} | {p['cpu_h_1000']:.3f} |")
        with (d / "pareto.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["celda", "cer_micro", "s_pag_mediana", "p90_s", "cpu_h_1000"])
            w.writeheader()
            w.writerows({k: p[k] for k in w.fieldnames} for p in pareto)
    (d / "rendimiento.json").write_text(json.dumps({"filas": filas, "pareto": pareto}, indent=1), encoding="utf-8")
    (d / "rendimiento.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas))
    return 0


def medir(args) -> int:
    d = args.salida.resolve()
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LEGERE_PY=str(args.python_legere.resolve()), COMPARATIVA_TMP=str(d))
    if args.python_paddle:
        env["COMPARATIVA_PY_PADDLE"] = str(args.python_paddle.resolve())
    celdas = args.solo or CELDAS[: (4 if args.python_paddle else 2)]
    for modo in ("estable", "frio", "rendimiento"):
        cmd = [sys.executable, "-I", "-X", "utf8", str(AQUI / "correr_recursos.py"),
               "--modo", modo, "--rondas", str(args.rondas), "--salida", str(d / f"rec_{modo}.json"),
               "--imgs", str(args.imgs), "--afinidad", args.afinidad, "--solo", *celdas]
        subprocess.run(cmd, check=True, env=env)
    args.calidad = None
    return informe(args)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for nombre in ("medir", "informe"):
        p = sp.add_parser(nombre)
        p.add_argument("salida", type=Path)
        p.add_argument("--calidad", type=Path)
        if nombre == "medir":
            p.add_argument("--python-legere", type=Path, required=True)
            p.add_argument("--python-paddle", type=Path)
            p.add_argument("--rondas", type=int, default=3)
            p.add_argument("--imgs", type=int, default=20)
            p.add_argument("--afinidad", default="0x5555")
            p.add_argument("--solo", nargs="*")
        p.set_defaults(f=medir if nombre == "medir" else informe)
    args = ap.parse_args()
    return args.f(args)


if __name__ == "__main__":
    raise SystemExit(main())
