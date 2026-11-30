r"""Reglas de aceptación de las bandas, simuladas sobre lo medido (sin re-correr): TEDS pareado con IC95 (bootstrap 10000).

Una medición con la compuerta vigente y otra sin bandas bastan: una regla más estricta solo decide, por tabla, cuál de
las dos lecturas se queda. Entradas: los .jsonl de ``benchmark/verificacion/bandas/medir_bandas.py`` (datos nuevos) y,
para OmniDocBench, la traza de ``traza_bandas.py`` + los resultados ``off``/``g0`` de ``analisis.py``.

    python analizar_bandas2.py --nuevos DIR --omni-traza traza.json   (DIR con n_<banco>.jsonl)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

REGLAS = {
    "sin bandas": lambda t: False,
    "G0 vigente": lambda t: True,
    "G1": lambda t: t["filas_bandas"] - t["filas_entera"] >= 1,
    "G2": lambda t: t["filas_bandas"] - t["filas_entera"] >= 2,
    "G3": lambda t: t["filas_bandas"] - t["filas_entera"] >= 3,
    "G4": lambda t: t["filas_bandas"] - t["filas_entera"] >= 4,
    "G5": lambda t: t["filas_bandas"] - t["filas_entera"] >= 5,
    "G6": lambda t: t["filas_bandas"] - t["filas_entera"] >= 6,
    "G8": lambda t: t["filas_bandas"] - t["filas_entera"] >= 8,
    "trunca (G3 o filas<0.7 renglones)": lambda t: t["filas_bandas"] - t["filas_entera"] >= 3
    or t["filas_entera"] < 0.7 * (t["renglones"] or 0),
    "celdas +25 %": lambda t: t["celdas_bandas"] >= 1.25 * max(1, t["celdas_entera"]),
    "G1 y mismas columnas": lambda t: t["filas_bandas"] - t["filas_entera"] >= 1 and t.get("cols_bandas") == t.get("cols_entera") != None,
}


def ic(x, semilla=60000, n_boot=10000):
    az = random.Random(semilla)
    n = len(x)
    m = sorted(sum(az.choice(x) for _ in range(n)) / n for _ in range(n_boot))
    return sum(x) / n, m[int(0.025 * n_boot)], m[int(0.975 * n_boot) - 1]


def fmt(x):
    if not x:
        return "n/d"
    m, lo, hi = ic(x)
    sig = "*" if lo > 0 or hi < 0 else " "
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]{sig}"


def deltas_jsonl(ruta: Path):
    """Por tabla, (traza, delta TEDS de aceptar las bandas) -> lista de listas por regla de TEDS pareado vs sin bandas."""
    rs = [json.loads(x) for x in ruta.read_text(encoding="utf-8").splitlines() if x.strip()]
    ok = [r for r in rs if "error" not in r]
    return ok


def omni():
    import analisis
    off, g0 = analisis.filas("off"), analisis.filas("g0")
    return {k: 100 * (g0[k]["teds"] - off[k]["teds"]) for k in off}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nuevos", type=Path, required=True)
    ap.add_argument("--omni-traza", type=Path, required=True)
    ap.add_argument("--prefijo", default="n_")
    a = ap.parse_args()
    columnas = {}
    # OmniDocBench (58 tablas; unica fila con tablas sin disparo = delta 0)
    delta = omni()
    traza = [t for t in json.loads(a.omni_traza.read_text(encoding="utf-8")) if t["acepta"]]
    aceptadas = {(t["particion"], t["imagen"]): t for t in traza}
    columnas["OmniDocBench (58)"] = {
        r: [d if ((k[0], k[1]) in aceptadas and f(aceptadas[(k[0], k[1])])) else 0.0 for k, d in delta.items()]
        for r, f in REGLAS.items()}
    for ruta in sorted(a.nuevos.glob(a.prefijo + "*.jsonl")):
        banco = ruta.stem[len(a.prefijo):]
        ok = deltas_jsonl(ruta)
        col = {}
        for r, f in REGLAS.items():
            v = []
            for x in ok:
                if not x.get("acepta"):
                    v.append(0.0)
                    continue
                t = x["traza"]
                v.append(100 * (x["on"]["teds"] - x["off"]["teds"]) if f(t) else 0.0)
            col[r] = v
        columnas[f"{banco} ({len(ok)})"] = col
    # tabla: TEDS pareado de cada regla frente a «sin bandas»
    bancos = list(columnas)
    print("| Regla | " + " | ".join(bancos) + " |")
    print("|---|" + "---|" * len(bancos))
    for r in REGLAS:
        print(f"| {r} | " + " | ".join(fmt(columnas[b][r]) for b in bancos) + " |")
    # conjunto de datos nuevos agrupado
    nuevos = [b for b in bancos if not b.startswith("Omni")]
    print()
    for r in REGLAS:
        print("Todos los bancos nuevos juntos:", r, fmt(sum((columnas[b][r] for b in nuevos), [])))


if __name__ == "__main__":
    main()
