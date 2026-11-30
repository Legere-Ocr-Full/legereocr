"""Comparación pareada (bootstrap, IC95) de rivales contra una base (Legere) sobre las mismas tablas.

Recortadas (jsonl con ``banco``, ``id``, ``teds``, ``teds_struct``):
    python -I -X utf8 comparar.py recortadas --base legere=L.jsonl --rival docling_acc=A.jsonl ... --salida s.json
Página (json de ``tablas_pagina/evaluar.py`` con ``por_tabla``: {tabla: {TEDS, TEDS_structure_only}}):
    python -I -X utf8 comparar.py pagina --base legere=L.json --rival docling=D.json --salida s.json
La diferencia es rival - base: negativa = la base (Legere) gana. 10 000 remuestreos, semilla fija; significativo si el
IC95 no contiene 0. Solo cifras agregadas.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

REMUESTREOS = 10000


def ic(difs: list[float], semilla: int = 20261022) -> tuple[float, float, float]:
    n = len(difs)
    rng = random.Random(semilla)
    medias = sorted(sum(difs[rng.randrange(n)] for _ in range(n)) / n for _ in range(REMUESTREOS))
    return sum(difs) / n, medias[int(0.025 * REMUESTREOS)], medias[int(0.975 * REMUESTREOS) - 1]


def fila(difs: list[float]) -> dict:
    m, lo, hi = ic(difs)
    return {"n": len(difs), "dif": round(m, 4), "ic95": [round(lo, 4), round(hi, 4)], "significativo": bool(lo > 0 or hi < 0)}


def leer_jsonl(ruta: Path) -> dict:
    out = {}
    for x in ruta.read_text(encoding="utf-8").split(chr(10)):
        if x.strip():
            r = json.loads(x)
            out[(r["banco"], r["id"])] = (r.get("teds", 0.0), r.get("teds_struct", 0.0))
    return out


def leer_pagina(ruta: Path) -> dict:
    d = json.loads(ruta.read_text(encoding="utf-8"))
    return {("pagina", k): (v["TEDS"], v["TEDS_structure_only"]) for k, v in d["por_tabla"].items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["recortadas", "pagina"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--rival", action="append", required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    leer = leer_jsonl if a.modo == "recortadas" else leer_pagina
    nb, rb = a.base.split("=", 1)
    base = leer(Path(rb))
    res: dict = {"base": nb, "modo": a.modo, "bancos": {}}
    sal = {}
    for spec in a.rival:
        nombre, ruta = spec.split("=", 1)
        riv = leer(Path(ruta))
        claves = [k for k in base if k in riv]
        por_banco: dict[str, list] = {}
        for k in claves:
            por_banco.setdefault(k[0], []).append(k)
        sal[nombre] = {}
        for banco, ks in list(por_banco.items()) + ([("todos", claves)] if len(por_banco) > 1 else []):
            e = {"n": len(ks),
                 "base_teds": round(sum(base[k][0] for k in ks) / len(ks), 4),
                 "base_estructura": round(sum(base[k][1] for k in ks) / len(ks), 4),
                 "rival_teds": round(sum(riv[k][0] for k in ks) / len(ks), 4),
                 "rival_estructura": round(sum(riv[k][1] for k in ks) / len(ks), 4),
                 "pareado_teds": fila([riv[k][0] - base[k][0] for k in ks]),
                 "pareado_estructura": fila([riv[k][1] - base[k][1] for k in ks])}
            sal[nombre][banco] = e
            print(f"{nombre:16s} {banco:18s} n={e['n']:3d} TEDS {e['rival_teds']:.3f} vs {e['base_teds']:.3f} "
                  f"dif {e['pareado_teds']['dif']:+.3f} {e['pareado_teds']['ic95']}{'*' if e['pareado_teds']['significativo'] else ''} | "
                  f"estr {e['rival_estructura']:.3f} vs {e['base_estructura']:.3f} "
                  f"dif {e['pareado_estructura']['dif']:+.3f} {e['pareado_estructura']['ic95']}{'*' if e['pareado_estructura']['significativo'] else ''}")
    res["rivales"] = sal
    a.salida.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
