r"""Delta pareado encendido-apagado por condicion con IC95 (bootstrap por imagen, 5000x, semilla 42) y cuenta de imagenes distintas.

Uso: python -I -X utf8 puntuar_cond.py --banco b.json --off a.jsonl --on b.jsonl [--campo texto_todo]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
import metricas  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402


def cargar(r):
    return {json.loads(l)["id"]: json.loads(l) for l in Path(r).read_text(encoding="utf-8").splitlines() if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--on", type=Path, required=True)
    ap.add_argument("--campo", default="texto_todo")
    a = ap.parse_args()
    banco = json.loads(a.banco.read_text(encoding="utf-8"))
    off, on = cargar(a.off), cargar(a.on)
    filas = {}
    for it in banco:
        k = it["id"]
        if k not in off or k not in on:
            continue
        gt = metricas.normalizar(Path(it["gt"]).read_text(encoding="utf-8-sig"))
        n = max(len(gt), 1)
        d = [len(gt) if "error" in r else Levenshtein.distance(gt, metricas.normalizar(r.get(a.campo, "")))
             for r in (off[k], on[k])]
        igual = off[k].get("texto_todo") == on[k].get("texto_todo")
        filas.setdefault(it["cond"], []).append((k, n, d[0], d[1], igual))
    rng = random.Random(42)

    def micro(rs, j):
        return sum(r[j] for r in rs) / max(sum(r[1] for r in rs), 1)

    def ic(rs):
        ds = sorted(micro(s, 3) - micro(s, 2) for s in ([rng.choice(rs) for _ in rs] for _ in range(5000)))
        return ds[125], ds[4874]
    print(f"{'cond':8s} {'n':>3s} {'dist':>4s} {'apag':>7s} {'enc':>7s} {'delta':>8s} {'IC95':>18s}")
    todo = []
    for c, rs in list(filas.items()) + [("TODO", [r for v in filas.values() for r in v])]:
        lo, hi = ic(rs)
        print(f"{c:8s} {len(rs):3d} {sum(not r[4] for r in rs):4d} {micro(rs,2):7.4f} {micro(rs,3):7.4f} "
              f"{micro(rs,3)-micro(rs,2):+8.4f} [{lo:+.4f},{hi:+.4f}]")
    peor = sorted(((r[3] - r[2]) / r[1], r[0]) for v in filas.values() for r in v)[-3:]
    print("3 peores paginas (delta CER):", [(round(d, 3), k) for d, k in peor])


if __name__ == "__main__":
    main()
