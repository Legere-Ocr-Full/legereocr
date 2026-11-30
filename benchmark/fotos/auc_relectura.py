r"""AUC de la relectura (distancia entre lecturas) contra la confianza para detectar «renglon con CER >= 0.3».

    .venv\Scripts\python.exe -I -X utf8 benchmark\fotos\auc_relectura.py r.jsonl [r2.jsonl ...] [--cer 0.3]

Usa las filas ``rel`` que ``medir_tickettrans.py`` vuelca con MEDIR_REL=1 en la variante ``antes``.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    todos = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rango, i, suma = 0.0, 0, 0.0
    while i < len(todos):
        j = i
        while j < len(todos) and todos[j][0] == todos[i][0]:
            j += 1
        medio = (i + j + 1) / 2.0
        suma += medio * sum(1 for k in range(i, j) if todos[k][1])
        i = j
    n1, n0 = len(pos), len(neg)
    return (suma - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--cer", type=float, default=0.3)
    a = ap.parse_args()
    filas = []
    for ruta in a.jsonl:
        for l in open(ruta, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                filas += (r.get("antes") or {}).get("rel") or []
    y = [1 if f["cer"] >= a.cer else 0 for f in filas]
    print(f"renglones releidos: {len(filas)}; con CER >= {a.cer}: {sum(y)}")
    senales = {"confianza (baja = malo)": [-f["conf"] for f in filas],
               "puntaje de relectura (-media de confianzas)": [-f["pun"] for f in filas], "d max": [f["d"] for f in filas],
               "d media": [f["dm"] for f in filas],
               "d max - conf": [f["d"] - f["conf"] for f in filas]}
    rng = random.Random(42)
    for nombre, v in senales.items():
        pos = [x for x, t in zip(v, y) if t]
        neg = [x for x, t in zip(v, y) if not t]
        bs = []
        idx = list(range(len(v)))
        for _ in range(500):
            m = [idx[rng.randrange(len(idx))] for _ in idx]
            p2 = [v[i] for i in m if y[i]]
            n2 = [v[i] for i in m if not y[i]]
            if p2 and n2:
                bs.append(auc(p2, n2))
        bs.sort()
        print(f"{nombre:26} AUC {auc(pos, neg):.3f}  IC95 [{bs[int(.025 * len(bs))]:.3f},{bs[int(.975 * len(bs)) - 1]:.3f}]")
    print("\numbral d: renglones inestables / de ellos CER>=cer / CER>=cer totales capturados")
    for u in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
        sel = [f for f in filas if f["d"] >= u]
        print(f"  d>={u:.2f}: {len(sel):4d} / {sum(f['cer'] >= a.cer for f in sel):4d} malos / {sum(f['cer'] < a.cer for f in sel):4d} buenos")


if __name__ == "__main__":
    main()
