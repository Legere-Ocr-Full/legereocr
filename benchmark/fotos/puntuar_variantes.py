r"""CER por variante (JSONL de ``medir_variantes_env.py``) con el delta pareado contra una variante base (IC95 bootstrap).

    .venv\Scripts\python.exe -I -X utf8 benchmark\fotos\puntuar_variantes.py --banco b.json --jsonl r.jsonl --base base
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
import metricas  # noqa: E402


def boot(d, n=5000, semilla=42):
    rng = random.Random(semilla)
    m = len(d)
    ds = sorted(statistics.fmean(d[rng.randrange(m)] for _ in range(m)) for _ in range(n))
    return ds[int(.025 * n)], ds[int(.975 * n) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--base", required=True)
    a = ap.parse_args()
    gt = {i["id"]: i["gt"] for i in json.loads(Path(a.banco).read_text(encoding="utf-8"))}
    reg: dict[str, dict] = {}
    for l in Path(a.jsonl).read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            reg.setdefault(r["variante"], {})[r["id"]] = r
    cer = {v: {i: metricas.cer(gt[i], r["texto"]) for i, r in d.items()} for v, d in reg.items()}
    base = cer[a.base]
    print(f"{'variante':18s} {'n':>3s} {'CER medio':>9s} {'delta vs ' + a.base:>14s} {'IC95':>20s} {'mej/peor':>9s} {'s/pag med':>9s}")
    for v, c in cer.items():
        ids = [i for i in c if i in base]
        d = [c[i] - base[i] for i in ids]
        lo, hi = boot(d) if v != a.base and d else (0, 0)
        mej = sum(x < -1e-9 for x in d)
        pe = sum(x > 1e-9 for x in d)
        seg = statistics.median(reg[v][i]["seg"] for i in ids)
        print(f"{v:18s} {len(ids):3d} {statistics.fmean(c[i] for i in ids):9.4f} {statistics.fmean(d):+14.4f} "
              f"[{lo:+.4f},{hi:+.4f}] {mej:4d}/{pe:<4d} {seg:9.2f}")


if __name__ == "__main__":
    main()
