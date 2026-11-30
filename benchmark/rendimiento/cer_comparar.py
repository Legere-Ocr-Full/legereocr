"""Compara dos salidas de ``cer_gt.py``: CER micro por estrato, delta A-B con IC95 bootstrap pareado y tiempos.

    python cer_comparar.py A.json B.json     # delta = A - B ; CER negativo del delta = A mejor
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
import sintetizar as S   # noqa: E402


def main() -> None:
    ra = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    rb = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    corpus = S.cargar_corpus()
    fa = S.filas_config(corpus, ra["res"])
    fb = S.filas_config(corpus, rb["res"])
    iguales = sum(ra["res"][k]["texto"] == rb["res"][k]["texto"] for k in ra["res"] if k in rb["res"])
    print(f"A={ra['meta']['nombre']} B={rb['meta']['nombre']}  textos idénticos: {iguales}/{len(ra['res'])}")
    for etq, filtro in (("global", lambda f: True),) + tuple(
            (v, (lambda f, v=v: f["variante"] == v)) for v in S.VARIANTES):
        xa = [f for f in fa if filtro(f)]
        xb = [f for f in fb if filtro(f)]
        ca = sum(f["dist_c"] for f in xa) / sum(f["len_c"] for f in xa)
        cb = sum(f["dist_c"] for f in xb) / sum(f["len_c"] for f in xb)
        bs = S.bootstrap_delta(xa, xb)
        print(f"{etq:8s} CER A={ca:.5f} B={cb:.5f} delta={ca-cb:+.5f} IC95={bs['ic95']} sig={bs['significativo_al_5pct']}")
    for etq, r in (("A", ra), ("B", rb)):
        t = [v["tiempo_ms"] for v in r["res"].values()]
        c = [v["cpu_ms"] for v in r["res"].values()]
        print(f"{etq}: pared media {statistics.fmean(t):.0f} ms (mediana {statistics.median(t):.0f}), "
              f"cpu media {statistics.fmean(c):.0f} ms, calentamiento {r['meta']['calentamiento_s']} s")


if __name__ == "__main__":
    main()
