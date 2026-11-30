r"""CER por estrato de uno o varios resultados de ``medir.py`` y delta pareado (bootstrap por documento).

Uso: .venv\Scripts\python.exe -I benchmark\restauracion\comparar.py base cand1 cand2 [--estratos limpia,leve,media,fuerte]
El primero es la referencia; el delta = candidato − referencia (negativo = mejora).
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "fase0"))
import sintetizar as S   # noqa: E402


def cargar(nombre: str) -> list[dict]:
    ruta = AQUI / "resultados" / f"{nombre}.json"
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    corpus = S.cargar_corpus()
    regs = {f"{r['id']}__{r['variante']}": r for r in datos["resultados"]}
    sub = {i: dict(c, variantes=sorted({r["variante"] for r in datos["resultados"] if r["id"] == i}))
           for i, c in corpus.items() if any(r["id"] == i for r in datos["resultados"])}
    return S.filas_config(sub, regs)


def tabla(nombres: list[str], estratos: list[str]) -> None:
    filas = {n: cargar(n) for n in nombres}
    ref = filas[nombres[0]]
    print(f"{'cand':22s} " + " ".join(f"{e:>8s}" for e in estratos) + "   s/pag(media)  delta_fuerte IC95")
    for n in nombres:
        fs = filas[n]
        cols = []
        for e in estratos:
            sub = [f for f in fs if f["variante"] == e]
            cols.append(f"{S._resumen(sub).get('cer_micro', float('nan')):8.4f}" if sub else f"{'-':>8s}")
        t = [f["tiempo_ms"] for f in fs if f["tiempo_ms"]]
        extra = ""
        if n != nombres[0] and any(f["variante"] == "fuerte" for f in fs):
            b = S.bootstrap_delta([f for f in fs if f["variante"] == "fuerte"],
                                  [f for f in ref if f["variante"] == "fuerte"])
            extra = f"  {b['delta_cer_micro_observado']:+.4f} {b['ic95']} sig={b['significativo_al_5pct']}"
        print(f"{n:22s} " + " ".join(cols) + f"   {statistics.fmean(t)/1000 if t else 0:6.2f}s" + extra)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    est = "limpia,leve,media,fuerte"
    if "--estratos" in sys.argv:
        est = sys.argv[sys.argv.index("--estratos") + 1]
        args = [a for a in args if a != est]
    tabla(args, est.split(","))
