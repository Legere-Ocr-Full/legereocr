"""Validación cruzada por base del umbral de escalada (prop_conf_baja).

Cada «base» (id de documento) con todas sus variantes cae entero en un pliegue. El umbral se elige
en los pliegues de entrenamiento (máxima brecha recuperada con tiempo <= --techo veces el de
equilibrado) y se mide en el pliegue excluido; las predicciones fuera de muestra se juntan.

    python -I -X utf8 benchmark/fase0/xval_escalada.py --equilibrado e.jsonl --maximo m.jsonl [--fase0 DIR]
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import sintetizar as sz  # noqa: E402
from sim_escalada import ESTRATOS, cargar  # noqa: E402

GRILLA = [round(0.02 + 0.005 * i, 3) for i in range(0, 41)]


def cer(filas):
    return sum(f["dist_c"] for f in filas) / sum(f["len_c"] for f in filas)


def pcb(R, k):
    return R[k]["diagnostico"].get("prop_conf_baja") or 0


def elegir(claves, FE, FM, RE, RM, techo):
    """Umbral del conjunto `claves`: menor CER con tiempo relativo <= techo."""
    te = sum(RE[k]["tiempo_ms"] for k in claves)
    mejor = None
    for u in GRILLA:
        s = {k for k in claves if pcb(RE, k) > u}
        c = cer([(FM if k in s else FE)[k] for k in claves])
        t = (te + sum(RM[k]["tiempo_ms"] for k in s)) / te
        if t <= techo and (mejor is None or c < mejor[1] - 1e-12):
            mejor = (u, c, t)
    return mejor[0] if mejor else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--equilibrado", type=Path, required=True)
    ap.add_argument("--maximo", type=Path, required=True)
    ap.add_argument("--fase0", type=Path, default=None)
    ap.add_argument("--techo", type=float, default=1.35)
    ap.add_argument("--semillas", type=int, default=20)
    a = ap.parse_args()
    if a.fase0:
        sz.AQUI = a.fase0
    corpus = sz.cargar_corpus()
    RE, RM = cargar(a.equilibrado), cargar(a.maximo)
    FE = {f["clave"]: f for f in sz.filas_config(corpus, RE)}
    FM = {f["clave"]: f for f in sz.filas_config(corpus, RM)}
    claves = sorted(FE)
    bases = sorted({k.split("__")[0] for k in claves})
    print(f"{len(claves)} páginas, {len(bases)} bases, techo de tiempo {a.techo}x")
    be, bm = cer([FE[k] for k in claves]), cer([FM[k] for k in claves])
    brecha = be - bm
    te = sum(RE[k]["tiempo_ms"] for k in claves)
    print(f"equilibrado {be:.4f}  maximo {bm:.4f}  brecha {brecha:.4f}")
    print(f"umbral en muestra completa (puede estar sobreajustado): {elegir(claves, FE, FM, RE, RM, a.techo)}")

    for k_pl in (5, 10, len(bases)):
        nombre = "LOO" if k_pl == len(bases) else f"{k_pl} pliegues"
        res, umbrales = [], []
        for sem in range(a.semillas if k_pl != len(bases) else 1):
            b = bases[:]
            random.Random(sem).shuffle(b)
            pl = [b[i::k_pl] for i in range(k_pl)]
            esc = set()
            for i in range(k_pl):
                test = set(pl[i])
                tr = [k for k in claves if k.split("__")[0] not in test]
                u = elegir(tr, FE, FM, RE, RM, a.techo)
                umbrales.append(u)
                esc |= {k for k in claves if k.split("__")[0] in test and pcb(RE, k) > u}
            fin = [(FM if k in esc else FE)[k] for k in claves]
            c = cer(fin)
            t = (te + sum(RM[k]["tiempo_ms"] for k in esc)) / te
            est = [cer([f for f, k in zip(fin, claves) if k.endswith("__" + e)]) for e in ESTRATOS]
            res.append(((be - c) / brecha, t, len(esc), c, est))
        n = len(res)
        rec = sorted(r[0] for r in res)
        print(f"\n{nombre}: umbrales elegidos min {min(umbrales)} mediana {sorted(umbrales)[len(umbrales)//2]} max {max(umbrales)}")
        print(f"  brecha recuperada fuera de muestra: media {sum(r[0] for r in res)/n*100:.1f}% "
              f"[min {rec[0]*100:.1f}%, max {rec[-1]*100:.1f}%]")
        print(f"  tiempo relativo: media {sum(r[1] for r in res)/n:.3f}x  páginas escaladas media {sum(r[2] for r in res)/n:.1f}")
        print(f"  CER medio {sum(r[3] for r in res)/n:.4f}  por estrato "
              + " ".join(f"{e} {sum(r[4][i] for r in res)/n:.4f}" for i, e in enumerate(ESTRATOS)))


if __name__ == "__main__":
    main()
