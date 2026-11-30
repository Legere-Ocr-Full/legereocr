"""Tabla final de la escalada: CER por estrato (exacto), s/pág y bootstrap pareado por base.

    python -I -X utf8 benchmark/fase0/comparar_escalada.py --equilibrado A.jsonl --escalada B.jsonl \
        --maximo C.jsonl [--fase0 DIR] [--referencia R.jsonl]

``--referencia``: salida antigua de equilibrado; se comprueba que A (opt-in apagado) da el MISMO texto.
El bootstrap remuestrea BASES (id de documento, con sus 4 variantes): las variantes de un mismo
documento no son independientes. Diferencia = primero menos segundo; IC95 percentil, 10000 réplicas.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import sintetizar as sz  # noqa: E402
from sim_escalada import ESTRATOS  # noqa: E402
import json  # noqa: E402


def cargar(ruta):
    """Un registro por imagen, sea cual sea el nombre de la config (cada jsonl trae una sola)."""
    salida = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            r = json.loads(linea)
            salida[f"{r['id']}__{r['variante']}"] = r
    return salida


def filas(corpus, ruta):
    R = cargar(ruta)
    return R, {f["clave"]: f for f in sz.filas_config(corpus, R)}


def cer(F, claves):
    return sum(F[k]["dist_c"] for k in claves) / sum(F[k]["len_c"] for k in claves)


def boot(F1, F2, claves, n=10000, semilla=7):
    por_base: dict[str, list[str]] = {}
    for k in claves:
        por_base.setdefault(k.split("__")[0], []).append(k)
    bases = sorted(por_base)
    d1 = {b: (sum(F1[k]["dist_c"] for k in por_base[b]), sum(F1[k]["len_c"] for k in por_base[b])) for b in bases}
    d2 = {b: (sum(F2[k]["dist_c"] for k in por_base[b]), sum(F2[k]["len_c"] for k in por_base[b])) for b in bases}
    rnd = random.Random(semilla)
    difs = []
    for _ in range(n):
        m = [bases[rnd.randrange(len(bases))] for _ in bases]
        l1 = sum(d1[b][1] for b in m)
        difs.append(sum(d1[b][0] for b in m) / l1 - sum(d2[b][0] for b in m) / l1)
    difs.sort()
    return difs[int(0.025 * n)], difs[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--equilibrado", type=Path, required=True)
    ap.add_argument("--escalada", type=Path, required=True)
    ap.add_argument("--maximo", type=Path, required=True)
    ap.add_argument("--referencia", type=Path, default=None)
    ap.add_argument("--fase0", type=Path, default=None)
    a = ap.parse_args()
    if a.fase0:
        sz.AQUI = a.fase0
    corpus = sz.cargar_corpus()
    RA, FA = filas(corpus, a.equilibrado)
    RB, FB = filas(corpus, a.escalada)
    RC, FC = filas(corpus, a.maximo)
    claves = sorted(FA)
    if a.referencia:
        RR = cargar(a.referencia)
        iguales = sum(1 for k in claves if RR[k]["texto"] == RA[k]["texto"])
        print(f"opt-in apagado vs referencia antigua: {iguales}/{len(claves)} textos idénticos")
    esc = [k for k in claves if (RB[k]["diagnostico"] or {}).get("escalada_intentada")]
    print(f"páginas escaladas: {len(esc)}/{len(claves)}")
    print("\nCER por estrato (suma de distancias / suma de largos)")
    print(f"{'':10s} " + " ".join(f"{e:>9s}" for e in ESTRATOS + ('global',)))
    for nombre, F in (("equilibrado", FA), ("+escalada", FB), ("maximo", FC)):
        vals = [cer(F, [k for k in claves if k.endswith("__" + e)]) for e in ESTRATOS] + [cer(F, claves)]
        print(f"{nombre:10s} " + " ".join(f"{v:9.5f}" for v in vals))
    print("\nTiempo (ms/pág, pared de analizar)")
    for nombre, R in (("equilibrado", RA), ("+escalada", RB), ("maximo", RC)):
        t = [R[k]["tiempo_ms"] for k in claves]
        print(f"  {nombre:12s} {sum(t)/len(t)/1000:.3f} s/pág")
    ta, tb, tc = (sum(R[k]["tiempo_ms"] for k in claves) for R in (RA, RB, RC))
    print(f"  escalada/equilibrado {tb/ta:.2f}x   maximo/equilibrado {tc/ta:.2f}x")
    print("\nBootstrap pareado por base (diferencia de CER, IC95)")
    for nombre, F1, F2 in (("escalada - equilibrado", FB, FA), ("escalada - maximo", FB, FC),
                           ("equilibrado - maximo", FA, FC)):
        for e in ESTRATOS + ("global",):
            ks = claves if e == "global" else [k for k in claves if k.endswith("__" + e)]
            lo, hi = boot(F1, F2, ks)
            d = cer(F1, ks) - cer(F2, ks)
            marca = "*" if lo > 0 or hi < 0 else " "
            print(f"  {nombre:24s} {e:8s} {d:+.5f}  [{lo:+.5f}, {hi:+.5f}] {marca}")
    brecha = cer(FA, claves) - cer(FC, claves)
    print(f"\nbrecha recuperada: {(cer(FA, claves) - cer(FB, claves)) / brecha * 100:.1f}%")


if __name__ == "__main__":
    main()
