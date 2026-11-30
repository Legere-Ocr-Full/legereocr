"""H2: compuerta que prediga la GANANCIA de la escalada (no la mala confianza).

Uso: escalada2_compuerta.py BASE_VOLCADO.json RES_SIN.json RES_REGIONES.json [LISTA_JSON_CON_ids_opcional]
  BASE_VOLCADO = salida de escalada2_volcar.py en modo `sin` (cajas de la pasada base de TODAS las paginas)
  RES_SIN / RES_REGIONES = salidas de escalada2_medir.py (config sin y regiones con umbral 0)
Rasgos de la base: sol (fraccion de lineas cuya caja pisa a otra), hm (altura mediana de linea en px), pcb.
La compuerta dispara si rasgo >= corte (y pcb > 0: sin lineas flojas no hay region). Se simula el CER sin re-correr:
la pagina disparada toma el resultado de `regiones`, la otra el de `sin`. El corte se ELIGE en la mitad A del GT (por
documento, semilla 20261020) como el mayor que conserva >= 80 % de la ganancia sin compuerta, y se CONFIRMA en la B.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from legereocr import escalada_regiones as er  # noqa: E402

SEMILLA = 20261020


def rasgos(pag):
    cs = [tuple(l["c"]) for l in pag["lineas"]]
    if not cs:
        return {"sol": 0.0, "hm": 0.0, "pcb": pag.get("pcb") or 0.0, "n": 0}
    return {"sol": len(er.lineas_solapadas(cs)) / len(cs), "hm": er.altura_mediana(cs), "pcb": pag.get("pcb") or 0.0, "n": len(cs)}


def main() -> None:
    rd = lambda f: json.loads(Path(f).read_text(encoding="utf-8"))  # noqa: E731
    base, sin, reg = rd(sys.argv[1]), rd(sys.argv[2]), rd(sys.argv[3])
    ids = sorted(i for i in sin if i in base)
    F = {i: rasgos(base[i]) for i in ids}
    n = {i: sin[i]["n"] for i in ids}

    def dist(i, dispara):
        return reg[i]["dist"] if (dispara and i in reg) else sin[i]["dist"]

    def evalua(sub, cond):
        d = sum(dist(i, cond(F[i])) for i in sub)
        dn = sum(sin[i]["dist"] for i in sub)
        N = sum(n[i] for i in sub)
        tasa = sum(1 for i in sub if cond(F[i]) and F[i]["pcb"] > 0) / max(1, len(sub))
        return (dn - d) / N, tasa            # ganancia de CER (positiva = mejor) y tasa de disparo

    docs = sorted({i.split("__")[0] for i in ids})
    rnd = random.Random(SEMILLA)
    rnd.shuffle(docs)
    A = {d for d in docs[: len(docs) // 2]}
    sub = {"todo": ids, "A": [i for i in ids if i.split("__")[0] in A], "B": [i for i in ids if i.split("__")[0] not in A]}
    sin_g = {k: evalua(v, lambda f: f["pcb"] > 0) for k, v in sub.items()}
    print("sin compuerta (pcb>0): ganancia / tasa", {k: (round(v[0], 4), round(v[1], 3)) for k, v in sin_g.items()})
    reglas = {}
    for c in (0.0, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7):
        reglas[f"sol>={c}"] = lambda f, c=c: f["sol"] >= c and f["pcb"] > 0
    for c in (0.07, 0.15, 0.2):
        reglas[f"pcb>{c}"] = lambda f, c=c: f["pcb"] > c
    for c in (0.3, 0.4):
        reglas[f"sol>={c} o pcb>0.3"] = lambda f, c=c: (f["sol"] >= c or f["pcb"] > 0.3) and f["pcb"] > 0
    print(f"{'regla':22}" + "".join(f"{k:>22}" for k in sub))
    for nom, cond in reglas.items():
        fila = []
        for k, v in sub.items():
            g, t = evalua(v, cond)
            cons = g / sin_g[k][0] if sin_g[k][0] else float("nan")
            fila.append(f"g={g:+.4f} ({cons:4.0%}) r={t:.3f}")
        print(f"{nom:22}" + "".join(f"{x:>22}" for x in fila))


if __name__ == "__main__":
    main()
