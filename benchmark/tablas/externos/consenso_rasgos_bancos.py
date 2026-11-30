"""Rasgos + TEDS (con y sin consenso) por tabla de los bancos recortados, a partir de ``consenso_captura_bancos.py``.

    LEGERE_TP_CAP2=<capturas> python -I -X utf8 consenso_rasgos_bancos.py salida.json
Un registro por tabla: TEDS/estructura con el consenso siempre (``on``), nunca (``off``) y los rasgos de cada pareja.
Con varias parejas en una tabla el registro lleva un par ``on``/``off`` global (la compuerta por pareja se re-puntúa
aparte con ``salida_con``).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas_pagina"))
SALIDA = Path(os.environ["LEGERE_TP_CAP2"]) if os.environ.get("LEGERE_TP_CAP2") else None


def salida_con(reg: dict, dec) -> object | None:
    """Tabla final del recorte con las decisiones ``dec`` (una por pareja, en orden) — ``None`` si no hay."""
    import copy
    from legereocr.tablas import consenso as C
    from legereocr.tablas.aritmetica import anotar_tabla
    from consenso_replay import parejas
    sl = copy.deepcopy(reg["slanet"])
    pares = parejas(sl, reg["visuales"])
    finales, tomadas, k = [], set(), 0
    for tv, pi in pares:
        if pi is None:
            finales += C.combinar([], [tv])
            continue
        tomadas.add(pi)
        usar = dec[k] if k < len(dec) else True
        k += 1
        if usar:
            finales += C.combinar([sl[pi]], [tv])
        else:
            sl[pi].verificacion.setdefault("consenso", "solo_slanet")
            finales.append(sl[pi])
    finales += [t for i, t in enumerate(sl) if i not in tomadas]
    if not finales:
        return None
    finales.sort(key=lambda t: C._iou(t.region, reg["caja"]), reverse=True)
    anotar_tabla(finales[0])
    return finales[0]


def teds_de(reg: dict, dec) -> tuple[float, float]:
    from medir_externos import html_de_tabla
    from teds import teds
    t = salida_con(reg, dec)
    if t is None:
        return 0.0, 0.0
    h = html_de_tabla(t)
    return teds(h, reg["html_gt"]), teds(h, reg["html_gt"], True)


def cargar(carpeta: Path):
    for f in sorted(carpeta.glob("*.pkl")):
        with open(f, "rb") as fh:
            yield pickle.load(fh)


def main() -> None:
    from consenso_rasgos import rasgos
    from consenso_replay import parejas
    out = []
    for reg in cargar(SALIDA):
        if "slanet" not in reg:
            continue
        pares = [(tv, pi) for tv, pi in parejas(reg["slanet"], reg["visuales"]) if pi is not None]
        fila = {"banco": reg["banco"], "id": reg["id"], "particion": reg["particion"], "fondo": float(reg.get("fondo") or 0),
                "n_pares": len(pares), "n_vis": len(reg["visuales"])}
        n = len(pares)
        t_on, e_on = teds_de(reg, (True,) * n)
        t_off, e_off = teds_de(reg, (False,) * n)
        fila.update(teds_on=t_on, est_on=e_on, teds_off=t_off, est_off=e_off)
        if n:
            tv, pi = pares[0]
            fila.update(rasgos(reg["slanet"][pi], tv, reg["palabras"]))
            fila["rasgos_todos"] = [rasgos(reg["slanet"][pi], tv, reg["palabras"]) for tv, pi in pares]
        out.append(fila)
    Path(sys.argv[1]).write_text(json.dumps(out), encoding="utf8")
    print(len(out), "tablas;", sum(1 for f in out if f["n_pares"]), "con pareja")


if __name__ == "__main__":
    main()
