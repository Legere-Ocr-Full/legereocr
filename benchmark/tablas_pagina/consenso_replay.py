r"""Re-puntúa políticas del consenso SIN correr modelos: usa la captura de ``consenso_captura.py``.

    python benchmark\tablas_pagina\consenso_replay.py --politica on|off|<nombre> --etiqueta X --particion ajuste
Escribe el mismo caché que ``correr_tp.py`` (para ``evaluar.py --etiqueta X``). Las políticas viven en ``politicas``.
"""
from __future__ import annotations

import argparse
import copy
import pickle
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
sys.path.insert(0, str(AQUI))
import analizar  # noqa: E402
import banco  # noqa: E402
import consenso_captura as cc  # noqa: E402
import correr_tp  # noqa: E402

from legereocr.tablas import consenso as C  # noqa: E402
from legereocr.tablas.aritmetica import anotar_tabla  # noqa: E402


def parejas(slanet: list, visuales: list):
    """Misma asignación voraz que ``combinar``: [(tv, índice_slanet | None)]."""
    usadas: set[int] = set()
    out = []
    for tv in visuales:
        pi, mejor = None, C._IOU_MISMA_TABLA
        for i, ts in enumerate(slanet):
            if i in usadas:
                continue
            v = C._iou(tv.caja, ts.region)
            if v >= mejor:
                mejor, pi = v, i
        if pi is not None:
            usadas.add(pi)
        out.append((tv, pi))
    return out


def aplicar(slanet: list, visuales: list, decide=None) -> list:
    """Consenso con compuerta por pareja: ``decide(ts, tv, ctx)`` → True usa el consenso de esa pareja, False deja
    SLANet puro. Las visuales sin pareja siguen la regla ``solo_lineas`` de ``combinar``. ``decide=None`` = siempre."""
    slanet = copy.deepcopy(slanet)
    finales, tomadas = [], set()
    for tv, pi in parejas(slanet, visuales):
        if pi is None:
            finales += C.combinar([], [tv])
            continue
        ts = slanet[pi]
        tomadas.add(pi)
        if decide is None or decide(ts, tv):
            finales += C.combinar([ts], [tv])
        else:
            ts.verificacion.setdefault("consenso", "solo_slanet")
            finales.append(ts)
    finales += [t for i, t in enumerate(slanet) if i not in tomadas]
    finales.sort(key=lambda t: (t.region[1], t.region[0]))
    return finales


def escribir(etiqueta: str, particion: str, politica) -> None:
    sal = correr_tp.carpeta(etiqueta)
    sal.mkdir(parents=True, exist_ok=True)
    for n in analizar.paginas_locales(particion):
        with open(cc.ruta_cap(n), "rb") as fh:
            cap = pickle.load(fh)
        tablas = politica(cap["slanet"], cap["visuales"])
        for t in tablas:
            anotar_tabla(t)
        with open(banco.ruta_banco(n), "rb") as fh:
            b = pickle.load(fh)
        copia = copy.copy(b["pagina"])
        copia.tablas = tablas
        with open(sal / analizar.ruta_cache(n).name, "wb") as fh:
            pickle.dump({"imagen": n, "pagina": copia, "segundos_tablas": 0.0, "segundos_ocr": 0.0}, fh)


def _off(sl, vis):
    sl = copy.deepcopy(sl)
    return sorted(sl, key=lambda t: (t.region[1], t.region[0]))


def _tam(umbral: int):
    """Consenso solo si la rejilla de líneas tiene >= ``umbral`` celdas físicas (tablas densas)."""
    return lambda sl, vis: aplicar(sl, vis, lambda ts, tv: len(tv.celdas) >= umbral)


POLITICAS = {"on": lambda sl, vis: aplicar(sl, vis), "off": _off}
for _u in (20, 30, 40, 53, 70, 90):
    POLITICAS[f"tam{_u}"] = _tam(_u)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--politica", required=True)
    ap.add_argument("--etiqueta", required=True)
    ap.add_argument("--particion", required=True, choices=["ajuste", "prueba"])
    a = ap.parse_args()
    escribir(a.etiqueta, a.particion, POLITICAS[a.politica])
