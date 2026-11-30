"""Mide Legere (perfil `maximo` por defecto) sobre una lista bajo UNA configuracion de escalada.

Uso: escalada_maximo_medir.py LISTA.json SALIDA.json CONFIG [--umbral U]    CONFIG = sin | reemplazar | texto
LISTA = [{"id","img","gt"?,"guardar_texto"?}]. Con --umbral 0 todas las paginas con prop_conf_baja > 0 se escalan y
el umbral se simula despues sin re-correr (la decision de escalar depende solo de prop_conf_baja de la pasada base).
Env: LEGERE_MODELOS (carpeta de modelos). PERFIL_VERIF cambia el perfil (por defecto maximo).
Guarda por pagina: dist, n, ms, ms_escalada, esc_int, esc_gano, pcb; texto solo si "guardar_texto" y sin gt real.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmark" / "fase0"))
_CONS = {k: os.environ[k] for k in ("LEGERE_MODELOS",) if k in os.environ}
for k in [k for k in os.environ if k.startswith("LEGERE_")]:
    del os.environ[k]
os.environ.update(_CONS)
os.environ["LEGERE_ARENA"] = "0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lista")
    ap.add_argument("salida", type=Path)
    ap.add_argument("config", choices=("sin", "reemplazar", "texto"))
    ap.add_argument("--umbral", type=float, default=None)
    a = ap.parse_args()
    if a.config == "sin":
        os.environ["LEGERE_ESCALAR"] = "0"
    else:
        os.environ["LEGERE_ESCALAR"] = "1"
        os.environ["LEGERE_ESCALAR_ELECCION"] = a.config
        if a.umbral is not None:
            os.environ["LEGERE_ESCALAR_UMBRAL"] = str(a.umbral)
    import metricas
    from rapidfuzz.distance.Levenshtein import distance
    import legereocr
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    print("legereocr:", legereocr.__file__, "config:", a.config, "umbral:", a.umbral, flush=True)
    perfil = os.environ.get("PERFIL_VERIF", "maximo")
    L = Legere(perfil=perfil)
    lista = json.loads(Path(a.lista).read_text(encoding="utf-8"))
    out = {}
    if a.salida.exists():
        out = json.loads(a.salida.read_text(encoding="utf-8"))
    for it in lista:
        if it["id"] in out:
            continue
        t0 = time.perf_counter()
        pg = L.analizar(it["img"]).paginas[0]
        ms = (time.perf_counter() - t0) * 1000
        d = pg.diagnostico
        reg = {"ms": ms, "ms_esc": (d.get("tiempos_ms") or {}).get("escalada"), "esc_int": d.get("escalada_intentada"),
               "esc_gano": d.get("escalada_gano"), "pcb": d.get("prop_conf_baja"), "perfil": d.get("perfil", perfil)}
        t = "\n".join(l.texto for l in lineas_confiables(pg) if l.texto)
        if it.get("gt"):
            g = " ".join(metricas.normalizar_lineas(it["gt"]))
            reg["dist"] = distance(g, " ".join(metricas.normalizar_lineas(t)))
            reg["n"] = max(1, len(g))
        elif it.get("guardar_texto"):          # solo datos publicos (XFUND)
            reg["texto"] = t
        out[it["id"]] = reg
        a.salida.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("listo", len(out), flush=True)
    L.cerrar()


if __name__ == "__main__":
    main()
