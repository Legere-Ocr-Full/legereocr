"""Mide `maximo` sobre una lista: sin escalada contra la candidata a defecto (regiones + compuerta solape 0.3).

Uso: maxesc_medir.py LISTA.json SALIDA.json CONFIG    CONFIG = sin | cand | cand1280 | def
sin = LEGERE_ESCALAR=0; cand = LEGERE_ESCALAR=1 MODO=regiones COMPUERTA=solape; cand1280 = cand + LEGERE_ESCALAR_LADO=1280;
def = SIN variables (lo que decide el perfil). Antes de la adopcion: sin == defecto actual.
(Plantilla: escalada2_medir.py.)
regiones = LEGERE_ESCALAR_MODO=regiones (REG_V/REG_H/REG_TOPE del entorno se respetan). Como escalada_maximo_medir.py, con diagnostico de regiones.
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
_CONS = {k: os.environ[k] for k in os.environ if k in ("LEGERE_MODELOS", "LEGERE_NIVEL2_TIEMPO_MAX_S", "LEGERE_ESCALAR_BANDA", "LEGERE_ESCALAR_BANDA_SOLAPE") }
for k in [k for k in os.environ if k.startswith("LEGERE_")]:
    del os.environ[k]
os.environ.update(_CONS)
os.environ["LEGERE_ARENA"] = "0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lista")
    ap.add_argument("salida", type=Path)
    ap.add_argument("config", choices=("sin", "cand", "cand1280", "def"))
    a = ap.parse_args()
    if a.config == "sin":
        os.environ["LEGERE_ESCALAR"] = "0"
    elif a.config in ("cand", "cand1280"):
        os.environ["LEGERE_ESCALAR"] = "1"
        os.environ["LEGERE_ESCALAR_MODO"] = "regiones"
        os.environ["LEGERE_ESCALAR_COMPUERTA"] = "solape"
        if a.config == "cand1280":
            os.environ["LEGERE_ESCALAR_LADO"] = "1280"
    import metricas
    from rapidfuzz.distance.Levenshtein import distance
    import legereocr
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    print("legereocr:", legereocr.__file__, "config:", a.config, flush=True)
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
               "esc_gano": d.get("escalada_gano"), "pcb": d.get("prop_conf_baja"), "perfil": d.get("perfil", perfil),
               "reg_n": d.get("escalada_regiones_n"), "reg_area": d.get("escalada_regiones_area"),
               "reg_gan": d.get("escalada_regiones_ganadas"), "sol": d.get("escalada_solapadas"),
               "nlin": d.get("escalada_lineas"), "reg_det": d.get("escalada_regiones_det_ms"), "reg_rec": d.get("escalada_regiones_rec_ms"), "tinta": d.get("escalada_tinta_sin_caja"), "tinta_txt": d.get("escalada_tinta_texto"), "t": d.get("tiempos_ms")}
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
