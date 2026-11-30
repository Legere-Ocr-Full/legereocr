"""Volcado de lineas (texto, caja, confianza, si es confiable) de la pasada base o de la escalada.

Uso: escalada2_volcar.py LISTA.json SALIDA.json {sin|esc|reg}   (esc = LEGERE_ESCALAR=1, reemplazar, umbral 0:
la pagina sale SIEMPRE de la escalada; reg = escalada por regiones, umbral 0). Env: LEGERE_MODELOS. Es la entrada de escalada2_e0.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
_CONS = {k: os.environ[k] for k in os.environ if k in ("LEGERE_MODELOS", "LEGERE_NIVEL2_TIEMPO_MAX_S")}
for k in [k for k in os.environ if k.startswith("LEGERE_")]:
    del os.environ[k]
os.environ.update(_CONS)
os.environ["LEGERE_ARENA"] = "0"


def main() -> None:
    lista, salida, modo = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if modo == "reg":
        os.environ.update(LEGERE_ESCALAR="1", LEGERE_ESCALAR_ELECCION="texto", LEGERE_ESCALAR_UMBRAL="0",
                          LEGERE_ESCALAR_MODO="regiones", LEGERE_ESCALAR_REG_CONF="0.85")
    elif modo == "esc":
        os.environ.update(LEGERE_ESCALAR="1", LEGERE_ESCALAR_ELECCION="reemplazar", LEGERE_ESCALAR_UMBRAL="0")
    else:
        os.environ["LEGERE_ESCALAR"] = "0"
    import legereocr
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    print("legereocr:", legereocr.__file__, modo, flush=True)
    L = Legere(perfil=os.environ.get("PERFIL_VERIF", "maximo"))
    out = json.loads(salida.read_text(encoding="utf-8")) if salida.exists() else {}
    for it in json.loads(lista.read_text(encoding="utf-8")):
        if it["id"] in out:
            continue
        t0 = time.perf_counter()
        pg = L.analizar(it["img"]).paginas[0]
        ms = (time.perf_counter() - t0) * 1000
        conf = {id(l) for l in lineas_confiables(pg)}
        out[it["id"]] = {"ms": ms, "pcb": pg.diagnostico.get("prop_conf_baja"), "ancho": pg.ancho, "alto": pg.alto,
                         "lineas": [{"t": l.texto, "c": list(l.caja), "p": l.confianza, "ok": id(l) in conf}
                                    for l in pg.lineas]}
        salida.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("listo", len(out), flush=True)
    L.cerrar()


if __name__ == "__main__":
    main()
