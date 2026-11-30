"""E0 del beam: fraccion de lineas que entran y costo por modo (off / dudosas / texto) con el LM del dominio.

    LEGERE_MODELOS=<modelos> LEGERE_DATOS_RAIZ=<raiz con benchmark/fase0/corpus> python benchmark/velocidad/beam_e0.py SALIDA.json [N] [--perfilar]

Corre N imagenes del GT (cada 4a, variantes mezcladas) por modo y suma: tiempo de pagina, ``tiempos_ms['beam']``, lineas totales,
lineas decodificadas por el beam y cambiadas. ``--perfilar`` agrega un cProfile del modo texto (donde se va el tiempo del beam).
"""
import cProfile
import json
import os
import pstats
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
DATOS = Path(os.environ.get("LEGERE_DATOS_RAIZ") or RAIZ)
os.environ["LEGERE_ARENA"] = "0"
os.environ["LEGERE_NIVEL2"] = "0"
from legereocr import Legere  # noqa: E402

N = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 40
corpus = DATOS / "benchmark" / "fase0" / "corpus"
man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
imgs = [corpus / v["archivo"] for it in man["items"] for v in it["variantes"].values()][::4][:N]
res = {}
for modo in ("off", "dudosas", "texto"):
    lg = Legere("equilibrado", dominio="es-legal", beam=modo, modelos_dir=os.environ["LEGERE_MODELOS"])
    lg.analizar(imgs[0], tablas=False)
    pr = cProfile.Profile() if ("--perfilar" in sys.argv and modo == "texto") else None
    tot = {"pag_ms": 0.0, "beam_ms": 0.0, "lineas": 0, "dec": 0, "camb": 0, "seg": 0.0}
    for im in imgs:
        t = time.perf_counter()
        if pr:
            pr.enable()
        doc = lg.analizar(im, tablas=False)
        if pr:
            pr.disable()
        tot["seg"] += time.perf_counter() - t
        for pg in doc.paginas:
            d = pg.diagnostico or {}
            tot["pag_ms"] += pg.tiempo_ms or 0
            tot["beam_ms"] += (d.get("tiempos_ms") or {}).get("beam", 0)
            tot["lineas"] += len(pg.lineas or [])
            tot["dec"] += d.get("n_beam_decodificadas", 0)
            tot["camb"] += d.get("n_beam_cambiadas", 0)
    res[modo] = tot
    print(modo, {k: round(v, 1) for k, v in tot.items()}, flush=True)
    if pr:
        st = pstats.Stats(pr)
        st.sort_stats("cumulative").print_stats(r"decodificacion|pyctcdecode|kenlm|language_model|decoder", 14)
    lg.cerrar()
Path(sys.argv[1]).write_text(json.dumps(res, indent=1), encoding="utf-8")
