"""E0 del costo de las tablas: reparto del tiempo por etapa en paginas de OmniDocBench (prueba).

    LEGERE_MODELOS=<modelos> python benchmark/velocidad/e0_tablas.py SALIDA.json [--n 12] [--perfil equilibrado]
        [--con-tabla N --sin-tabla M]

Instrumenta (sin cambiar resultados) V3, la extraccion de region (SLANet+cruce), el consenso y lo demas de las
tablas; el resto de la pagina es det/rec/post. Con la máquina cargada valen los porcentajes.
"""
import argparse
import collections
import json
import os
import pickle
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
import analizar  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("salida")
ap.add_argument("--con-tabla", type=int, default=10)
ap.add_argument("--sin-tabla", type=int, default=6)
ap.add_argument("--perfil", default="equilibrado")
ap.add_argument("--layout", default="")
a = ap.parse_args()
os.environ.setdefault("LEGERE_ARENA", "0")
if a.layout:
    os.environ["LEGERE_TABLAS_LAYOUT"] = a.layout

# paginas con/sin tabla segun el cache del arnes de Markdown (solo para ELEGIR; los tiempos son frescos)
con, sin = [], []
for n in analizar.paginas_locales("prueba"):
    try:
        pag = analizar.cargar(n)["pagina"]
    except Exception:
        continue
    (con if pag.tablas else sin).append(n)
con, sin = con[:a.con_tabla], sin[:a.sin_tabla]

from legereocr import Legere  # noqa: E402
from legereocr.motores import layout_v3  # noqa: E402
from legereocr import tablas as T  # noqa: E402
from legereocr.tablas import detector as D  # noqa: E402

acum = collections.defaultdict(float)


def envolver(obj, nombre, clave):
    est = isinstance(obj.__dict__.get(nombre), staticmethod)
    f = getattr(obj, nombre)

    def g(*args, **kw):
        t = time.perf_counter()
        try:
            return f(*args, **kw)
        finally:
            acum[clave] += time.perf_counter() - t
    setattr(obj, nombre, staticmethod(g) if est else g)


envolver(layout_v3.LayoutV3, "_correr", "v3_red")
envolver(T.ExtractorTablas, "extraer", "tablas_total")
envolver(T.ExtractorTablas, "_extraer_region", "region(slanet+cruce)")
envolver(T.ExtractorTablas, "_aplicar_consenso", "consenso")
envolver(D.DetectorLayoutDETR, "regiones_tabla", "detector_tablas")
import legereocr.tablas.aritmetica as AR  # noqa: E402
envolver(T.ExtractorTablas, "figuras", "figuras_S")

import legereocr; print("legereocr:", legereocr.__file__, flush=True)
lg = Legere(a.perfil)
res = []
try:
    lg.analizar(analizar.BASE / "images" / (con or sin)[0], tablas=True)    # calentamiento
    for n in con + sin:
        acum.clear()
        t0 = time.perf_counter()
        doc = lg.analizar(analizar.BASE / "images" / n, tablas=True)
        tot = time.perf_counter() - t0
        pg = doc.paginas[0]
        fila = {"con_tabla": n in con, "n_tablas": len(pg.tablas or []), "total": tot, **dict(acum),
                "tiempos_ms": getattr(pg, "diagnostico", {}).get("tiempos_ms") if isinstance(getattr(pg, "diagnostico", None), dict) else None}
        res.append(fila)
        print(f"{'T' if fila['con_tabla'] else '-'} {tot:6.2f}s v3={acum['v3_red']:.2f} reg={acum['region(slanet+cruce)']:.2f} "
              f"cons={acum['consenso']:.2f} tab={acum['tablas_total']:.2f}", flush=True)
finally:
    lg.cerrar()
Path(a.salida).write_text(json.dumps(res, indent=1), encoding="utf-8")
for grupo in (True, False):
    f = [r for r in res if r["con_tabla"] == grupo]
    if f:
        m = lambda k: sum(r.get(k, 0) for r in f) / len(f)   # noqa: E731
        print("CON tabla" if grupo else "SIN tabla", len(f), "pags: total %.2f v3 %.2f region %.2f consenso %.2f tablas_total %.2f figuras_S %.2f" %
              (m("total"), m("v3_red"), m("region(slanet+cruce)"), m("consenso"), m("tablas_total"), m("figuras_S")))
