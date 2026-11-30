"""Verificacion extremo a extremo de la cirugia de V3 en tablas: mismas tablas (region, rejilla, celdas, texto) con y sin ella.

    LEGERE_MODELOS=<modelos> LEGERE_OMNI_BASE=<omnidocbench> [LEGERE_GRAFO_V3=0] python benchmark/velocidad/verif_v3_tablas.py SALIDA.pkl [prueba|ajuste|todas]
    python benchmark/velocidad/verif_v3_tablas.py --comparar A.pkl B.pkl

Usa las lineas OCR ya cacheadas del arnes de Markdown (``analizar.py``): solo corre V3 + SLANet + consenso.
"""
import os
import pickle
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))


def firma(tablas):
    out = []
    for t in tablas:
        celdas = sorted((c.fila, c.columna, c.rowspan, c.colspan, c.texto) for c in t.celdas)
        out.append((tuple(round(v, 1) for v in t.region), t.n_filas, t.n_columnas, bool(t.dudosa), tuple(celdas)))
    return out


def main():
    if sys.argv[1] == "--comparar":
        a, b = (pickle.load(open(p, "rb")) for p in sys.argv[2:4])
        claves = sorted(set(a) & set(b))
        dif = [k for k in claves if a[k]["firma"] != b[k]["firma"]]
        n_t = sum(len(a[k]["firma"]) for k in claves)
        print(f"paginas {len(claves)}, tablas {n_t}, paginas con tablas distintas: {len(dif)}")
        for k in dif[:10]:
            print("  distinta:", k[:50], len(a[k]["firma"]), len(b[k]["firma"]))
        ta, tb = sum(a[k]["seg"] for k in claves), sum(b[k]["seg"] for k in claves)
        print(f"tiempo de extraer() suma A {ta:.1f} s, B {tb:.1f} s, razon B/A {tb / ta:.3f} (con carga)")
        return
    import analizar
    from legereocr import Legere
    from legereocr.tablas import ExtractorTablas
    import cv2
    import numpy as np

    part = sys.argv[3] if len(sys.argv) > 3 else "prueba"
    nombres = analizar.paginas_locales(None if part == "todas" else part)
    lg = Legere("equilibrado")
    ex = ExtractorTablas(lg._modelos_dir, lg._perfil)
    res = {}
    for i, n in enumerate(nombres):
        try:
            pag = analizar.cargar(n)["pagina"]
        except Exception:
            continue
        img = cv2.imdecode(np.fromfile(str(analizar.BASE / "images" / n), np.uint8), cv2.IMREAD_COLOR)
        t = time.perf_counter()
        tabs = ex.extraer(pag.lineas, img)
        res[n] = {"firma": firma(tabs), "seg": time.perf_counter() - t}
        if (i + 1) % 20 == 0:
            print(i + 1, flush=True)
    pickle.dump(res, open(sys.argv[1], "wb"))
    lg.cerrar()
    print("listo", len(res), "tablas", sum(len(v["firma"]) for v in res.values()))


main()
