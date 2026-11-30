"""Compuerta previa de bandas en pliegos reales (SOLO conteos): las páginas donde la corrida de verificación disparó
bandas, con y sin ``LEGERE_TABLAS_BANDAS_PREVIA=0``; se compara dimensiones, celdas y dudosa de cada tabla.

  python -I -X utf8 bandas3_real_previa.py <real_pliegos.json> <salida.json>   (LEGERE_CORPUS_REAL_B, LEGERE_MODELOS)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("LEGERE_ARENA", "0")

from legereocr.api import Legere  # noqa: E402
from legereocr.tablas import bandas as B  # noqa: E402

EV: list[dict] = []
_k0 = B.cortes


def _k(cajas, alto, leidas=None):
    r = _k0(cajas, alto, leidas)
    EV.append(len(r))
    return r


B.cortes = _k


def firma(t):
    return [t.n_filas, t.n_columnas, len(t.celdas), bool(t.dudosa), sum(len(c.texto or "") for c in t.celdas)]


def main():
    datos = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    objetivos = [(c["pdf"], c["pag"]) for c in datos["casos"]]
    ocr = Legere(perfil="auto", modelos_dir=Path(os.environ["LEGERE_MODELOS"]))
    pdfs = sorted((Path(os.environ["LEGERE_CORPUS_REAL_B"]) / "extraido").rglob("*.pdf"))
    res = []
    for n, (k, i) in enumerate(objetivos):
        reg = {"caso": n + 1}
        for etiqueta in (("on", "off") if n % 2 == 0 else ("off", "on")):
            if etiqueta == "off":
                os.environ["LEGERE_TABLAS_BANDAS_PREVIA"] = "0"
            else:
                os.environ.pop("LEGERE_TABLAS_BANDAS_PREVIA", None)
            EV.clear()
            t0 = time.perf_counter()
            doc = ocr.analizar(pdfs[k], paginas=slice(i, i + 1), tablas=True)
            reg[etiqueta] = {"s": round(time.perf_counter() - t0, 2), "disparos": sum(1 for x in EV if x),
                             "tablas": [firma(t) for t in (doc.paginas[0].tablas or [])] if doc.paginas else []}
        os.environ.pop("LEGERE_TABLAS_BANDAS_PREVIA", None)
        reg["identica"] = reg["on"]["tablas"] == reg["off"]["tablas"]
        res.append(reg)
        print(n + 1, len(objetivos), reg["identica"], reg["on"]["disparos"], reg["off"]["disparos"], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
