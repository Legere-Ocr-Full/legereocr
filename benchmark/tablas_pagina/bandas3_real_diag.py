"""Diagnóstico (SOLO conteos) de las tablas reales donde las bandas se aceptan: para cada página con una aceptación,
dimensiones de la lectura entera, de las bandas, de la rejilla de líneas, etiqueta del consenso y marca dudosa, con
las bandas por defecto y con LEGERE_TABLAS_BANDAS=0. No guarda texto ni nombres.

  python -I -X utf8 bandas3_real_diag.py <real_pliegos.json> <salida.json>   (LEGERE_CORPUS_REAL_B, LEGERE_MODELOS)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("LEGERE_ARENA", "0")

from legereocr.api import Legere  # noqa: E402
from legereocr.tablas import bandas as B  # noqa: E402
from legereocr.tablas import consenso as C  # noqa: E402

EV: list[dict] = []
_a0, _c0, _k0 = B.acepta, C.combinar, B.cortes


def _k(cajas, alto, leidas=None):
    r = _k0(cajas, alto, leidas)
    EV.append({"ev": "cortes", "renglones": len(B.renglones(cajas)), "leidas": leidas, "cortes": len(r)})
    return r


def _a(e, b, n=None):
    r = _a0(e, b, n)
    cols = sorted({c.columna for c in b.celdas}) if b.celdas and hasattr(b.celdas[0], "columna") else []
    EV.append({"ev": "acepta", "ok": bool(r), "n_renglones": n, "entera": [e.n_filas, e.n_columnas, len(e.celdas)],
               "bandas": [b.n_filas, b.n_columnas, len(b.celdas)]})
    return r


def _c(ts_list, visuales):
    for tv in visuales:
        EV.append({"ev": "linea", "dims": [tv.n_filas, tv.n_columnas], "celdas": len(tv.celdas), "calidad": round(C._calidad_visual(tv), 2)})
    for ts in ts_list:
        EV.append({"ev": "slanet", "dims": [ts.n_filas, ts.n_columnas], "dudosa": bool(ts.dudosa)})
    fin = _c0(ts_list, visuales)
    for t in fin:
        EV.append({"ev": "final", "dims": [t.n_filas, t.n_columnas], "dudosa": bool(t.dudosa),
                   "consenso": (t.verificacion or {}).get("consenso"), "motivo": t.motivo_dudosa})
    return fin


B.acepta, C.combinar, B.cortes = _a, _c, _k


def main():
    datos = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    objetivos = [(c["pdf"], c["pag"]) for c in datos["casos"] if any(e["ev"] == "acepta" and e["ok"] for e in c["eventos"])]
    ocr = Legere(perfil="auto", modelos_dir=Path(os.environ["LEGERE_MODELOS"]))
    pdfs = sorted((Path(os.environ["LEGERE_CORPUS_REAL_B"]) / "extraido").rglob("*.pdf"))
    res = []
    for k, i in objetivos:
        reg = {"caso": len(res) + 1}
        for etiqueta, v in (("on", None), ("off", "0")):
            if v is None:
                os.environ.pop("LEGERE_TABLAS_BANDAS", None)
            else:
                os.environ["LEGERE_TABLAS_BANDAS"] = v
            EV.clear()
            ocr.analizar(pdfs[k], paginas=slice(i, i + 1), tablas=True)
            reg[etiqueta] = list(EV)
        os.environ.pop("LEGERE_TABLAS_BANDAS", None)
        res.append(reg)
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
