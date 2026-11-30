"""Medicion en el banco sintetico de tablas escaneadas con reglas finas (``generar_reglas.py``): cell-F1 y estructura.

Un OCR por pagina; las tablas se extraen con cada politica de ``LEGERE_TABLAS_REGLAS_FINAS`` (0 defecto, 1 = F2 original,
2.. = variantes con filtros) y se compara por pares con IC95 (bootstrap pareado) contra la politica base ``0``.
Uso: LEGERE_REGLAS_DATOS=DIR python benchmark/tablas/medir_reglas.py --pols 0 1 2 [--salida r.json] [--paneles DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas"))
MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")


CLAVES = ("f1", "dims_ok", "lf1", "ldims_ok", "lextra")


def ic95(dif, n=4000, semilla=7):
    dif = np.asarray(dif, float)
    if not len(dif):
        return 0.0, 0.0, 0.0
    rng = np.random.RandomState(semilla)
    medias = [dif[rng.randint(0, len(dif), len(dif))].mean() for _ in range(n)]
    return float(dif.mean()), float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def main():
    from medir import _celdas_predichas, _celdas_verdad, cell_f1
    from reglas_real import panel
    ap = argparse.ArgumentParser()
    ap.add_argument("--pols", nargs="+", default=["0", "1"])
    ap.add_argument("--salida")
    ap.add_argument("--paneles")
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    carpeta = Path(os.environ["LEGERE_REGLAS_DATOS"])
    verdad = json.loads((carpeta / "verdad.json").read_text(encoding="utf-8"))["tablas"]
    if a.max:
        verdad = verdad[: a.max]
    os.environ.setdefault("LEGERE_ARENA", "0")
    os.environ.update({"LEGERE_TABLAS_AJUSTE": "1", "LEGERE_TABLAS_PARTIR_FILAS": "1"})
    from legereocr import ingesta
    from legereocr.api import Legere
    from legereocr.tablas import extraer_tablas
    ocr = Legere(perfil="auto", modelos_dir=MODELOS)
    if a.paneles:
        Path(a.paneles).mkdir(parents=True, exist_ok=True)
    filas = []
    for t in verdad:
        cruda = next(iter(ingesta.iterar_paginas(carpeta / t["archivo"])))
        pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
        gt = _celdas_verdad({"celdas": t["celdas"]})
        reg = {"archivo": t["archivo"], "estilo": t["estilo"], "dpi": t["escaneo"]["dpi"], "sombra": t["sombra"],
               "gt": [t["n_filas"], t["n_columnas"]]}
        res = {}
        for pol in a.pols:
            os.environ["LEGERE_TABLAS_REGLAS_FINAS"] = pol
            try:
                tablas = list(extraer_tablas(pagina, imagen, modelos_dir=MODELOS))
            except Exception as e:
                tablas = []
                reg[f"err_{pol}"] = type(e).__name__
            res[pol] = tablas
            # motor de lineas SOLO (lo que cambian las reglas finas), sin SLANet ni consenso
            try:
                from legereocr.salidas.estructura_tabla import construir_tablas_afinadas
                pals = [p for ln in pagina.lineas for p in ln.palabras if p.texto.strip()]
                vis, _ = construir_tablas_afinadas(imagen, pals, pagina.lineas, [tuple(t.region) for t in tablas])
            except Exception:
                vis = []
            if vis:
                pred = lambda v: {(c.fila, c.columna): " ".join(c.texto().lower().split()) for c in v.celdas if c.texto().strip()}
                mv = max(vis, key=lambda v: cell_f1(pred(v), gt)[2])
                reg[f"lf1_{pol}"] = round(cell_f1(pred(mv), gt)[2], 4)
                reg[f"ldims_ok_{pol}"] = int([mv.n_filas, mv.n_columnas] == reg["gt"])
                reg[f"ldims_{pol}"] = [mv.n_filas, mv.n_columnas]
                reg[f"lextra_{pol}"] = len(vis) - 1
            else:
                reg[f"lf1_{pol}"] = 0.0
                reg[f"ldims_ok_{pol}"] = 0
                reg[f"lextra_{pol}"] = 0
            if tablas:
                mejor = max(tablas, key=lambda x: cell_f1(_celdas_predichas(x), gt)[2])
                f1 = cell_f1(_celdas_predichas(mejor), gt)[2]
                reg[f"f1_{pol}"] = round(f1, 4)
                reg[f"dims_{pol}"] = [mejor.n_filas, mejor.n_columnas]
                reg[f"dims_ok_{pol}"] = int([mejor.n_filas, mejor.n_columnas] == reg["gt"])
                reg[f"n_{pol}"] = len(tablas)
            else:
                reg[f"f1_{pol}"] = 0.0
                reg[f"dims_ok_{pol}"] = 0
                reg[f"n_{pol}"] = 0
        filas.append(reg)
        if a.paneles and len(a.pols) > 1 and any(reg[f"f1_{p}"] != reg[f"f1_{a.pols[0]}"] for p in a.pols[1:]):
            panel(imagen, [res[p] for p in a.pols], a.pols, Path(a.paneles) / (Path(t["archivo"]).stem + ".jpg"))
        print(t["archivo"], {p: reg[f"f1_{p}"] for p in a.pols}, flush=True)
    out = {"n": len(filas), "filas": filas, "resumen": {}}
    base = a.pols[0]
    for p in a.pols:
        r = {k: round(float(np.mean([f[f"{k}_{p}"] for f in filas])), 4) for k in CLAVES}
        if p != base:
            for k in CLAVES:
                m, lo, hi = ic95([f[f"{k}_{p}"] - f[f"{k}_{base}"] for f in filas])
                r[f"d_{k}_vs_{base}"] = [round(m, 4), round(lo, 4), round(hi, 4)]
        out["resumen"][p] = r
    print(json.dumps(out["resumen"], indent=1))
    if a.salida:
        Path(a.salida).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
