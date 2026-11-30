"""Aporte de cada señal/veto de ``post.union_paginas``: quita una y vuelve a medir (sin OCR; usa ``cache_ocr``).

Uso: .venv/Scripts/python.exe -I benchmark/union/ablacion.py
Requiere haber corrido ``correr.py`` antes (llena ``benchmark/validacion/union_sintetico/cache_ocr``). Imprime
TP/FP/FN de tablas y párrafos por conjunto (ajuste / prueba) para la regla completa y para cada ablación.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from legereocr.post import union_paginas as U  # noqa: E402

DATOS = RAIZ / "benchmark" / "validacion" / "union_sintetico"

ABLACIONES = {
    "completa": {},
    "sin columnas_compatibles (señal)": {"pesos_t": {"columnas_compatibles": 0.0}},
    "sin veto columnas_incompatibles": {"parche": {"_columnas_incompatibles": True}},
    "sin veto reticula_distinta": {"const": {"_TOL_RETICULA_VETO": 9.0}},
    "sin veto cabecera_propia_distinta": {"fn": {"_abre_con_cabecera_propia": lambda *a: False}},
    "parrafo: sin ancho tipico": {"fn": {"_ancho_tipico": lambda *a: None}},
    "parrafo: minuscula pesa 1 (exige otra señal)": {"pesos_p": {"minuscula_inicial": 1.0}},
    "parrafo: sin cierre_abierto": {"pesos_p": {"cierre_abierto": 0.0}},
}


def medir(nombre: str, cfg: dict, manifiesto: list[dict]) -> dict:
    originales = {}
    pt, pp = dict(U._PESOS_TABLA), dict(U._PESOS_PARRAFO)
    for k, v in cfg.get("pesos_t", {}).items():
        U._PESOS_TABLA[k] = v
    for k, v in cfg.get("pesos_p", {}).items():
        U._PESOS_PARRAFO[k] = v
    for k, v in {**cfg.get("const", {}), **cfg.get("fn", {})}.items():
        originales[k] = getattr(U, k)
        setattr(U, k, v)
    if cfg.get("parche"):                                 # veto columnas_incompatibles: columnas "regulares" sin límite
        originales["_columnas_compatibles"] = U._columnas_compatibles
        orig = U._columnas_compatibles
        U._columnas_compatibles = lambda *a: ([f for f in orig(*a)[0] if f >= 0.2], 0)
    cuentas: dict = {}
    try:
        for m in manifiesto:
            conj = "prueba" if m["id"].endswith("_pr") else "ajuste"
            verdad = json.loads(Path(m["verdad"]).read_text(encoding="utf-8"))
            for var in ("limpio", "deg"):
                doc, tablas = pickle.loads((DATOS / "cache_ocr" / f"{m['id']}_{var}.pkl").read_bytes())
                res = U.analizar(doc, tablas)
                pred = {"tabla": {g["paginas"][i] for g in res["tablas"] for i in range(len(g["paginas"]) - 1)},
                        "parrafo": {e["de"]["pagina"] for e in res["parrafos"]}}
                for s in verdad["saltos"]:
                    for tipo, clave in (("tabla", "tabla_partida"), ("parrafo", "parrafo_partido")):
                        v, p = bool(s[clave]), s["salto"] in pred[tipo]
                        c = cuentas.setdefault((conj, tipo), [0, 0, 0])
                        c[0] += v and p
                        c[1] += (not v) and p
                        c[2] += v and (not p)
    finally:
        for k, v in originales.items():
            setattr(U, k, v)
        U._PESOS_TABLA.clear(); U._PESOS_TABLA.update(pt)
        U._PESOS_PARRAFO.clear(); U._PESOS_PARRAFO.update(pp)
    return cuentas


def main() -> int:
    manifiesto = json.loads((DATOS / "manifiesto.json").read_text(encoding="utf-8"))
    print("TP/FP/FN por conjunto (cada salto cuenta en limpio y en degradado)")
    for nombre, cfg in ABLACIONES.items():
        c = medir(nombre, cfg, manifiesto)
        print(f"{nombre:55s}", " | ".join(f"{conj}/{tipo} {a}/{b}/{d}" for (conj, tipo), (a, b, d) in sorted(c.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
