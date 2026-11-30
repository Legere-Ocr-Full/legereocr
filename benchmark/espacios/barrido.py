"""Barrido de H1 (probabilidad), H2 (tinta), H3 (combinación logística) y oráculo sobre CORD (gt o det).

AJUSTE = CORD dev (validation); PRUEBA = CORD test (una vez: ``--prueba``). H3 se ajusta en dev (validación cruzada
por documento al evaluar dev) y se aplica a test con el modelo ajustado en todo dev.
Uso: ESPACIOS_DATOS=... python -I -X utf8 barrido.py [--modo gt|det] [--prueba]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datos  # noqa: E402
import nucleo_esp as ne  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--modo", default="gt")
ap.add_argument("--prueba", action="store_true")
ap.add_argument("--entrena", default="", help="gt|det|pool: banco de ajuste del modelo H3 (defecto = --modo)")
a = ap.parse_args()
tab = datos.tabla()
ne.TAB_GLOBAL[:] = tab
aj = datos.cord("aj", a.modo)
ne.preparar(aj, tab)


def pares_xy(docs):
    X, y = [], []
    for d in docs:
        for ln in d["lineas"]:
            for p in ln["_r"]["pares"]:
                if p["y"] is not None:
                    X.append(ne.vector(p))
                    y.append(p["y"])
    return np.array(X), np.array(y, float)


def decide_umbral(campo, th):
    return lambda ln, r: {p["i"] for p in r["pares"] if p[campo] > th}


def decide_modelo(mod, th):
    def f(ln, r):
        if not r["pares"]:
            return set()
        pr = ne.predecir(ln.get("_mod", mod), np.array([ne.vector(p) for p in r["pares"]]))
        return {p["i"] for p, q in zip(r["pares"], pr) if q > th}
    return f


def tabla(docs, nombre, modelos=None):
    base = ne.evaluar(docs, tab, None)
    print(f"== {nombre}: base {ne.resumen(base)['cer']:.3f} (sin esp {ne.resumen(base)['cer_ns']:.3f}, F1 {ne.resumen(base)['f1']:.2f})")
    print("oraculo  ", ne.comparar(base, ne.evaluar(docs, tab, lambda ln, r: {p["i"] for p in r["pares"] if p["y"] == 1})))
    for th in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        print(f"H1 psp>{th:<5}", ne.comparar(base, ne.evaluar(docs, tab, decide_umbral("psp_max", th))))
    for th in (0.3, 0.5, 0.75, 1.0, 1.5):
        print(f"H2 gap/pitch>{th:<4}", ne.comparar(base, ne.evaluar(docs, tab, decide_umbral("gap_pitch", th))))
    for th in (2, 3, 4, 6, 10):
        print(f"H2 gap/med>{th:<4}", ne.comparar(base, ne.evaluar(docs, tab, decide_umbral("gap_med", th))))
    if modelos:
        for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            print(f"H3 p>{th:<4}", ne.comparar(base, ne.evaluar(docs, tab, decide_modelo(modelos, th))))


ent = a.entrena or a.modo
if ent == a.modo:
    docs_ent = aj
elif ent == "pool":
    otro = datos.cord("aj", "gt" if a.modo == "det" else "det")
    ne.preparar(otro, tab)
    docs_ent = aj + otro
else:
    docs_ent = datos.cord("aj", ent)
    ne.preparar(docs_ent, tab)
X, y = pares_xy(docs_ent)
print("modelo H3 entrenado en", ent, "pares", len(y), "positivos", int(y.sum()))
mod = ne.regresion_logistica(X, y)
if ent in (a.modo, "pool"):
    # validación cruzada de 2 pliegues por documento de dev: cada documento se puntúa con el modelo del otro pliegue
    par = [d for k, d in enumerate(aj) if k % 2 == 0]
    imp = [d for k, d in enumerate(aj) if k % 2 == 1]
    extra = [] if ent == a.modo else docs_ent[len(aj):]
    m_par = ne.regresion_logistica(*pares_xy(imp + extra))
    m_imp = ne.regresion_logistica(*pares_xy(par + extra))
    for d in par:
        for ln in d["lineas"]:
            ln["_mod"] = m_par
    for d in imp:
        for ln in d["lineas"]:
            ln["_mod"] = m_imp
tabla(aj, f"AJUSTE CORD dev {a.modo} (H3 con validación cruzada)", mod)
if a.prueba:
    te = datos.cord("te", a.modo)
    ne.preparar(te, tab)
    tabla(te, f"PRUEBA CORD test {a.modo}", mod)
