"""Análisis del estudio de vistas sobre las capturas (capturar_*.py): vista por vista, oráculo, fusiones, subconjuntos.

    python -I -X utf8 benchmark/vistas/analizar.py vista  DIR [DIR2 ...]        # tabla por vista + oráculo
    python -I -X utf8 benchmark/vistas/analizar.py fusion DIR [...] --vistas a,b,c --umbral 0.5
Importa vistas_lib (Lectura) para des-pickelar.
"""
from __future__ import annotations

import argparse
import gzip
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import vistas_lib as V  # noqa: E402


def cargar(dirs, gt_conf_min=0.8, min_chars=2):
    """Lista de líneas {grupo, parte, gt, vistas{nombre: Lectura}}; grupo = página (o base para el bootstrap)."""
    out = []
    for d in dirs:
        for f in sorted(Path(d).glob("*.pkl.gz")):
            with gzip.open(f, "rb") as fh:
                reg = pickle.load(fh)
            grupo = reg.get("base") or f"{Path(d).name}:{reg.get('i', f.stem)}"
            for ln in reg["lineas"]:
                gt = V.norm(ln["gt"])
                if len(gt) < min_chars or ln.get("gt_conf", 1.0) < gt_conf_min:
                    continue
                out.append({"grupo": grupo, "pag": f.stem, "cond": reg.get("cond", ""), "gt": gt, "vistas": ln["vistas"]})
    return out


def matriz(lineas, nombres):
    n = len(lineas)
    E = np.zeros((n, len(nombres)))
    C = np.zeros((n, len(nombres)))
    for i, ln in enumerate(lineas):
        for j, nom in enumerate(nombres):
            l = ln["vistas"].get(nom)
            E[i, j] = V.edits(ln["gt"], l.texto) if l else np.nan
            C[i, j] = l.conf if l else np.nan
    return E, C


def resumen_vistas(lineas, umbral=0.5):
    nombres = ["base"] + [k for k in V.VISTAS if all(k in ln["vistas"] for ln in lineas[:5])]
    E, C = matriz(lineas, nombres)
    ngt = np.array([len(ln["gt"]) for ln in lineas], dtype=float)
    grupos = np.array([ln["grupo"] for ln in lineas])
    dud = C[:, 0] < umbral
    e0 = E[:, 0]
    ok = ~np.isnan(E).any(axis=1)
    print(f"líneas {len(lineas)} (completas {ok.sum()}), dudosas(<{umbral}) {dud.sum()} ({dud.mean():.1%}); "
          f"CER base {e0.sum() / ngt.sum():.4f}; errores en dudosas {e0[dud].sum() / max(e0.sum(), 1):.1%}")
    orac = np.nanmin(E, axis=1)
    print(f"ORÁCULO (mejor de {len(nombres)} por línea): CER {orac.sum() / ngt.sum():.4f}; solo dudosas {(e0[~dud].sum() + orac[dud].sum()) / ngt.sum():.4f}")
    print(f"{'vista':14s} {'CERsola':>8s} {'dif':>8s} {'IC95':>18s} | {'orac(b,v)':>9s} {'ganado':>7s} | dudosas: {'CERsola':>8s} {'orac':>7s}")
    filas = []
    for j, nom in enumerate(nombres[1:], 1):
        ev = E[:, j]
        d, lo, hi = V.boot_pareado(ev, e0, ngt, grupos, B=500)
        o = np.minimum(e0, ev)
        filas.append((nom, ev.sum() / ngt.sum(), d, lo, hi, (e0 - o).sum(), (e0[dud] - o[dud]).sum()))
        print(f"{nom:14s} {ev.sum() / ngt.sum():8.4f} {d:+8.4f} [{lo:+.4f},{hi:+.4f}] | {o.sum() / ngt.sum():9.4f} "
              f"{(e0 - o).sum():7.0f} | {ev[dud].sum() / max(ngt[dud].sum(), 1):8.4f} {(e0[dud] - o[dud]).sum():7.0f}")
    return nombres, E, C, ngt, grupos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--umbral", type=float, default=0.5)
    ap.add_argument("--conds", default="")
    a = ap.parse_args()
    lineas = cargar(a.dirs)
    if a.conds:
        c = set(a.conds.split(","))
        lineas = [l for l in lineas if l["cond"] in c]
    if a.modo == "vista":
        resumen_vistas(lineas, a.umbral)


if __name__ == "__main__":
    main()


# ------------------------------- fusiones y compuerta -------------------------------

def fusionar(ln, nombres, tipo, tabla=None):
    lects = [ln["vistas"][n] for n in nombres]
    if tipo == "mejor":
        return V.fusion_mejor_conf(lects)[0]
    if tipo == "promedio":
        return V.fusion_promedio(lects, tabla, ref=0)[0]
    if tipo == "rover":
        return V.fusion_rover(lects)[0]
    if tipo == "rover_base":          # pivote = base
        return V.fusion_rover(lects, pivote=0)[0]
    raise ValueError(tipo)


def tabla_ctc_aprox():
    """Tabla índice→carácter del reconocedor por defecto (para el promedio de posteriores)."""
    from legereocr import Legere
    lg = Legere()
    return lg._asegurar_motores()[1].tabla_ctc


def evaluar_fusion(lineas, nombres, tipos=("mejor", "rover", "promedio"), umbrales=(0.5, 0.7, 0.8, 0.9, 0.95, 1.01), tabla=None):
    ngt = np.array([len(ln["gt"]) for ln in lineas], dtype=float)
    grupos = np.array([ln["grupo"] for ln in lineas])
    base = np.array([V.edits(ln["gt"], ln["vistas"]["base"].texto) for ln in lineas], dtype=float)
    cb = np.array([ln["vistas"]["base"].conf for ln in lineas])
    res = {}
    for t in tipos:
        fe = np.array([V.edits(ln["gt"], fusionar(ln, nombres, t, tabla)) for ln in lineas], dtype=float)
        for u in umbrales:
            m = cb < u
            e = np.where(m, fe, base)
            d, lo, hi = V.boot_pareado(e, base, ngt, grupos, B=500)
            res[(t, u)] = (e.sum() / ngt.sum(), d, lo, hi, m.mean())
    return base.sum() / ngt.sum(), res
