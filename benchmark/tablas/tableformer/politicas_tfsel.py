"""Puntúa reglas de elección entre el defecto y TableFormer sobre lo que dejó ``par_tf.py`` (sin correr modelos).

Elegir una candidata equivale a su resultado (el consenso solo ve la tabla elegida), así que el TEDS de una regla es el
de la candidata que escoge. IC95 por bootstrap pareado por tabla (2000, semilla 42).

    python -I politicas_tfsel.py ajuste.jsonl [--por-banco] [--politica nombre ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from types import SimpleNamespace

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
from legereocr.tablas import seleccion  # noqa: E402

BANCOS = ["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"]


def cargar(ruta: str) -> list[dict]:
    filas = [json.loads(x) for x in Path(ruta).read_text(encoding="utf-8").split("\n") if x.strip()]
    return [r for r in filas if "def" in r and "tf" in r and not r.get("error")]


def ic(dif: np.ndarray, n: int = 2000, semilla: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(semilla)
    m = float(dif.mean())
    if len(dif) < 2 or not np.any(dif):
        return m, m, m
    idx = rng.integers(0, len(dif), (n, len(dif)))
    bs = dif[idx].mean(axis=1)
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(m, lo, hi) -> str:
    estrella = "*" if (lo > 0 or hi < 0) else ""
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{estrella}"


def es_digital(r: dict) -> bool:
    return r.get("fondo", 0) >= 254.0


PESOS_PRUEBAS = {
    "A": {"huecos": 1, "partidas65": 1, "filas_menos": 1, "filas_vacias": 1},
    "B": {"huecos": 1, "partidas65": 1, "filas_menos": 1},
    "C": {"huecos": 1, "partidas65": 1, "filas_menos": 1, "filas_vacias": 1, "vacias": 0.3},
    "D": {"partidas65": 1, "filas_menos": 1, "filas_vacias": 1},
    "E": {"huecos": 1, "partidas65": 1},
    "F": {"huecos": 1, "partidas": 1, "filas_menos": 1, "filas_vacias": 1, "bandas": 0.5},
}


def corre_tf(r: dict, k: int = 1) -> bool:
    """Compuerta barata (H2): TableFormer solo se corre si el recorte NO es digital con reglas, o si es digital sin
    reglas horizontales internas."""
    return (not es_digital(r)) or r["reglas_h"]["total"] <= k


def _ok(w, m):
    return lambda r: seleccion.elegir(r["def"]["rasgos"], r["tf"]["rasgos"], w, m)


def _veto(r, tol):
    """Veto de contenido perdido: TableFormer no gana si deja fuera de toda celda más palabras que el defecto."""
    return r["tf"]["rasgos"]["huecos"] > r["def"]["rasgos"]["huecos"] + tol


def politicas() -> dict:
    """Cada política devuelve ``(usa_tf, corre_defecto, corre_tf)``: qué candidata sale y qué motores hubo que correr."""
    P = {}
    P["defecto"] = lambda r: (False, True, False)
    P["tf_siempre"] = lambda r: (True, False, True)
    P["tf_siempre_y_def"] = lambda r: (True, True, True)
    for k in (0, 1, 2):
        # compuerta barata: digital con <= k reglas horizontales -> TableFormer; digital con rejilla -> defecto;
        # escaneo/foto -> TableFormer (cuesta menos que SLANeXt)
        P[f"gate{k}_esc_tf"] = (lambda k: lambda r: ((corre_tf(r, k)), not corre_tf(r, k), corre_tf(r, k)))(k)
        # igual pero en escaneo/foto elige por ajuste (corre los dos)
        P[f"gate{k}_esc_aj"] = (lambda k, ok: lambda r: (
            (False, True, False) if (es_digital(r) and r["reglas_h"]["total"] > k)
            else ((True, False, True) if es_digital(r) else (ok(r), True, True))))(k, _ok(None, 0.03))
    A = PESOS_PRUEBAS["A"]
    for th in (0.8, 0.9, 0.95):
        for m in (0.0, 0.03):
            for esc in ("def", "lazy", "aj"):
                def f(r, th=th, m=m, esc=esc):
                    ok = _ok(A, m)
                    sd, st = seleccion.puntaje(r["def"]["rasgos"], A), seleccion.puntaje(r["tf"]["rasgos"], A)
                    if es_digital(r):                      # defecto primero (barato); TableFormer solo si el defecto ajusta mal
                        return (ok(r), True, True) if sd < th else (False, True, False)
                    if esc == "def":
                        return (False, True, False)
                    if esc == "lazy":                      # en escaneo TableFormer es el barato: primero él
                        return (True, False, True) if st >= th else (ok(r), True, True)
                    return (ok(r), True, True)
                P[f"L{th}_m{m}_esc_{esc}"] = f
    for tol in (0.0, 0.03, 0.06):
        for um in (0.8, 0.9):
            def f(r, tol=tol, um=um, ok=_ok(A, 0.0)):
                sd, st = seleccion.puntaje(r["def"]["rasgos"], A), seleccion.puntaje(r["tf"]["rasgos"], A)
                if es_digital(r):
                    if r["reglas_h"]["total"] <= 1 or sd < 0.7:
                        return (ok(r) and not _veto(r, tol), True, True)
                    return (False, True, False)
                if st >= um and not _veto(r, tol):
                    return (True, False, True)
                return (ok(r) and not _veto(r, tol), True, True)
            P[f"V{tol}_u{um}"] = f

            def w(r, tol=tol, um=um, ok=_ok(A, 0.0)):       # lo que se puede aplicar en línea: en el atajo perezoso, huecos absolutos
                sd, st = seleccion.puntaje(r["def"]["rasgos"], A), seleccion.puntaje(r["tf"]["rasgos"], A)
                if es_digital(r):
                    if r["reglas_h"]["total"] <= 1 or sd < 0.7:
                        return (ok(r) and not _veto(r, tol), True, True)
                    return (False, True, False)
                if st >= um and r["tf"]["rasgos"]["huecos"] <= tol:
                    return (True, False, True)
                return (ok(r) and not _veto(r, tol), True, True)
            P[f"W{tol}_u{um}"] = w
    for k in (1, 2):
        for th in (0.7, 0.8, 0.9):
            for esc in ("def", "lazy"):
                def f(r, k=k, th=th, esc=esc, ok=_ok(A, 0.0)):
                    sd, st = seleccion.puntaje(r["def"]["rasgos"], A), seleccion.puntaje(r["tf"]["rasgos"], A)
                    if es_digital(r):                      # defecto primero; TF si pocas reglas o si el defecto ajusta mal
                        return (ok(r), True, True) if (r["reglas_h"]["total"] <= k or sd < th) else (False, True, False)
                    if esc == "def":
                        return (False, True, False)
                    return (True, False, True) if st >= 0.8 else (ok(r), True, True)
                P[f"GL{k}_{th}_esc_{esc}"] = f
    for k in (1, 2):
        for m in (0.0,):
            okd = _ok(A, m)
            for esc in ("def", "tf", "aj"):
                def f(r, k=k, okd=okd, esc=esc, ok_esc=_ok(A, 0.03)):
                    if es_digital(r):
                        if r["reglas_h"]["total"] <= k:
                            return (okd(r), True, True)
                        return (False, True, False)
                    return {"def": (False, True, False), "tf": (True, False, True), "aj": (ok_esc(r), True, True)}[esc]
                P[f"G{k}_dig_aj{m}_esc_{esc}"] = f
    for nom, w in PESOS_PRUEBAS.items():
        for m in (0.0, 0.03, 0.06):
            ok = _ok(w, m)
            P[f"aj{nom}_m{m}"] = (lambda ok: lambda r: (ok(r), True, True))(ok)
            P[f"h4_{nom}_m{m}"] = (lambda ok: lambda r: ((corre_tf(r) and ok(r)), True, corre_tf(r)))(ok)
    return P


def costo(r: dict, uso: bool, cd: bool, ct: bool) -> tuple[float, float]:
    """(s de la tabla, s de la página-recorte) con los tiempos medidos de esa tabla (con carga)."""
    d, t = r["def"], r["tf"]
    tabla = (d["t_struct"] if cd else 0) + (t["t_struct"] if ct else 0) + (t if uso else d)["t_cons"]
    return tabla, tabla + r["t_ocr"]


def evaluar(filas, nombre, f, metrica="teds"):
    return np.asarray([(r["tf"] if f(r)[0] else r["def"])[metrica] for r in filas], float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--ic-banco", action="store_true")
    ap.add_argument("--politica", nargs="*")
    a = ap.parse_args()
    filas = [x for j in a.jsonl for x in cargar(j)]
    P = politicas()
    nombres = a.politica or list(P)
    print(f"n={len(filas)}", {b: sum(r['banco'] == b for r in filas) for b in BANCOS})
    d = {m: evaluar(filas, "defecto", P["defecto"], m) for m in ("teds", "teds_struct")}
    t = {m: evaluar(filas, "tf", P["tf_siempre"], m) for m in ("teds", "teds_struct")}
    orac = np.maximum(d["teds"], t["teds"])
    print(f"defecto {d['teds'].mean():.3f}  tf_siempre {t['teds'].mean():.3f}  oraculo {orac.mean():.3f}")
    c0 = np.asarray([costo(r, *P["defecto"](r)) for r in filas])
    for nom in nombres:
        f = P[nom]
        sel = [f(r) for r in filas]
        elegido = np.asarray([x[0] for x in sel])
        v = np.asarray([(r["tf"] if x[0] else r["def"])["teds"] for r, x in zip(filas, sel)])
        c = np.asarray([costo(r, *x) for r, x in zip(filas, sel)])
        print(f"{nom:16s} TF={elegido.mean():.2f} TEDS={v.mean():.3f} vsdef {fmt(*ic(v - d['teds']))} vstf {fmt(*ic(v - t['teds']))}"
              f" costo tabla {c[:, 0].sum() / c0[:, 0].sum():.2f}x pag {c[:, 1].sum() / c0[:, 1].sum():.2f}x")
        por_banco = []
        for b in BANCOS:
            mk = np.asarray([r["banco"] == b for r in filas])
            if mk.sum():
                por_banco.append(f"{b[:6]}:{fmt(*ic((v - d['teds'])[mk])) if a.ic_banco else format((v - d['teds'])[mk].mean(), '+.3f')}/{elegido[mk].mean():.2f}/{c[mk, 1].sum() / c0[mk, 1].sum():.2f}x")
        print("      dif/fracTF/pag:", " ".join(por_banco))


if __name__ == "__main__":
    main()
