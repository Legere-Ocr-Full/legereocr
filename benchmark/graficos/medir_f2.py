"""Mide el lector clásico F2 (``legereocr.graficos``) en el banco sintético: tipo y ejes LEÍDOS (no oráculo).

    python benchmark/graficos/medir_f2.py --banco benchmark/graficos/banco --ocr benchmark/graficos/cache/ocr.json \
        [--json salida.json] [--sin-oraculo]

Filas por gráfico: ``f2`` (solo valores no dudosos: lo que el usuario recibe), ``f2_todo`` (con dudosos) y
``oraculo`` (tubería con tipo, ejes y colores dados por la verdad, el techo de F0). Cortes: todos, barras y
sectores (el alcance del lector clásico y su compuerta), y por tipo. IC95 por bootstrap sobre los gráficos.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))
import clasica  # noqa: E402
import puntuar as P  # noqa: E402

from legereocr.graficos import leer_grafico  # noqa: E402

ALCANCE = ("barras", "barras_h", "agrupadas", "apiladas", "sectores")


def escalar(oc: dict, img) -> list[dict]:
    """Las líneas del OCR están en la imagen CORREGIDA (que Legere puede ampliar): llevarlas a la imagen leída."""
    f = img.shape[1] / float(oc["ancho"])
    return [{"texto": ln["texto"], "caja": [c * f for c in ln["caja"]],
             "palabras": [{"texto": w["texto"], "caja": [c * f for c in w["caja"]]} for w in ln.get("palabras", [])]}
            for ln in oc["lineas"]]


def correr(banco_dir: Path, ocr_ruta: Path, oraculo: bool = True) -> list[dict]:
    banco = json.loads((banco_dir / "verdad.json").read_text(encoding="utf8"))
    ocr = json.loads(ocr_ruta.read_text(encoding="utf8"))
    filas = []
    for e in banco:
        ver = [tuple(c) for c in e["tabla"]]
        img = cv2.imdecode(np.fromfile(str(banco_dir / e["archivo"]), np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        g = leer_grafico(img, escalar(ocr[e["id"]], img))
        seg = time.perf_counter() - t0
        fila = {"id": e["id"], "tipo": e["tipo"], "deg": e["degradacion"], "imprime": e["imprime_valores"],
                "tipo_leido": g.tipo, "modo": g.modo, "escala": g.escala, "seg": seg, "avisos": g.avisos,
                "origenes_ok": sorted({v.origen for v in g.valores if not v.dudoso}), "n_ok": len(g.tabla()), "n_todo": len(g.tabla(True)), "conf": g.confianza, "pred": g.tabla(True), "dudoso": [v.dudoso for v in g.valores]}
        fila["f2"] = P.puntuar_grafico([tuple(c) for c in g.tabla()], ver)
        fila["f2_todo"] = P.puntuar_grafico([tuple(c) for c in g.tabla(True)], ver)
        if oraculo:
            fila["oraculo"] = P.puntuar_grafico([tuple(c) for c in clasica.leer(img, e)], ver)
        filas.append(fila)
    return filas


def resumen(filas: list[dict], metodo: str, filtro=lambda f: True) -> dict | None:
    fs = [f for f in filas if filtro(f) and metodo in f]
    if not fs:
        return None
    r = P.agregar([f[metodo] for f in fs])
    m, lo, hi = P.ic95([f[metodo]["rms_f1"] for f in fs])
    r["rms_ic"] = (round(lo, 3), round(hi, 3))
    return r


def informe(filas: list[dict]) -> dict:
    cortes = {"todos": lambda f: True, "alcance F2": lambda f: f["tipo"] in ALCANCE}
    for t in sorted({f["tipo"] for f in filas}):
        cortes[t] = (lambda t: lambda f: f["tipo"] == t)(t)
    out = {}
    for nombre, filtro in cortes.items():
        out[nombre] = {}
        for met in ("f2", "f2_todo", "oraculo"):
            r = resumen(filas, met, filtro)
            if r:
                out[nombre][met] = r
                print(f"{nombre:11s} {met:8s} n={r['n']:3d} RMS-F1={r['rms_f1']:.3f} IC95={r['rms_ic']} "
                      f"ok90={r['pct_ok90']:.1f}% inventado={r['pct_inventado']:.1f}%")
    sel = [f for f in filas if f["tipo"] in ALCANCE]
    segs = [f["seg"] for f in sel]
    out["segundos"] = {"mediana": float(np.median(segs)), "p95": float(np.percentile(segs, 95))}
    print(f"tiempo por gráfico (con carga): mediana {out['segundos']['mediana']:.3f} s, p95 {out['segundos']['p95']:.3f} s")
    tipo_ok = sum((f["tipo_leido"].startswith("barras") and f["tipo"] in ("barras", "barras_h", "agrupadas", "apiladas"))
                  or (f["tipo_leido"] == "sectores" and f["tipo"] == "sectores") for f in sel)
    print(f"tipo leído correcto (familia): {tipo_ok}/{len(sel)}")
    out["tipo_ok"] = [tipo_ok, len(sel)]
    if sel and "oraculo" in sel[0]:
        m, lo, hi = P.ic95_dif([f["f2"]["rms_f1"] for f in sel], [f["oraculo"]["rms_f1"] for f in sel])
        print(f"pareado alcance: f2 - oráculo = {m:+.3f} IC95 [{lo:+.3f}, {hi:+.3f}]")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", default=str(AQUI / "banco"))
    ap.add_argument("--ocr", default=str(AQUI / "cache" / "ocr.json"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--sin-oraculo", action="store_true")
    a = ap.parse_args()
    filas = correr(Path(a.banco), Path(a.ocr), not a.sin_oraculo)
    out = informe(filas)
    if a.json:
        Path(a.json).write_text(json.dumps({"resumen": out, "filas": filas}, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
