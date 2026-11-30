"""Puntúa un modelo de gráfico->tabla (salida cruda id -> {texto, segundos}) contra F2, pareado, y el híbrido H3.

    python -I benchmark/graficos/f3_medir.py --banco CARPETA --filas f2.json --modelo salida.json [--json sal.json]

``--filas`` es el JSON de ``medir_f2.py --json`` o ``real_chartqa.py medir --json`` (filas con ``f2`` y, si hay,
``oraculo``). El texto del modelo se parsea como tabla markdown (``<0x0A>`` = salto de línea, el de DePlot).
Híbrido H3: F2 donde emite algún valor NO dudoso (``G1``) o además algún valor IMPRESO (``G2``); el modelo en el resto.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import medir as M  # noqa: E402
import puntuar as P  # noqa: E402


def cortes(filas, nombre):
    r = P.agregar([f["m"] for f in filas])
    _, lo, hi = P.ic95([f["m"]["rms_f1"] for f in filas])
    return {"n": r["n"], "rms_f1": round(r["rms_f1"], 3), "ic": [round(lo, 3), round(hi, 3)],
            "inventado": round(r["pct_inventado"], 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--filas", required=True)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    banco = {e["id"]: e for e in json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))}
    f2 = {f["id"]: f for f in json.loads(Path(a.filas).read_text(encoding="utf8"))["filas"]}
    mod = json.loads(Path(a.modelo).read_text(encoding="utf8"))
    filas = []
    for i, m in mod.items():
        if i not in f2 or i not in banco:
            continue
        ver = [tuple(c) for c in banco[i]["tabla"]]
        pt = [tuple(c) for c in M.parsear_markdown(m["texto"].replace("<0x0A>", "\n"))]
        fa = f2[i]
        fila = {"id": i, "tipo": banco[i]["tipo"], "m": P.puntuar_grafico(pt, ver), "f2": fa["f2"],
                "seg_m": m["segundos"], "seg_f2": fa["seg"], "n_ok": fa.get("n_ok", 0),
                "impreso": "impreso" in fa.get("origenes_ok", [])}
        if "oraculo" in fa:
            fila["orac"] = fa["oraculo"]
        filas.append(fila)
    out = {}
    if not filas:
        print("sin filas")
        return

    def linea(nombre, sel):
        if not sel:
            return
        d = {"modelo": cortes(sel, "m"), "f2": None}
        r = P.agregar([f["f2"] for f in sel])
        _, lo, hi = P.ic95([f["f2"]["rms_f1"] for f in sel])
        d["f2"] = {"rms_f1": round(r["rms_f1"], 3), "ic": [round(lo, 3), round(hi, 3)],
                   "inventado": round(r["pct_inventado"], 1)}
        dm, dlo, dhi = P.ic95_dif([f["m"]["rms_f1"] for f in sel], [f["f2"]["rms_f1"] for f in sel])
        d["modelo_menos_f2"] = [round(dm, 3), round(dlo, 3), round(dhi, 3)]
        d["seg_modelo_mediana"] = round(float(np.median([f["seg_m"] for f in sel])), 1)
        if all("orac" in f for f in sel):
            d["oraculo"] = round(P.agregar([f["orac"] for f in sel])["rms_f1"], 3)
        out[nombre] = d
        print(f"{nombre:16s} n={len(sel):3d} modelo {d['modelo']['rms_f1']:.3f} {d['modelo']['ic']} inv {d['modelo']['inventado']}% | "
              f"F2 {d['f2']['rms_f1']:.3f} inv {d['f2']['inventado']}% | dif {d['modelo_menos_f2']} | "
              f"{d['seg_modelo_mediana']} s/gráfico" + (f" | orac {d['oraculo']}" if "oraculo" in d else ""))

    todas = filas
    filas = [f for f in todas if f["tipo"] != "lineas"]       # alcance de F2: las líneas quedan fuera
    linea("alcance F2", filas)
    linea("lineas (fuera F2)", [f for f in todas if f["tipo"] == "lineas"])
    for t in sorted({f["tipo"] for f in filas}):
        linea(t, [f for f in filas if f["tipo"] == t])
    # H3: híbrido
    for nom, gate in (("G1 (F2 emite algo)", lambda f: f["n_ok"] > 0),
                      ("G2 (F2 emite impreso)", lambda f: f["n_ok"] > 0 and f["impreso"])):
        hib = [(f["f2"] if gate(f) else f["m"]) for f in filas]
        usa = [not gate(f) for f in filas]
        h = [x["rms_f1"] for x in hib]
        base = [f["f2"]["rms_f1"] for f in filas]
        dm, dlo, dhi = P.ic95_dif(h, base)
        dmm, dmlo, dmhi = P.ic95_dif(h, [f["m"]["rms_f1"] for f in filas])
        seg = float(np.mean([f["seg_f2"] + (f["seg_m"] if u else 0) for f, u in zip(filas, usa)]))
        r = P.agregar(hib)
        out["H3 " + nom] = {"rms_f1": round(r["rms_f1"], 3), "inventado": round(r["pct_inventado"], 1),
                            "frac_modelo": round(float(np.mean(usa)), 3), "seg_medio": round(seg, 2),
                            "menos_f2": [round(dm, 3), round(dlo, 3), round(dhi, 3)],
                            "menos_modelo": [round(dmm, 3), round(dmlo, 3), round(dmhi, 3)]}
        print("H3", nom, out["H3 " + nom])
    if a.json:
        Path(a.json).write_text(json.dumps({"resumen": out, "filas": filas}, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
