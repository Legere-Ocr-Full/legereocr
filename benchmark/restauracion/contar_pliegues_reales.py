r"""Cuenta, SOLO como cifras, páginas del corpus real (solo lectura) con líneas de polígono no recto.

Corre el mapa de DBNet y ``lineas_curvas.analizar_poligonos`` sobre cada página (render del PDF o imagen) y
reporta conteos agregados: páginas, páginas con >= N líneas no rectas y la distribución del ``desvio``.
No imprime ni guarda nombres, rutas ni texto. Uso:
  .venv\Scripts\python.exe -I benchmark\restauracion\contar_pliegues_reales.py --raiz <corpus-real-a> --salida r.json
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
os.environ.setdefault("LEGERE_ARENA", "0")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--max-paginas", type=int, default=60)
    ap.add_argument("--limite", type=int, default=1600)
    a = ap.parse_args()
    from legereocr import Legere
    from legereocr.ingesta.imagenes import leer_imagen
    from legereocr.ingesta.pdf import iterar_paginas_pdf
    from legereocr.motores import lineas_curvas as LC
    leg = Legere(perfil="auto", modelos_dir=RAIZ / "modelos")
    det = leg._asegurar_motores()[0]
    umbral = LC.UMBRAL_DESVIO
    pags = []
    for f in sorted(a.raiz.rglob("*")):
        if not f.is_file():
            continue
        suf = f.suffix.lower()
        if suf == ".pdf":
            try:
                it = ((p.texto_nativo is not None, p.cargar_imagen()) for p in iterar_paginas_pdf(f))
            except Exception:
                continue
        elif suf in (".jpg", ".jpeg", ".png"):
            it = iter([(False, leer_imagen(f))])
        else:
            continue
        n = 0
        try:
            for nativa, img in it:
                n += 1
                if n > a.max_paginas:
                    break
                try:
                    m, rx, ry = LC.mapa_probabilidad(det, img, a.limite)
                    ps = LC.analizar_poligonos(m, rx, ry)
                except Exception:
                    continue
                d = np.array([p.desvio for p in ps]) if ps else np.zeros(0)
                pags.append({"nativa": bool(nativa), "lineas": len(ps), "no_rectas": int((d > umbral).sum()),
                             "dmax": float(d.max()) if len(d) else 0.0})
        except Exception:
            continue
        print(len(pags), flush=True)
    res = {"umbral": umbral, "paginas": len(pags), "paginas_escaneadas": sum(not p["nativa"] for p in pags)}
    for nombre, filtro in (("todas", lambda p: True), ("escaneadas", lambda p: not p["nativa"])):
        sub = [p for p in pags if filtro(p)]
        res[nombre] = {"n": len(sub), "lineas": sum(p["lineas"] for p in sub),
                       "lineas_no_rectas": sum(p["no_rectas"] for p in sub),
                       **{f"paginas_con_>={k}": sum(p["no_rectas"] >= k for p in sub) for k in (1, 3, 5)},
                       "dmax_p50_p90_max": [round(float(np.percentile([p["dmax"] for p in sub], q)), 3) if sub else None
                                            for q in (50, 90, 100)]}
    a.salida.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
