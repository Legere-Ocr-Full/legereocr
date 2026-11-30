r"""Paginas reales (solo lectura), perfil maximo: fraccion escalada y costo INTERCALADO sin vs texto. SOLO conteos y tiempos.

Uso: escalada_maximo_reales.py RAIZ_CORPUS SALIDA.json [--n 60] [--semilla 40500]     Env: LEGERE_MODELOS.
Dos instancias de Legere en el mismo proceso (LEGERE_ESCALAR=0 y =1/texto), orden alternado por pagina, calentadas.
No guarda texto, nombres ni rutas. Los tiempos son «con carga» (la máquina es compartida): vale el cociente.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
_CONS = {k: os.environ[k] for k in ("LEGERE_MODELOS",) if k in os.environ}
for k in [k for k in os.environ if k.startswith("LEGERE_")]:
    del os.environ[k]
os.environ.update(_CONS)
os.environ["LEGERE_ARENA"] = "0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raiz", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--semilla", type=int, default=40500)
    a = ap.parse_args()
    import pypdfium2 as pdfium
    from legereocr import Legere
    rng = np.random.default_rng(a.semilla)
    archivos = [f for f in sorted(a.raiz.rglob("*")) if f.is_file() and f.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png")]
    os.environ["LEGERE_ESCALAR"] = "0"
    A = Legere(perfil="maximo")
    os.environ["LEGERE_ESCALAR"] = "1"
    os.environ["LEGERE_ESCALAR_ELECCION"] = "texto"
    B = Legere(perfil="maximo")
    filas = []
    intentos = 0
    while len(filas) < a.n and intentos < a.n * 4:
        intentos += 1
        f = archivos[int(rng.integers(len(archivos)))]
        sl = slice(0, 1)
        if f.suffix.lower() == ".pdf":
            try:
                k = int(rng.integers(len(pdfium.PdfDocument(str(f)))))
            except Exception:
                continue
            sl = slice(k, k + 1)
        orden = (A, B) if len(filas) % 2 == 0 else (B, A)
        t, diag = {}, {}
        try:
            for L in orden:
                t0 = time.perf_counter()
                pg = L.analizar(f, paginas=sl).paginas[0]
                clave = "A" if L is A else "B"
                t[clave] = (time.perf_counter() - t0) * 1000
                diag[clave] = pg.diagnostico
        except Exception:
            continue
        d = diag["B"]
        filas.append({"ms_sin": t["A"], "ms_texto": t["B"], "esc": bool(d.get("escalada_intentada")),
                      "gano": bool(d.get("escalada_gano")), "pcb": float(d.get("prop_conf_baja") or 0)})
        a.salida.write_text(json.dumps(filas), encoding="utf-8")
        if len(filas) <= 2:      # las dos primeras son calentamiento (carga perezosa de det_server)
            continue
    util = filas[2:]
    ts, tt = sum(x["ms_sin"] for x in util), sum(x["ms_texto"] for x in util)
    esc = [x for x in util if x["esc"]]
    res = {"paginas": len(util), "escaladas": len(esc), "ganadas": sum(x["gano"] for x in esc),
           "pcb_mayor_0.07": sum(x["pcb"] > 0.07 for x in util), "cociente_texto_sin": round(tt / ts, 3),
           "ms_pag_sin": round(ts / len(util)),
           "costo_pag_escalada_x": round(float(np.mean([x["ms_texto"] / x["ms_sin"] for x in esc])), 2) if esc else None,
           "pcb_cuantiles_50_90_99": [round(float(v), 3) for v in np.percentile([x["pcb"] for x in util], [50, 90, 99])]}
    a.salida.write_text(json.dumps({"filas_n": len(filas), **res, "filas": filas}), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    main()
