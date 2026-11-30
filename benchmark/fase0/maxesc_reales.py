r"""Paginas reales (solo lectura), perfil maximo: costo de la candidata a defecto (regiones + solape) contra sin escalada.
SOLO conteos, tiempos y hashes; no guarda texto, nombres ni rutas.

Uso: maxesc_reales.py RAIZ_CORPUS SALIDA.json [--n 60] [--semilla 40500] [--solo sin|cand|cand1280]
Sin --solo: UNA instancia sin escalada y UNA con la candidata; los pasos "sin", "cand" y "cand1280" (cand con
LEGERE_ESCALAR_LADO=1280, que se lee en cada pagina) se intercalan con orden rotado por pagina. Los tiempos son «con
carga»: valen los cocientes. Con --solo se corre UNA sola configuracion sobre las mismas paginas (misma semilla) para
medir el pico de RAM con con_tope.py (aparte, un proceso por configuracion).
Por pagina: ms, caracteres confiables, hash del texto, si escalo y si gano.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
_CONS = {k: os.environ[k] for k in os.environ if k in ("LEGERE_MODELOS", "LEGERE_NIVEL2_TIEMPO_MAX_S")}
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
    ap.add_argument("--solo", choices=("sin", "cand", "cand1280"), default=None)
    a = ap.parse_args()
    import pypdfium2 as pdfium
    import legereocr
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    print("legereocr:", legereocr.__file__, flush=True)
    rng = np.random.default_rng(a.semilla)
    archivos = [f for f in sorted(a.raiz.rglob("*")) if f.is_file() and f.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png")]
    S = X = None
    if a.solo in (None, "sin"):
        os.environ["LEGERE_ESCALAR"] = "0"
        S = Legere(perfil="maximo")
    if a.solo != "sin":
        os.environ["LEGERE_ESCALAR"] = "1"
        os.environ["LEGERE_ESCALAR_MODO"] = "regiones"
        os.environ["LEGERE_ESCALAR_COMPUERTA"] = "solape"
        X = Legere(perfil="maximo")
    filas, intentos = [], 0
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
        if a.solo:
            pasos = [(a.solo, S if a.solo == "sin" else X)]
        else:
            pasos = [("sin", S), ("cand", X), ("cand1280", X)]
            rot = len(filas) % 3
            pasos = pasos[rot:] + pasos[:rot]
        fila: dict = {}
        try:
            for nombre, L in pasos:
                if nombre == "cand1280":
                    os.environ["LEGERE_ESCALAR_LADO"] = "1280"
                else:
                    os.environ.pop("LEGERE_ESCALAR_LADO", None)
                t0 = time.perf_counter()
                pg = L.analizar(f, paginas=sl).paginas[0]
                ms = (time.perf_counter() - t0) * 1000
                d = pg.diagnostico
                t = "\n".join(l.texto for l in lineas_confiables(pg) if l.texto)
                fila[nombre] = {"ms": ms, "car": len(t), "h": hashlib.sha1(t.encode("utf-8")).hexdigest()[:12],
                                "esc": bool(d.get("escalada_intentada")), "gano": bool(d.get("escalada_gano")),
                                "ms_esc": (d.get("tiempos_ms") or {}).get("escalada"),
                                "nativa": d.get("origen_texto") if "origen_texto" in d else None}
        except Exception:
            continue
        filas.append(fila)
        a.salida.write_text(json.dumps(filas), encoding="utf-8")
    a.salida.write_text(json.dumps(filas), encoding="utf-8")
    print("listo", len(filas))


if __name__ == "__main__":
    main()
