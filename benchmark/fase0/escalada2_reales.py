r"""Paginas reales (solo lectura), perfil maximo: costo INTERCALADO de sin / escalada de pagina / escalada por regiones.
SOLO conteos, tiempos y rasgos numericos; no guarda texto, nombres ni rutas.

Uso: escalada2_reales.py RAIZ_CORPUS SALIDA.json [--n 60] [--semilla 40500]     Env: LEGERE_MODELOS, LEGERE_ESCALAR_REG_*.
Dos instancias de Legere (sin escalada / con escalada y umbral 0) y, en la segunda, el modo se cambia por pagina con
LEGERE_ESCALAR_MODO (pagina | regiones): UN solo det_server cargado. Orden rotado por pagina. Misma seleccion de
paginas que escalada_maximo_reales.py con la misma semilla. Los tiempos son «con carga»: valen los cocientes.
Por pagina: ms de cada modo, pcb de la base, rasgos de la base (n lineas, altura mediana, solapadas) y diagnostico de
regiones. El umbral/compuerta se simula despues con estos rasgos.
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
_CONS = {k: os.environ[k] for k in os.environ if k in ("LEGERE_MODELOS", "LEGERE_NIVEL2_TIEMPO_MAX_S") or k.startswith("LEGERE_ESCALAR_REG_")}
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
    from legereocr import escalada_regiones as er
    from legereocr.post import lineas_confiables
    rng = np.random.default_rng(a.semilla)
    archivos = [f for f in sorted(a.raiz.rglob("*")) if f.is_file() and f.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png")]
    os.environ["LEGERE_ESCALAR"] = "0"
    S = Legere(perfil="maximo")
    os.environ["LEGERE_ESCALAR"] = "1"
    os.environ["LEGERE_ESCALAR_UMBRAL"] = "0"
    os.environ["LEGERE_ESCALAR_ELECCION"] = "texto"
    X = Legere(perfil="maximo")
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
        pasos = [("sin", S), ("pagina", X), ("regiones", X)]
        rot = len(filas) % 3
        pasos = pasos[rot:] + pasos[:rot]
        fila: dict = {}
        try:
            for nombre, L in pasos:
                if nombre != "sin":
                    os.environ["LEGERE_ESCALAR_MODO"] = nombre
                t0 = time.perf_counter()
                pg = L.analizar(f, paginas=sl).paginas[0]
                ms = (time.perf_counter() - t0) * 1000
                d = pg.diagnostico
                conf = lineas_confiables(pg)
                reg = {"ms": ms, "car": sum(len(l.texto) for l in conf), "pcb": float(d.get("prop_conf_baja") or 0),
                       "esc": bool(d.get("escalada_intentada")), "gano": bool(d.get("escalada_gano")),
                       "ms_esc": (d.get("tiempos_ms") or {}).get("escalada")}
                if nombre == "regiones":
                    reg.update(area=d.get("escalada_regiones_area"), n_reg=d.get("escalada_regiones_n"),
                               reg_gan=d.get("escalada_regiones_ganadas"), sol=d.get("escalada_solapadas"),
                               nlin=d.get("escalada_lineas"), tinta=d.get("escalada_tinta_sin_caja"),
                               tinta_txt=d.get("escalada_tinta_texto"))
                if nombre == "sin":
                    cs = [tuple(l.caja) for l in pg.lineas]
                    reg.update(hm=er.altura_mediana(cs), alto=pg.alto, ancho=pg.ancho, nlin=len(cs),
                               sol=len(er.lineas_solapadas(cs)))
                fila[nombre] = reg
        except Exception:
            continue
        filas.append(fila)
        a.salida.write_text(json.dumps(filas), encoding="utf-8")
    a.salida.write_text(json.dumps(filas), encoding="utf-8")
    print("listo", len(filas))


if __name__ == "__main__":
    main()
