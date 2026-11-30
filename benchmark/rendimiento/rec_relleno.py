"""¿Cuánto del cómputo del reconocedor es relleno (padding)? Modelo de costo por ancho de lienzo.

Detecta las líneas de unas páginas, arma los lotes EXACTAMENTE como ``Reconocedor._lotes`` y compara el ancho
de lienzo total procesado (suma de lote × ancho) con (a) el ancho útil de cada línea y (b) el ancho de su
propio bucket (lotes puros por bucket). Como el costo del rec es ~lineal en el ancho, la razón da la ganancia
teórica de empaquetar mejor. No modifica legereocr/.
"""
from __future__ import annotations
import tempfile
import os
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _comun as C
import numpy as np
C.salida_utf8()

def main():
    from legereocr import Legere, ingesta
    from legereocr.motores.reconocimiento import ancho_lote_bucket, recortar_caja
    ocr = Legere(perfil=sys.argv[1] if len(sys.argv) > 1 else "equilibrado")
    det, rec, _ = ocr._asegurar_motores()
    salida = {}
    for tipo in ("limpia_densa", "media", "fuerte", "escaneo_pdf", "tabla"):
        cruda = next(iter(ingesta.iterar_paginas(C.PAGINAS[tipo])))
        img = cruda.cargar_imagen()
        from legereocr.api import _limite_deteccion
        cajas = det.detectar(img, limite_lado=_limite_deteccion(ocr.perfil, int(cruda.dpi_efectivo or 0), *img.shape[:2]))
        recs = [recortar_caja(img, c) for c in cajas]
        ratios = [r.shape[1] / r.shape[0] for r in recs]
        lotes = rec._lotes(ratios)
        util = sum(min(1600, max(320, int(np.ceil(48 * max(r, 1.0))))) for r in ratios)
        propio = sum(ancho_lote_bucket(r) for r in ratios)
        real = sum(len(idx) * ancho for idx, ancho in lotes)
        # lotes puros por bucket (mismo bucket -> mismo lienzo), partidos en lotes de rec._lote
        from collections import defaultdict
        g = defaultdict(list)
        for i, r in enumerate(ratios):
            g[ancho_lote_bucket(r)].append(i)
        n_puros = sum(int(np.ceil(len(v) / rec._lote)) for v in g.values())
        salida[tipo] = {"lineas": len(ratios), "lotes_actuales": len(lotes), "lotes_puros_bucket": n_puros,
                        "ancho_util": util, "ancho_propio_bucket": propio, "ancho_procesado_actual": real,
                        "relleno_actual_pct": round(100 * (real - util) / real, 1),
                        "sobrecosto_vs_bucket_propio_pct": round(100 * (real - propio) / propio, 1),
                        "buckets_distintos": len(g), "ratio_max": round(max(ratios), 1)}
        print(tipo, salida[tipo], flush=True)
    json.dump(salida, open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(tempfile.gettempdir(), "rend", "relleno.json"), "w"), indent=1)
main()
