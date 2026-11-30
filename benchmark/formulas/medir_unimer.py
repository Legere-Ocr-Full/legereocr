r"""Calidad de reconocimiento sobre una muestra de UniMER-Test (Apache-2.0, ``wanderkid/UniMER_Dataset``).

El zip (146 MB) vive en la carpeta local de datos (``<descargas>\formulas_unimer_test``). Aquí se extrae una muestra determinista (primeras N imágenes por orden de nombre) con ``zipfile``,
aceptando solo ``.png`` y los ``.txt`` de etiquetas, y rechazando rutas que salgan de la carpeta destino.
La imagen ``NNNNNNN.png`` corresponde a la línea NNNNNNN (0-based) de ``<subconjunto>.txt``.
Subconjuntos: spe (expresiones simples impresas), cpe (complejas), sce (de pantalla/escaneo), hwe (manuscritas).

    .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\medir_unimer.py --zip RUTA.zip --extraer CARPETA \
        --modelo modelos\formulas --salida r.json --por-subconjunto 40
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import metricas  # noqa: E402

SUBCONJUNTOS = ("spe", "cpe", "sce", "hwe")


def extraer_muestra(zip_ruta: Path, destino: Path, n: int) -> dict[str, list[tuple[Path, str]]]:
    destino.mkdir(parents=True, exist_ok=True)
    raiz = destino.resolve()
    salida: dict[str, list[tuple[Path, str]]] = {}
    with zipfile.ZipFile(zip_ruta) as z:
        nombres = z.namelist()
        for sub in SUBCONJUNTOS:
            etiquetas = z.read(f"UniMER-Test/{sub}.txt").decode("utf-8").split("\n")
            imgs = sorted(x for x in nombres if x.startswith(f"UniMER-Test/{sub}/") and x.endswith(".png"))
            if n:
                # muestra espaciada y determinista, no las primeras (que pueden venir agrupadas)
                paso = max(1, len(imgs) // n)
                imgs = imgs[::paso][:n]
            filas = []
            for nombre in imgs:
                meta = (destino / nombre).resolve()
                if raiz not in meta.parents:
                    raise ValueError(f"ruta fuera de la carpeta destino: {nombre}")
                meta.parent.mkdir(parents=True, exist_ok=True)
                meta.write_bytes(z.read(nombre))
                indice = int(Path(nombre).stem)
                filas.append((meta, etiquetas[indice]))
            salida[sub] = filas
    return salida


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--extraer", required=True)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--por-subconjunto", type=int, default=40)
    ap.add_argument("--modo", default="estirar", choices=["relleno", "estirar"])
    ap.add_argument("--hilos", type=int, default=4)
    a = ap.parse_args()

    from legereocr.formulas.reconocedor import ReconocedorFormulas

    muestra = extraer_muestra(Path(a.zip), Path(a.extraer), a.por_subconjunto)
    rec = ReconocedorFormulas(a.modelo, hilos=a.hilos)
    todas, por_sub = [], {}
    for sub, filas in muestra.items():
        acum = []
        for ruta, gt in filas:
            img = cv2.imdecode(np.fromfile(str(ruta), np.uint8), 1)
            t = time.perf_counter()
            latex, conf = rec.reconocer(img, a.modo)
            dt = time.perf_counter() - t
            g, p = metricas.normalizar(gt), metricas.normalizar(latex)
            acum.append({"sub": sub, "archivo": ruta.name, "seg": round(dt, 3), "conf": round(conf, 3),
                         "ed": round(metricas.ed_normalizada(p, g), 4), "bleu": round(metricas.bleu4(p, g), 4),
                         "exacto": p == g})
        por_sub[sub] = metricas.resumir(acum)
        todas += acum
    res = {"modelo": a.modelo, "modo": a.modo, "global": metricas.resumir(todas), "por_subconjunto": por_sub}
    Path(a.salida).write_text(json.dumps({"resumen": res, "filas": todas}, indent=1, ensure_ascii=False),
                              encoding="utf8")
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
