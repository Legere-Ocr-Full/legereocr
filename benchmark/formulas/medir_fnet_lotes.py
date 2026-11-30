r"""Identidad y costo relativo de FormulaNet por lotes (``reconocer_lote``) frente a una a una, INTERCALADOS.

Las imágenes se ordenan por área del recorte y se parten en bloques de ``--bloque``; en cada bloque se mide
``reconocer`` una a una y ``reconocer_lote`` (orden alternado entre bloques). Compara el LaTeX byte a byte y da la
razón de tiempos con IC95 (bootstrap sobre bloques). Reanudable (jsonl). Con carga de la máquina: «con carga».

  .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\medir_fnet_lotes.py --muestra m.json --modelo CARPETA \
      --salida r.jsonl [--por-sub 150] [--lote 8] [--bloque 16]
La muestra es la de ``paddle_unimer.py muestra`` ({subconjunto: [[ruta, etiqueta], ...]}).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def ic95(razones, n=4000, semilla=7):
    rng = np.random.default_rng(semilla)
    a = np.asarray(razones, float)
    return tuple(float(np.percentile([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)], q)) for q in (2.5, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--muestra", required=True)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--por-sub", type=int, default=150)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--bloque", type=int, default=16)
    ap.add_argument("--max-imagenes", type=int, default=0,
                    help="solo las N de menor área (las de mayor área son las más largas y las más lentas)")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--base-bucle", action="store_true",
                    help="la base («una a una») usa el grafo original con el Loop (LEGERE_FNET_BUCLE=1) y la variante el "
                         "grafo dividido con lotes dinámicos (H3)")
    a = ap.parse_args()
    from legereocr.formulas.formulanet import ReconocedorFormulaNet, _preparar
    import os
    base = r = None
    if a.base_bucle:
        os.environ["LEGERE_FNET_BUCLE"] = "1"
        base = ReconocedorFormulaNet(a.modelo, hilos=a.hilos)
        base._cargar()
        del os.environ["LEGERE_FNET_BUCLE"]
    r = ReconocedorFormulaNet(a.modelo, hilos=a.hilos)
    base = base or r
    m = json.loads(Path(a.muestra).read_text(encoding="utf-8"))
    imgs = []
    for sub, f in m.items():
        for ruta, _gt in f[:a.por_sub]:
            im = cv2.imdecode(np.fromfile(ruta, np.uint8), 1)
            r._cargar() if r._sesion is None else None
            p = _preparar(im, r._lado)
            imgs.append((p[1] if p else 0, sub, ruta, im))
    imgs.sort(key=lambda t: (t[0], t[2]))
    imgs = imgs[:a.max_imagenes] if a.max_imagenes else imgs
    salida = Path(a.salida)
    hechos = {json.loads(l)["bloque"] for l in salida.read_text().splitlines()} if salida.exists() else set()
    for b, ini in enumerate(range(0, len(imgs), a.bloque)):
        if b in hechos:
            continue
        ims = [t[3] for t in imgs[ini:ini + a.bloque]]
        orden = ("n1", "lote") if b % 2 == 0 else ("lote", "n1")
        t, res = {}, {}
        for v in orden:
            t0 = time.perf_counter()
            res[v] = [x[0] for x in ([base.reconocer(i) for i in ims] if v == "n1" else r.reconocer_lote(ims, a.lote))]
            t[v] = time.perf_counter() - t0
        with salida.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(bloque=b, n=len(ims), t_n1=t["n1"], t_lote=t["lote"],
                                     distintos=sum(x != y for x, y in zip(res["n1"], res["lote"]))), ensure_ascii=False) + "\n")
    f = [json.loads(l) for l in salida.read_text().splitlines()]
    rz = [x["t_lote"] / x["t_n1"] for x in f]
    tot = sum(x["t_lote"] for x in f) / sum(x["t_n1"] for x in f)
    print(f"imágenes {sum(x['n'] for x in f)} distintas {sum(x['distintos'] for x in f)} "
          f"razón total {tot:.3f} media por bloque {np.mean(rz):.3f} IC95 {ic95(rz)} (con carga)")


if __name__ == "__main__":
    main()
