r"""Costo relativo de LEGERE_SOMBRA_DURA=1 frente a 0 en paginas SIN sombra (intercalado ABAB, mediana por pagina; «con carga»: no es cifra
publicable). Uso: costo_pipeline.py banco.json [--n 10] [--rondas 3]   (banco con conds limpia/leve; LEGERE_MODELOS fijado)"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
ap = argparse.ArgumentParser(); ap.add_argument("banco"); ap.add_argument("--n", type=int, default=10); ap.add_argument("--rondas", type=int, default=3)
a = ap.parse_args()
os.environ["LEGERE_ARENA"] = "0"
from legereocr import Legere
from legereocr.pre import recetas
L = Legere(perfil="auto", modelos_dir=os.environ["LEGERE_MODELOS"])
items = [i for i in json.loads(Path(a.banco).read_text(encoding="utf-8")) if i["cond"] in ("limpia", "leve")][: a.n]
L.analizar(items[0]["img"])                                    # calentamiento
t = {"0": [], "1": []}
for _ in range(a.rondas):
    for it in items:
        for m in ("0", "1") if _ % 2 == 0 else ("1", "0"):
            os.environ["LEGERE_SOMBRA_DURA"] = m
            t0 = time.perf_counter(); L.analizar(it["img"]); t["0" if m == "0" else "1"].append(time.perf_counter() - t0)
m0, m1 = np.median(t["0"]), np.median(t["1"])
print(f"paginas {len(items)} x {a.rondas}: modo0 {m0:.3f} s  modo1 {m1:.3f} s  razon {m1/m0:.3f}  (media {np.mean(t['1'])/np.mean(t['0']):.3f})")
