"""Tabla final: CER del ruido ``fuerte`` por idioma y tamaño de letra (antes / después / Paddle / techo), con IC95 pareado.

    python benchmark/idiomas/cjkruido_tabla.py ANTES.jsonl DESPUES.jsonl PADDLE.jsonl TECHO.jsonl
``ANTES``/``DESPUES``: filas de ``cjkruido_e0`` (variables ``antes``/``base``); ``TECHO``: ``cjkruido_techo`` (``crudo_x1``).
"""
import json, sys
from collections import defaultdict
import numpy as np


def cargar(ruta, var, cond):
    return {f["id"]: f["cer"] for f in map(json.loads, open(ruta, encoding="utf-8")) if f["var"] == var and f["cond"] == cond}


def ic(d, n=4000):
    rng = np.random.default_rng(1)
    d = np.asarray(d)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    a_r, d_r, p_r, t_r = sys.argv[1:5]
    antes, desp, pad = cargar(a_r, "antes", "fuerte"), cargar(d_r, "base", "fuerte"), cargar(p_r, "paddle", "fuerte")
    techo = cargar(t_r, "crudo_x1", "fuerte0")
    techo_med = cargar(t_r, "med3_x1", "fuerte0")
    print("| Idioma | Letra | n | Antes | Después | Dif. pareada [IC95] | Paddle | Techo del rec (cajas verdaderas, mediana) |")
    print("|---|---|---|---|---|---|---|---|")
    for iso in ("zh", "zh-tw", "ja", "todos"):
        for tam in ("22", "26", "30", "todas"):
            ids = [i for i in antes if (iso == "todos" or i.startswith(iso + "_")) and (tam == "todas" or f"_{tam}_" in i)]
            if not ids:
                continue
            ids0 = [i.replace("_fuerte_", "_fuerte0_") for i in ids]
            m, lo, hi = ic([desp[i] - antes[i] for i in ids])
            print(f"| {iso} | {tam} | {len(ids)} | {np.mean([antes[i] for i in ids]):.3f} | {np.mean([desp[i] for i in ids]):.3f} | "
                  f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {np.mean([pad[i] for i in ids]):.3f} | {np.mean([techo_med[i] for i in ids0]):.3f} |")


main()
