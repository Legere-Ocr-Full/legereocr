r"""Re-entrena la red de `legereocr.casillas` con el generador `ajeno.py` (semillas de ENTRENAMIENTO 70000+, distintas
de las 60000+ del banco de prueba) mas el generador original (`sintetico.py`, semillas 10000+).

    entrenar_v2.py --paginas 600 --cache TRABAJO/train.npz --salida TRABAJO/red.npz

No toca `legereocr/recursos/casillas_mlp.npz` salvo con --instalar. Datos 100 % sinteticos.
Candidatos: los del propio detector (`_candidatos`), con las formas que el detector proponga; la etiqueta es la clase de
la verdad con IoU >= 0.5 y misma forma, o `no`.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))

import ajeno  # noqa: E402
import entrenar as ent  # noqa: E402
import sintetico  # noqa: E402
from legereocr import casillas  # noqa: E402

CLASES = casillas._CLASES
MARCA_A_CLASE = {"vacia": "vacia", "x_trazo": "x", "x_glifo": "x", "visto_trazo": "visto", "visto_glifo": "visto",
                 "relleno": "relleno", "garabato": "relleno", "circulo_alrededor": "x", "tachon": "tachon",
                 "punto": "relleno", "raya": "x"}
FAMS = ["formulario", "lista", "pegada", "pegada", "inline", "tabla", "texto", "texto"]
CONDS = ["limpia", "media", "fuerte", "inclinada"]
UMBRAL_BAJO = 0.12                       # el mismo con que se instala en casillas.py


def _pagina_ajena(sem):
    rng = random.Random(sem * 7 + 1)
    fam = rng.choice(FAMS)
    cond = rng.choice(CONDS)
    im, vd, _ = ajeno.pagina(sem, fam, cond)
    return im, [{"caja": v["caja"], "clase": MARCA_A_CLASE[v["marca"]],
                 "forma": "corchetes" if v["kind"] in ("corchetes", "parentesis") else v["forma"], "kind": v["kind"]}
                for v in vd
                if v["kind"] in ("cuadro", "circulo", "corchetes", "parentesis")]


def _pagina_vieja(sem):
    rng = random.Random(sem)
    dpi = rng.choice(ent.DPIS)
    if rng.random() < 0.35:
        im, verdad = sintetico.pagina_texto(rng, dpi, rng.choice(ent.NIVELES))
    else:
        im, verdad = sintetico.pagina(rng, dpi, rng.choice(ent.NIVELES), formas=("cuadrada", "redonda"))
    return im, [{"caja": t["caja"], "clase": {"rellena": "relleno"}.get(t["estado"], t["estado"]), "forma": t["forma"],
                 "kind": "viejo"} for t in verdad]


def _una(sem):
    casillas._UMBRAL_BAJO, casillas._CORCHETES = UMBRAL_BAJO, True
    im, verdad = _pagina_ajena(sem) if sem >= 70000 else _pagina_vieja(sem)
    rng = random.Random(sem)
    gris, osc, tinta = casillas._mapas(im)
    om, tm = casillas._con_margen(osc), casillas._con_margen(tinta)
    X, Y = [], []
    for caja, forma in casillas._candidatos(gris, tinta, None, osc):
        v = casillas._vector(om, tm, caja, forma)
        if v is None:
            continue
        y = 0
        for t in verdad:
            if t["forma"] == forma and ent._iou(caja, t["caja"]) >= 0.5:
                y = CLASES.index(t["clase"])
                break
        if y == 0 and rng.random() > 0.3:
            continue
        X.append(v)
        Y.append(y)
    return X, Y


def datos(semillas, procs):
    from multiprocessing import Pool
    with Pool(procs) as pool:
        res = pool.map(_una, semillas, chunksize=4)
    return (np.array([v for r in res for v in r[0]], np.float32), np.array([y for r in res for y in r[1]], np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paginas", type=int, default=600)
    ap.add_argument("--viejas", type=int, default=200)
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--cache", default="")
    ap.add_argument("--salida", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--oculta", type=int, default=64)
    ap.add_argument("--epocas", type=int, default=80)
    ap.add_argument("--sobre", default="", help="clase=veces: repite las muestras de esa clase (p. ej. tachon=3)")
    ap.add_argument("--instalar", action="store_true")
    a = ap.parse_args()
    cache = Path(a.cache) if a.cache else None
    if cache and cache.is_file():
        z = np.load(cache)
        X, Y, Xv, Yv = z["X"], z["Y"], z["Xv"], z["Yv"]
    else:
        sems = [70000 + k for k in range(a.paginas)] + [10000 + k for k in range(a.viejas)]
        X, Y = datos(sems, a.procs)
        Xv, Yv = datos([80000 + k for k in range(a.val)] + [50000 + k for k in range(a.val // 3)], a.procs)
        if cache:
            np.savez_compressed(cache, X=X, Y=Y, Xv=Xv, Yv=Yv)
    if a.sobre:
        cl, veces = a.sobre.split("=")
        idx = np.nonzero(Y == CLASES.index(cl))[0]
        X = np.concatenate([X] + [X[idx]] * (int(veces) - 1))
        Y = np.concatenate([Y] + [Y[idx]] * (int(veces) - 1))
    print("entrenamiento", X.shape, np.bincount(Y, minlength=len(CLASES)), "validacion", Xv.shape)
    red = ent.entrenar(X, Y, a.oculta, a.epocas)
    pred = ent.prob(red, Xv).argmax(1)
    print("exactitud val", float((pred == Yv).mean()))
    for k, c in enumerate(CLASES):
        s = Yv == k
        print(f"  {c:8s} n={int(s.sum()):5d} recall={float((pred[s] == k).mean()) if s.any() else 0:.3f} "
              f"precision={float((Yv[pred == k] == k).mean()) if (pred == k).any() else 0:.3f}")
    if a.salida:
        np.savez_compressed(a.salida, **{k: v.astype(np.float32) for k, v in red.items()})
    if a.instalar:
        destino = AQUI.parents[1] / "legereocr" / "recursos" / "casillas_mlp.npz"
        np.savez_compressed(destino, **{k: v.astype(np.float32) for k, v in red.items()})
        print("instalada en", destino)


if __name__ == "__main__":
    main()
