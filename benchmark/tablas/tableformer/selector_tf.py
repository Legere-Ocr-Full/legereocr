"""Selector por tabla entre el defecto de Legere y TableFormer (techo = oraculo). Solo numpy.

Para cada tabla de las 240 se elige entre la salida del defecto y la de TableFormer con una regla que usa SOLO lo que se sabe sin la verdad:
diagnostico de la imagen, banderas ``dudosa``, estado del consenso, dimensiones de la rejilla de cada una y su desacuerdo.

Reglas: (a) cada rasgo suelto con umbral aprendido, (b) regresion logistica L2 sobre todos los rasgos. Se evalua con validacion cruzada
dejando un banco fuera (``LOBO``) y con 10 pliegues; el IC95 es un bootstrap pareado por tabla contra TableFormer solo y contra el defecto.

    python -I selector_tf.py --defecto r_defecto.jsonl --tf r_onnx.jsonl --salida s.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BANCOS = ["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"]
DIAG = ["dpi_efectivo", "brillo_medio", "contraste", "nitidez", "ruido", "foto", "borrosa", "ruidosa", "iluminacion_desigual",
        "confianza_media", "prop_conf_baja"]
CONSENSO = {"": 0, None: 0, "solo_slanet": 1, "acuerdo": 2}


def cargar(ruta: str) -> dict:
    return {(r["banco"], r["id"]): r for r in map(json.loads, Path(ruta).read_text(encoding="utf-8").splitlines()) if r.get("id")}


def rasgos(d: dict, t: dict) -> tuple[list[str], np.ndarray]:
    nombres = [*DIAG, "dud_d", "dud_t", "cons_d", "cons_t", "f_d", "c_d", "f_t", "c_t", "dif_f", "dif_c", "rel_f", "log_celdas_t", "log_celdas_d"]
    X = []
    for k in d:
        a, b = d[k], t[k]
        diag = b.get("diag") or a.get("diag") or {}
        fd, cd = (a.get("dims") or [0, 0])
        ft, ct = (b.get("dims") or [0, 0])
        X.append([float(diag.get(x, 0.0)) for x in DIAG]
                 + [float(a.get("dudosa", 0)), float(b.get("dudosa", 0)), float(CONSENSO.get(a.get("consenso"), 3)),
                    float(CONSENSO.get(b.get("consenso"), 3)), fd, cd, ft, ct, ft - fd, ct - cd, (ft + 1) / (fd + 1),
                    np.log1p(ft * ct), np.log1p(fd * cd)])
    return nombres, np.asarray(X, float)


def ic_pareado(dif: np.ndarray, rng, n=4000) -> tuple[float, float, float]:
    m = float(dif.mean())
    bs = np.asarray([dif[rng.integers(0, len(dif), len(dif))].mean() for _ in range(n)])
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def logit(X, y, w, l2=1.0, it=400):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    th = np.zeros(Z.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ th))
        g = Z.T @ (w * (p - y)) / w.sum() + l2 * np.r_[0, th[1:]] / len(X)
        th -= 0.5 * g
    return lambda Xn: 1 / (1 + np.exp(-np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ th))


def umbral(X, y_gana, delta, j):
    """Mejor (umbral, signo) del rasgo j: elegir TF cuando X[:, j] >= u (signo +1) o <= u (signo -1) maximizando la ganancia total."""
    mejor = (0.0, 1, -1e9)
    for u in np.unique(np.percentile(X[:, j], np.arange(5, 100, 5))):
        for s in (1, -1):
            sel = (X[:, j] >= u) if s > 0 else (X[:, j] <= u)
            g = delta[sel].sum()
            if g > mejor[2]:
                mejor = (float(u), s, float(g))
    return mejor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--defecto", required=True)
    ap.add_argument("--tf", required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(11)
    d, t = cargar(a.defecto), cargar(a.tf)
    ks = [k for k in d if k in t]
    d = {k: d[k] for k in ks}
    t = {k: t[k] for k in ks}
    nombres, X = rasgos(d, t)
    td = np.asarray([d[k]["teds"] for k in ks])
    tt = np.asarray([t[k]["teds"] for k in ks])
    banco = np.asarray([k[0] for k in ks])
    delta = tt - td
    res = {"n": len(ks)}

    def macro(v: np.ndarray) -> float:
        return float(np.mean([v[banco == b].mean() for b in BANCOS]))

    res["defecto"], res["tf"], res["oraculo"] = macro(td), macro(tt), macro(np.maximum(td, tt))
    res["por_banco"] = {b: {"defecto": float(td[banco == b].mean()), "tf": float(tt[banco == b].mean()),
                            "oraculo": float(np.maximum(td, tt)[banco == b].mean())} for b in BANCOS}

    # --- umbral por rasgo, dejando un banco fuera
    filas = []
    for j, nom in enumerate(nombres):
        elegido = np.zeros(len(ks), bool)
        for b in BANCOS:
            ent = banco != b
            u, s, _ = umbral(X[ent], None, delta[ent], j)
            elegido[banco == b] = (X[banco == b, j] >= u) if s > 0 else (X[banco == b, j] <= u)
        val = np.where(elegido, tt, td)
        filas.append((nom, macro(val), elegido.mean()))
    filas.sort(key=lambda f: -f[1])
    res["umbral_por_rasgo_LOBO"] = [{"rasgo": n, "teds": v, "frac_tf": float(f)} for n, v, f in filas[:6]]

    # --- logistica sobre todos los rasgos: LOBO y 10 pliegues
    y = (delta > 0).astype(float)
    w = np.abs(delta) + 1e-3
    for etiqueta, pliegues in (("logistica_LOBO", [banco == b for b in BANCOS]),
                               ("logistica_10pl", [np.arange(len(ks)) % 10 == i for i in range(10)])):
        p = np.zeros(len(ks))
        for fuera in pliegues:
            f = logit(X[~fuera], y[~fuera], w[~fuera])
            p[fuera] = f(X[fuera])
        for corte in (0.5, 0.6):
            elegido = p > corte
            val = np.where(elegido, tt, td)
            res[f"{etiqueta}_corte{corte}"] = {"teds": macro(val), "frac_tf": float(elegido.mean()),
                                               "vs_tf": ic_pareado(val - tt, rng), "vs_defecto": ic_pareado(val - td, rng)}
    res["tf_vs_defecto"] = ic_pareado(tt - td, rng)
    a.salida.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "por_banco"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
