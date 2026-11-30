"""Pieza 2: senales sin verdad + selector con validacion cruzada por documento base (offline).
Uso: python benchmark/selector/senales.py [salida.json]"""
import json, sys, random
import numpy as np
from rapidfuzz.distance import Levenshtein
from comun import *

gt, cfgs, claves = cargar_todo()
NOM = list(cfgs)
peso = {k: max(1, len(M.normalizar(gt[k.split("__")[0]]))) for k in claves}
cer = {c: {k: M.cer(gt[k.split("__")[0]], cfgs[c][k]["texto"] or "") for k in claves} for c in NOM}
base = {k: k.split("__")[0] for k in claves}
bases = sorted(set(base.values()))

def cglob(sel, ks=claves):
    return sum(cer[sel[k]][k] * peso[k] for k in ks) / sum(peso[k] for k in ks)

def senales_cfg(r):
    L = r["lineas"] or []
    n = sum(max(1, len(l["texto"])) for l in L) or 1
    cs = np.array([l["confianza"] for l in L]) if L else np.array([0.0])
    w = np.array([max(1, len(l["texto"])) for l in L]) if L else np.array([1.0])
    o = np.argsort(cs); cw = np.cumsum(w[o]) / w.sum()
    p10 = float(cs[o][np.searchsorted(cw, 0.10)]) if L else 0.0
    d = r["diagnostico"]
    return {
        "conf_media": float((cs * w).sum() / w.sum()),
        "conf_min": float(cs.min()),
        "conf_p10": p10,
        "no_dudosas": 1 - sum(max(1, len(l["texto"])) for l in L if l.get("dudosa")) / n,
        "no_baja": 1 - float(w[cs < 0.5].sum() / w.sum()),
        "conf_calibrada": float(d.get("confianza_calibrada_media") or 0),
        "log_nchar": float(np.log1p(n)),
        "n_lineas": float(len(L)),
    }
S = {c: {k: senales_cfg(cfgs[c][k]) for k in claves} for c in NOM}
SIG = list(S[NOM[0]][claves[0]])

# acuerdo entre configs: distancia normalizada media a las demas
def txt(c, k): return M.normalizar(cfgs[c][k]["texto"] or "")
def dnorm(a, b): return Levenshtein.distance(a, b) / max(1, len(a), len(b))
DIS = {}
for k in claves:
    t = {c: txt(c, k) for c in NOM}
    for c in NOM:
        DIS[c, k] = float(np.mean([dnorm(t[c], t[o]) for o in NOM if o != c]))

DIAG = ["nitidez", "contraste", "ruido", "sombra", "dpi_efectivo", "alto_texto_px", "brillo_medio", "skew_estimado_grados"]
def pag(k):  # rasgos de pagina (del diagnostico de la config vigente; son del preprocesado, comunes)
    d = cfgs["eq_vig"][k]["diagnostico"]
    return [float(d.get(x) or 0) for x in DIAG] + [float(bool(d.get(x))) for x in ("borrosa", "ruidosa", "oscura", "lavada", "bajo_contraste", "iluminacion_desigual", "foto")]

def feat(c, k):
    return [S[c][k][s] for s in SIG] + [DIS[c, k]] + pag(k)

# ---------- selectores sin entrenar ----------
def sel_regla(pool, f):  # f(c,k): mayor = mejor
    return {k: max(pool, key=lambda c: (f(c, k), -NOM.index(c) if False else 0)) for k in claves}

def ridge_fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    b = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ b + y.mean()

def cv_ridge(pool, lam=30.0, folds=5, semilla=0, default="eq_vig", tau=None):
    rnd = random.Random(semilla); b = bases[:]; rnd.shuffle(b)
    fold = {x: i % folds for i, x in enumerate(b)}
    sel = {}
    for f in range(folds):
        tr = [k for k in claves if fold[base[k]] != f]; te = [k for k in claves if fold[base[k]] == f]
        mod = {}
        for c in pool:
            X = np.array([feat(c, k) for k in tr]); y = np.array([cer[c][k] for k in tr])
            mod[c] = ridge_fit(X, y, lam)
        for k in te:
            pr = {c: float(mod[c](np.array([feat(c, k)]))[0]) for c in pool}
            best = min(pool, key=lambda c: pr[c])
            sel[k] = best if (tau is None or pr[default] - pr[best] > tau) else default
    return sel

def cv_gate(pool, default, alt, folds=5, semilla=0):
    """regla de una senal con umbral ajustado: si conf_media(default) < t, usa la alternativa."""
    pass

if __name__ == "__main__":
    out = {"items": len(claves), "config": {c: round(cglob({k: c for k in claves}), 4) for c in NOM}}
    pools = {"P2_eq+maxant": ["eq_vig", "max_ant"], "P3_eq,max,maxant": ["eq_vig", "max_vig", "max_ant"],
             "P4_vig+ant": ["eq_vig", "max_vig", "eq_ant", "max_ant"], "P6": NOM}
    out["oraculo"] = {n: round(cglob({k: min(p, key=lambda c: cer[c][k]) for k in claves}), 4) for n, p in pools.items()}
    # AUC: senal (alt - default) para predecir que alt gana al default por > 0.01 de CER
    def auc(pos, neg):
        if not len(pos) or not len(neg): return None
        a = np.concatenate([pos, neg]); r = a.argsort().argsort() + 1
        # rangos con empates promediados
        from itertools import groupby
        srt = np.sort(a); rk = np.array([(np.searchsorted(srt, v, "left") + np.searchsorted(srt, v, "right") + 1) / 2 for v in a])
        return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
    out["auc"] = {}
    for alt in ["max_ant", "max_vig", "eq_ant"]:
        pos_k = [k for k in claves if cer["eq_vig"][k] - cer[alt][k] > 0.01]
        neg_k = [k for k in claves if cer["eq_vig"][k] - cer[alt][k] <= 0.01]
        d = {"n_pos": len(pos_k), "n_neg": len(neg_k)}
        for s in SIG:
            v = lambda k: S[alt][k][s] - S["eq_vig"][k][s]
            d[s] = round(auc([v(k) for k in pos_k], [v(k) for k in neg_k]), 3)
        d["acuerdo(dis_def-dis_alt)"] = round(auc([DIS["eq_vig", k] - DIS[alt, k] for k in pos_k], [DIS["eq_vig", k] - DIS[alt, k] for k in neg_k]), 3)
        # el default es malo (cer alto): senal de "pagina dificil" sola
        out["auc"][alt] = d
    # reglas sin entrenar
    out["reglas"] = {}
    for pn, pool in pools.items():
        r = {}
        for s in SIG:
            r["max_" + s] = round(cglob(sel_regla(pool, lambda c, k: S[c][k][s])), 4)
        r["medoide(min desacuerdo)"] = round(cglob(sel_regla(pool, lambda c, k: -DIS[c, k])), 4)
        out["reglas"][pn] = r
    # ridge CV
    out["ridge_cv"] = {}
    for pn, pool in pools.items():
        for lam in (10.0, 100.0):
            v = [cglob(cv_ridge(pool, lam, semilla=s)) for s in range(5)]
            out["ridge_cv"][f"{pn}|lam{lam:g}"] = [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "senales.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
