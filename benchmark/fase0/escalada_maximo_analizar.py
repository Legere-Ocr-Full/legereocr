"""Analiza las corridas de `escalada_maximo_medir.py` (sin / texto@0 / reemplazar@0) y simula umbrales sin re-correr.

Uso: escalada_maximo_analizar.py DIR [UMBRAL_FINAL]   (DIR con res_gt_{sin,texto,reemplazar}.json y, opcional,
res_xfund_*.json + trabajo_xfund.json). Imprime JSON; guarda DIR/analisis.json.
Simulacion exacta: la compuerta depende solo de prop_conf_baja de la pasada base (la de «sin»); una pagina con
pcb > t toma el resultado de la config escalada (que corrio con umbral 0), si no, el de «sin».
Particion del GT: por documento base (43), semilla fija; se ELIGE el umbral en la mitad A y se CONFIRMA en la B.
"""
from __future__ import annotations

import json
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark" / "publico"))
D = Path(sys.argv[1])
FINAL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.07
SEMILLA = 20261020
MALLA = [0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 2.0]   # 2.0 = nunca
REGLAS = ("texto", "reemplazar")


def cargar(banco):
    r = {c: json.loads((D / f"res_{banco}_{c}.json").read_text(encoding="utf-8")) for c in ("sin", "texto", "reemplazar")}
    ids = sorted(set.intersection(*[set(v) for v in r.values()]))
    return r, ids


def elegir(r, i, regla, t):
    """Registro de la pagina i bajo la regla con umbral t; segundo valor: si se escalo."""
    s = r["sin"][i]
    if regla == "sin" or not (s["pcb"] is not None and s["pcb"] > t):
        return s, False
    e = r[regla][i]
    return e, bool(e.get("esc_int"))


def cer(r, ids, regla, t):
    d = n = 0
    for i in ids:
        d += elegir(r, i, regla, t)[0]["dist"]
        n += r["sin"][i]["n"]
    return d / n


def boot(r, ids, ra, ta, rb, tb, grupo=None, nb=5000):
    """Delta CER (a - b) con IC95 por bootstrap pareado por pagina (o por grupo si se da)."""
    da = np.array([elegir(r, i, ra, ta)[0]["dist"] for i in ids], float)
    db = np.array([elegir(r, i, rb, tb)[0]["dist"] for i in ids], float)
    n = np.array([r["sin"][i]["n"] for i in ids], float)
    rng = np.random.default_rng(42)
    if grupo:
        gs = sorted(set(grupo(i) for i in ids))
        ix = {g: [k for k, i in enumerate(ids) if grupo(i) == g] for g in gs}
        sa = np.array([da[ix[g]].sum() for g in gs])
        sb = np.array([db[ix[g]].sum() for g in gs])
        sn = np.array([n[ix[g]].sum() for g in gs])
    else:
        sa, sb, sn = da, db, n
    obs = (sa.sum() - sb.sum()) / sn.sum()
    idx = rng.integers(0, len(sa), size=(nb, len(sa)))
    dd = (sa[idx].sum(1) - sb[idx].sum(1)) / sn[idx].sum(1)
    lo, hi = np.percentile(dd, [2.5, 97.5])
    return {"delta": round(float(obs), 4), "ic95": [round(float(lo), 4), round(float(hi), 4)],
            "sig": bool(lo > 0 or hi < 0)}


def costo(r, ids, regla, t):
    """Fraccion escalada, ms/pagina simulados vs sin, costo por pagina escalada (mismo run: con carga)."""
    tot_sin = tot = 0.0
    ne = 0
    extra = []
    for i in ids:
        s = r["sin"][i]
        _, esc = elegir(r, i, regla, t)
        tot_sin += s["ms"]
        if esc:
            ne += 1
            ms = s["ms"] + (r[regla][i].get("ms_esc") or 0.0)
            extra.append(ms / s["ms"])
            tot += ms
        else:
            tot += s["ms"]
    return {"frac_escaladas": round(ne / len(ids), 3), "ms_pag_sin": round(tot_sin / len(ids)),
            "ms_pag_esc": round(tot / len(ids)), "cociente": round(tot / tot_sin, 3),
            "costo_pag_escalada_x": round(float(np.mean(extra)), 2) if extra else None, "n_esc": ne}


def doc(i):
    return i.split("__")[0]


def gt():
    r, ids = cargar("gt")
    out = {"paginas": len(ids)}
    docs = sorted(set(doc(i) for i in ids))
    rnd = random.Random(SEMILLA)
    rnd.shuffle(docs)
    A = set(docs[: len(docs) // 2])
    idsA = [i for i in ids if doc(i) in A]
    idsB = [i for i in ids if doc(i) not in A]
    out["mitades"] = {"docs_A": len(A), "docs_B": len(docs) - len(A), "pag_A": len(idsA), "pag_B": len(idsB)}
    out["cer_sin"] = round(cer(r, ids, "sin", 0), 4)
    for nom, sub in (("todo", ids), ("A", idsA), ("B", idsB)):
        m = {rg: {str(t): round(cer(r, sub, rg, t), 4) for t in MALLA} for rg in REGLAS}
        m["sin"] = round(cer(r, sub, "sin", 0), 4)
        out[f"malla_{nom}"] = m
    elegido = {}
    for rg in REGLAS:
        mejor = min(MALLA, key=lambda t: (cer(r, idsA, rg, t), -t))
        elegido[rg] = {"umbral_A": mejor, "cer_A": round(cer(r, idsA, rg, mejor), 4),
                       "B_vs_sin": boot(r, idsB, rg, mejor, "sin", 0, doc),
                       "B_vs_0.07": boot(r, idsB, rg, mejor, rg, 0.07, doc),
                       "cer_B": round(cer(r, idsB, rg, mejor), 4), "cer_B_sin": round(cer(r, idsB, "sin", 0), 4),
                       "cer_B_007": round(cer(r, idsB, rg, 0.07), 4)}
    out["umbral_elegido"] = elegido
    inv = {}
    for rg in REGLAS:
        mejor = min(MALLA, key=lambda t: (cer(r, idsB, rg, t), -t))
        inv[rg] = {"umbral_B": mejor, "A_vs_sin": boot(r, idsA, rg, mejor, "sin", 0, doc)}
    out["umbral_inverso"] = inv
    for rg in REGLAS:
        for t in sorted({0.07, FINAL}):
            k = f"{rg}@{t}"
            out[k] = {"cer": round(cer(r, ids, rg, t), 4), "vs_sin_pag": boot(r, ids, rg, t, "sin", 0),
                      "vs_sin_doc": boot(r, ids, rg, t, "sin", 0, doc), "costo": costo(r, ids, rg, t)}
            gan = {i: r["sin"][i]["dist"] - elegir(r, i, rg, t)[0]["dist"] for i in ids}
            tot = sum(gan.values())
            top = sorted(gan, key=lambda i: -gan[i])[:4]
            out[k]["top4_pct_ganancia"] = round(100 * sum(gan[i] for i in top) / tot, 1) if tot else None
            out[k]["peores"] = sum(v < 0 for v in gan.values())
            out[k]["mejores"] = sum(v > 0 for v in gan.values())
            por = {}
            for i in ids:
                por.setdefault(i.split("__")[1], []).append(i)
            out[k]["por_variante"] = {v: {"sin": round(cer(r, s, "sin", 0), 4), "esc": round(cer(r, s, rg, t), 4)}
                                      for v, s in sorted(por.items())}
    out["texto_vs_reemplazar@0.07"] = boot(r, ids, "texto", 0.07, "reemplazar", 0.07)
    out["pcb_cuantiles"] = {str(q): round(float(np.quantile([r["sin"][i]["pcb"] for i in ids], q)), 3)
                            for q in (0.5, 0.75, 0.9, 0.99)}
    return out


def xfund():
    import puntuar_xfund as X
    r, ids = cargar("xfund")
    tr = {t["clave"]: t for t in json.loads((D / "trabajo_xfund.json").read_text(encoding="utf-8"))}
    ids = [i for i in ids if i in tr]
    cache = {}

    def filas(regla, t):
        k = (regla, t)
        if k not in cache:
            cache[k] = {i: X.contar([unicodedata.normalize("NFC", w) for w in tr[i]["palabras"]],
                                    X.toks(elegir(r, i, regla, t)[0].get("texto", ""))) for i in ids}
        return cache[k]

    out = {"docs": len(ids)}
    base = filas("sin", 0)
    ab = X.agregar([base[i] for i in ids])
    out["sin"] = {"f1_laxo": ab["f1_laxo"], "cer_libre": ab["cer_libre"]}
    for rg in REGLAS:
        for t in sorted({0.07, FINAL}):
            f = filas(rg, t)
            a = X.agregar([f[i] for i in ids])
            out[f"{rg}@{t}"] = {"f1_laxo": a["f1_laxo"], "cer_libre": a["cer_libre"],
                                "cer_vs_sin": X.bootstrap(f, base, ids, "cer_libre", n=2000),
                                "f1_vs_sin": X.bootstrap(f, base, ids, "f1_laxo", n=2000),
                                "costo": costo(r, ids, rg, t)}
    return out


def sintetico(banco):
    """Bancos sinteticos sin particion (banco de 144 paginas y 60 limpias de verificacion/selector)."""
    r, ids = cargar(banco)
    out = {"paginas": len(ids), "cer_sin": round(cer(r, ids, "sin", 0), 4)}
    for rg in REGLAS:
        t = FINAL
        gan = {i: r["sin"][i]["dist"] - elegir(r, i, rg, t)[0]["dist"] for i in ids}
        tot = sum(gan.values())
        top = sorted(gan, key=lambda i: -gan[i])[:4]
        out[f"{rg}@{t}"] = {"cer": round(cer(r, ids, rg, t), 4), "vs_sin": boot(r, ids, rg, t, "sin", 0),
                            "costo": costo(r, ids, rg, t), "peores": sum(v < 0 for v in gan.values()),
                            "mejores": sum(v > 0 for v in gan.values()),
                            "top4_pct_ganancia": round(100 * sum(gan[i] for i in top) / tot, 1) if tot else None}
    return out


if __name__ == "__main__":
    res = {"gt": gt()}
    for b in ("banco", "limpias"):
        if (D / f"res_{b}_reemplazar.json").exists():
            res[b] = sintetico(b)
    if (D / "res_xfund_reemplazar.json").exists():
        res["xfund"] = xfund()
    (D / "analisis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
