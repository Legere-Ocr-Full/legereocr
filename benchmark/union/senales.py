r"""Mide la unión de tablas entre páginas sobre OCR guardado (sin OCR) y descompone cada fallo por señal.

Bancos (todos con verdad por salto de página; solo el último de una página con el primero de la siguiente):
  * ``casa``  : arnés propio (`benchmark/validacion/union_sintetico/cache_ocr`, 59 de ajuste + 59 de prueba, limpio y degradado).
  * ``aj``, ``cf``, ``ad`` : bancos ajenos regenerados con `benchmark/verificacion/estructura/segunda/generar_union.py`
    (semillas 30000 y 32000, 66 y 44 docs) y `generar_adverso_union.py` (semilla 40000, 90 docs), con un pickle por banco
    (`segunda/analizar_a_pkl.py`).

    LEGERE_UNION_DATOS=<carpeta con aj.pkl, cf.pkl, ad.pkl y sus json> python -I benchmark/union/senales.py \
        --bancos aj cf ad casa --salida r.json [--detalle]
    python -I benchmark/union/senales.py --comparar a.json b.json [--filtro aj cf]

La salida guarda, por salto, la verdad, la predicción, los motivos de rechazo y las señales. Solo cifras: ninguna
ruta ni contenido de documentos reales.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
CASA = Path(os.environ.get("LEGERE_UNION_CASA") or RAIZ / "benchmark" / "validacion" / "union_sintetico")


def _caso_ajeno(meta: dict) -> str:
    if "sub" in meta:
        return meta["sub"]
    if meta["tipo"] == "neg":
        return "neg"
    marcas = [k for k in ("cabecera_repetida", "total", "anchos_p2", "obs_vacia") if meta.get(k)]
    return "pos:" + "+".join(marcas + [meta.get("estilo", "")])


def _docs_ajenos(banco: str, datos: Path):
    docs = pickle.loads((datos / f"{banco}.pkl").read_bytes())
    for k, d in sorted(docs.items()):
        if isinstance(d, tuple):
            d = d[1]
        meta = json.loads((datos / banco / f"{k}.json").read_text(encoding="utf-8"))
        yield f"{banco}|{k}", d, None, {0: meta["tipo"] == "pos"}, _caso_ajeno(meta)


def _docs_casa():
    man = json.loads((CASA / "manifiesto.json").read_text(encoding="utf-8"))
    for m in man:
        verdad = json.loads(Path(m["verdad"]).read_text(encoding="utf-8"))
        saltos = {s["salto"]: bool(s["tabla_partida"]) for s in verdad["saltos"]}
        for var in ("limpio", "degradado"):
            arch = CASA / "cache_ocr" / f"{m['id']}_{var}.pkl"
            if arch.exists():
                doc, tablas = pickle.loads(arch.read_bytes())
                yield f"casa|{m['id']}|{var}", doc, tablas, saltos, m["caso"]


def medir(bancos: list[str], datos: Path | None) -> dict:
    from legereocr.post import union_paginas as up

    registro: list = []
    original = up._evaluar_par

    def espia(pp, tp, pc, tc, cabeza):
        r = original(pp, tp, pc, tc, cabeza)
        registro.append((pp.p.indice, r))
        return r

    up._evaluar_par = espia
    salida: dict = {}
    try:
        for banco in bancos:
            fuente = _docs_casa() if banco == "casa" else _docs_ajenos(banco, datos)
            for clave, doc, tablas, saltos, caso in fuente:
                registro.clear()
                res = up.analizar(doc, tablas)
                unidos = {g["paginas"][k] for g in res["tablas"] for k in range(len(g["paginas"]) - 1)}
                evals = dict(registro)
                for salto, y in saltos.items():
                    r = evals.get(salto)
                    salida[f"{clave}#{salto}"] = {
                        "banco": banco, "caso": caso, "y": y, "pred": salto in unidos,
                        "motivos": r["motivos"] if r else ["sin_par_de_tablas"],
                        "senales": r["senales"] if r else [], "puntaje": r.get("puntaje") if r else None}
    finally:
        up._evaluar_par = original
    return salida


def cuentas(res: dict, filtro: set[str] | None = None, claves=None) -> dict:
    c = Counter()
    for k, v in res.items():
        if (filtro and v["banco"] not in filtro) or (claves is not None and k not in claves):
            continue
        c["tp" if v["y"] and v["pred"] else "fn" if v["y"] else "fp" if v["pred"] else "tn"] += 1
    return c


def _tasas(c) -> tuple[float, float]:
    rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else float("nan")
    fpr = c["fp"] / (c["fp"] + c["tn"]) if c["fp"] + c["tn"] else float("nan")
    return rec, fpr


def resumen(res: dict, filtro=None) -> str:
    bancos = sorted({v["banco"] for v in res.values()})
    L = []
    for b in bancos + ["TODOS"]:
        if filtro and b != "TODOS" and b not in filtro:
            continue
        c = cuentas(res, None if b == "TODOS" else {b})
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else float("nan")
        r, f = _tasas(c)
        L.append(f"{b:6s} TP {c['tp']:4d} FN {c['fn']:3d} FP {c['fp']:3d} TN {c['tn']:4d}  P {p:.3f}  R {r:.3f}  FPR {f:.3f}")
    return "\n".join(L)


def causas(res: dict) -> str:
    """Fallos por banco: FN con su motivo de rechazo (o señales insuficientes) y FP con las señales que los unieron."""
    L = []
    fn, fp = Counter(), Counter()
    for v in res.values():
        if v["y"] and not v["pred"]:
            clave = ",".join(sorted(v["motivos"])) + " | sen=" + ",".join(sorted(v["senales"]))
            fn[(v["banco"], clave)] += 1
        if v["pred"] and not v["y"]:
            fp[(v["banco"], v["caso"], ",".join(sorted(v["senales"])))] += 1
    L.append("FALSOS NEGATIVOS (banco, motivos | señales) -> n")
    L += [f"  {b:5s} {c}  -> {n}" for (b, c), n in sorted(fn.items(), key=lambda t: -t[1])]
    L.append("FALSOS POSITIVOS (banco, caso, señales) -> n")
    L += [f"  {b:5s} {ca} [{s}] -> {n}" for (b, ca, s), n in sorted(fp.items(), key=lambda t: -t[1])]
    return "\n".join(L)


def comparar(a: dict, b: dict, filtro=None, n=5000, semilla=5) -> str:
    """Delta pareado (b - a) de recall y de tasa de falsas con IC95 bootstrap por documento."""
    claves = [k for k in a if k in b and (not filtro or a[k]["banco"] in filtro)]
    docs: dict[str, list[str]] = {}
    for k in claves:
        docs.setdefault(k.rsplit("#", 1)[0], []).append(k)
    nombres = list(docs)
    rng = random.Random(semilla)

    def tasas(r, muestra):
        ks = [k for d in muestra for k in docs[d]]
        return _tasas(cuentas(r, claves=set(ks))) if len(set(ks)) == len(ks) else _tasas_rep(r, ks)

    def _tasas_rep(r, ks):
        c = Counter()
        for k in ks:
            v = r[k]
            c["tp" if v["y"] and v["pred"] else "fn" if v["y"] else "fp" if v["pred"] else "tn"] += 1
        return _tasas(c)

    ra, fa = _tasas_rep(a, claves)
    rb, fb = _tasas_rep(b, claves)
    dr, df = [], []
    for _ in range(n):
        m = [rng.choice(nombres) for _ in nombres]
        ks = [k for d in m for k in docs[d]]
        x, y = _tasas_rep(a, ks), _tasas_rep(b, ks)
        dr.append(y[0] - x[0])
        df.append(y[1] - x[1])
    dr = sorted(v for v in dr if v == v)
    df = sorted(v for v in df if v == v)
    ic = lambda d: (d[int(len(d) * 0.025)], d[int(len(d) * 0.975)]) if d else (float("nan"),) * 2
    ir, i_f = ic(dr), ic(df)
    return (f"recall {ra:.3f} -> {rb:.3f}  delta {rb - ra:+.3f} IC95 [{ir[0]:+.3f}, {ir[1]:+.3f}]\n"
            f"falsas {fa:.3f} -> {fb:.3f}  delta {fb - fa:+.3f} IC95 [{i_f[0]:+.3f}, {i_f[1]:+.3f}]  "
            f"(n saltos {len(claves)}, docs {len(nombres)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bancos", nargs="+", default=["aj", "cf", "ad", "casa"])
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--detalle", action="store_true")
    ap.add_argument("--comparar", nargs=2, type=Path)
    ap.add_argument("--filtro", nargs="+")
    a = ap.parse_args()
    filtro = set(a.filtro) if a.filtro else None
    if a.comparar:
        r = [json.loads(p.read_text(encoding="utf-8")) for p in a.comparar]
        print(comparar(r[0], r[1], filtro))
        return
    datos = os.environ.get("LEGERE_UNION_DATOS")
    res = medir(a.bancos, Path(datos) if datos else None)
    if a.salida:
        a.salida.write_text(json.dumps(res), encoding="utf-8")
    print(resumen(res, filtro))
    if a.detalle:
        print(causas(res))


if __name__ == "__main__":
    main()
