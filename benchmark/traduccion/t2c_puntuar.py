"""Puntúa corridas de ``t2c_medir.py``: chrF++ por banco (sacrebleu, word_order=2) contra la referencia humana, cifras
alteradas, y diferencias PAREADAS con IC95 por bootstrap (remuestreo de segmentos, estadísticos de chrF++ agregados).

    python t2c_puntuar.py --banco B.json --corridas DIR --llm-esen X.tsv --llm-enes Y.tsv \
        [--comp A:B ...] [--json OUT.json]
``--comp A:B`` = diferencia chrF++ de la corrida A menos la B (nombres sin .json; ``LLM`` es la referencia LLM de ese
sentido, ``LLM`` se completa con el par de A). Requiere sacrebleu.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from legereocr.traduccion.proteccion import alterado, numeros_ok  # noqa: E402

CH = CHRF(word_order=2)
GRUPOS = ("flores", "jrc", "sintetico", "todo")


def cargar_tsv(ruta: str) -> dict[str, str]:
    d = {}
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        if linea.strip():
            k, v = linea.split("\t", 1)
            d[k] = v
    return d


def estadisticos(hip: list[str], ref: list[str]) -> np.ndarray:
    return np.array(CH._extract_corpus_statistics(hip, [ref]), dtype=np.float64)


def puntaje(st: np.ndarray) -> float:
    return float(CH._compute_score_from_stats(list(st.sum(axis=0))).score)


def boot_dif(sa: np.ndarray, sb: np.ndarray, n: int = 2000, sem: int = 11):
    rng = np.random.default_rng(sem)
    m = len(sa)
    difs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        difs[i] = puntaje(sa[idx]) - puntaje(sb[idx])
    return float(np.percentile(difs, 2.5)), float(np.percentile(difs, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--corridas", required=True)
    ap.add_argument("--llm-esen", required=True)
    ap.add_argument("--llm-enes", required=True)
    ap.add_argument("--comp", nargs="*", default=[])
    ap.add_argument("--json", default=None)
    ap.add_argument("--solo", nargs="*", default=None, help="stems de corridas a incluir")
    a = ap.parse_args()
    banco = json.loads(Path(a.banco).read_text(encoding="utf-8"))
    por_id = {x["id"]: x for x in banco}
    corridas = {}
    for f in sorted(Path(a.corridas).glob("*.json")):
        if a.solo is None or f.stem in a.solo:
            corridas[f.stem] = json.loads(f.read_text(encoding="utf-8"))
    llm = {"es-en": cargar_tsv(a.llm_esen), "en-es": cargar_tsv(a.llm_enes)}

    def salidas(nombre: str):
        if nombre.startswith("LLM"):
            par = nombre.split(":")[1] if ":" in nombre else "es-en"
            return par, {k: {"out": v, "estado": "ok", "t": 0.0} for k, v in llm[par].items()}
        d = corridas[nombre]
        return d["config"].split(":")[0], d["res"]

    cache: dict = {}

    def stats(nombre: str, grupo: str):
        clave = (nombre, grupo)
        if clave not in cache:
            par, res = salidas(nombre)
            o, d = par.split("-")
            ids = [x["id"] for x in banco if (grupo == "todo" or x["banco"] == grupo) and x["id"] in res]
            cache[clave] = (ids, estadisticos([res[i]["out"] for i in ids], [por_id[i][d] for i in ids]))
        return cache[clave]

    filas = []
    nombres = list(corridas) + [f"LLM:{p}" for p in ("es-en", "en-es") if any(c["config"].startswith(p) for c in corridas.values())]
    for nombre in nombres:
        par, res = salidas(nombre)
        o, d = par.split("-")
        for g in GRUPOS:
            ids, st = stats(nombre, g)
            if not ids:
                continue
            con_dig = est = real = fall = 0
            for i in ids:
                fuente = por_id[i][o]
                if re.search(r"\d", fuente):
                    con_dig += 1
                    est += alterado(fuente, res[i]["out"])[0]
                    real += not numeros_ok(fuente, res[i]["out"])
                fall += res[i]["estado"] == "fallo_seguro"
            c = corridas.get(nombre, {})
            filas.append({"corrida": nombre, "par": par, "grupo": g, "n": len(ids), "chrf": round(puntaje(st), 2),
                          "con_digitos": con_dig, "alterados_estricto": est, "alterados_real": real,
                          "sin_traducir": fall,
                          "s_seg": round(c["total_s"] / c["n"], 3) if c and g == "todo" else None,
                          "rss_pico_mb": round(c["rss_pico_mb"]) if c and g == "todo" else None})
    print(f"{'corrida':34s} {'grupo':10s} {'n':>4s} {'chrF++':>7s} {'alt':>4s} {'real':>4s} {'fallo':>5s} {'s/seg':>6s} {'RSS':>6s}")
    for f in filas:
        print(f"{f['corrida']:34s} {f['grupo']:10s} {f['n']:4d} {f['chrf']:7.2f} {f['alterados_estricto']:4d} "
              f"{f['alterados_real']:4d} {f['sin_traducir']:5d} {f['s_seg'] if f['s_seg'] is not None else '':>6} "
              f"{f['rss_pico_mb'] if f['rss_pico_mb'] is not None else '':>6}")
    comps = []
    for c in a.comp:
        na, nb = c.split("::") if "::" in c else c.split(":", 1)
        if nb == "LLM":
            nb = f"LLM:{salidas(na)[0]}"
        for g in GRUPOS:
            ia, sa = stats(na, g)
            ib, sb = stats(nb, g)
            comunes = sorted(set(ia) & set(ib))
            if not comunes:
                continue
            ka = [ia.index(i) for i in comunes]
            kb = [ib.index(i) for i in comunes]
            sa2, sb2 = sa[ka], sb[kb]
            dif = puntaje(sa2) - puntaje(sb2)
            lo, hi = boot_dif(sa2, sb2)
            comps.append({"a": na, "b": nb, "grupo": g, "n": len(comunes), "dif": round(dif, 2),
                          "ic95": [round(lo, 2), round(hi, 2)], "significativa": bool(lo > 0 or hi < 0)})
            print(f"DIF {na} - {nb} [{g}, n={len(comunes)}]: {dif:+.2f}  IC95 [{lo:+.2f}, {hi:+.2f}]"
                  f"{'  *' if (lo > 0 or hi < 0) else ''}")
    if a.json:
        Path(a.json).write_text(json.dumps({"filas": filas, "comparaciones": comps}, ensure_ascii=False, indent=1),
                                encoding="utf-8")


if __name__ == "__main__":
    main()
