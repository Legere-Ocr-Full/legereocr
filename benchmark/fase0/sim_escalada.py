"""Simulación de la escalada selectiva: `equilibrado` en todo y, en las páginas que
el propio diagnóstico marque como degradadas, el resultado de `maximo` (det_server).

Usa SOLO señales de producción (``diagnostico`` del registro de equilibrado); nunca el estrato.
Entradas: los jsonl de ``correr_legere.py --perfil P --configs legere-nivel2 --jsonl X.jsonl``.

    python -I -X utf8 benchmark/fase0/sim_escalada.py --equilibrado e.jsonl --maximo m.jsonl

Imprime (1) la descomposición de la brecha maximo-equilibrado (texto no detectado / espurio /
sustituciones en números / en letras, y exactitud de tokens numéricos) y (2) la frontera
umbral de ``prop_conf_baja`` -> CER por estrato, % de brecha recuperada y tiempo relativo
(pesimista: equilibrado + página completa de maximo; optimista: sin repetir pre ni orientación).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from rapidfuzz.distance import Levenshtein  # noqa: E402

import metricas as m  # noqa: E402
import sintetizar as sz  # noqa: E402

ESTRATOS = ("limpia", "leve", "media", "fuerte")
DIGITO = re.compile(r"\d")


def cargar(ruta: Path) -> dict[str, dict]:
    salida = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            r = json.loads(linea)
            if r.get("config", "legere-nivel2") == "legere-nivel2":
                salida[f"{r['id']}__{r['variante']}"] = r
    return salida


def cer_estratos(filas: list[dict]) -> dict[str, float]:
    res = {}
    for e in ESTRATOS + ("global",):
        g = [f for f in filas if e == "global" or f["variante"] == e]
        res[e] = sum(f["dist_c"] for f in g) / sum(f["len_c"] for f in g)
    return res


def descomponer(gt: str, ocr: str) -> tuple[dict, int, int]:
    """Ediciones (caracteres) por categoría con alineación a nivel de palabra."""
    g = " ".join(m.normalizar_lineas(gt)).split()
    o = " ".join(m.normalizar_lineas(ocr)).split()
    cat = {"no_detectado": 0, "espurio": 0, "num_sust": 0, "letra_sust": 0}
    n_num = sum(1 for w in g if DIGITO.search(w))
    ok = 0
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(g, o):
        gb, ob = g[i1:i2], o[j1:j2]
        if tag == "equal":
            ok += sum(1 for w in gb if DIGITO.search(w))
        elif tag == "delete":
            cat["no_detectado"] += sum(len(w) + 1 for w in gb)
        elif tag == "insert":
            cat["espurio"] += sum(len(w) + 1 for w in ob)
        else:
            d = Levenshtein.distance(" ".join(gb), " ".join(ob))
            cat["num_sust" if any(DIGITO.search(w) for w in gb) else "letra_sust"] += d
    return cat, n_num, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--equilibrado", type=Path, required=True)
    ap.add_argument("--maximo", type=Path, required=True)
    ap.add_argument("--fase0", type=Path, default=None,
                    help="carpeta fase0 con corpus/ (git-ignorado; útil desde un worktree)")
    a = ap.parse_args()
    if a.fase0:
        sz.AQUI = a.fase0
    corpus = sz.cargar_corpus()
    RE, RM = cargar(a.equilibrado), cargar(a.maximo)
    FE = {f["clave"]: f for f in sz.filas_config(corpus, RE)}
    FM = {f["clave"]: f for f in sz.filas_config(corpus, RM)}
    claves = sorted(FE)
    be, bm = cer_estratos([FE[k] for k in claves]), cer_estratos([FM[k] for k in claves])
    brecha = be["global"] - bm["global"]
    te = sum(RE[k]["tiempo_ms"] for k in claves)
    print(f"equilibrado CER {be}  {te/len(claves)/1000:.2f} s/pág")
    print(f"maximo      CER {bm}  {sum(RM[k]['tiempo_ms'] for k in claves)/len(claves)/1000:.2f} s/pág")

    print("\n== Descomposición de la brecha (pp de CER, equilibrado - maximo)")
    for e in ESTRATOS + ("global",):
        acc = {p: dict.fromkeys(("no_detectado", "espurio", "num_sust", "letra_sust", "n", "ok", "L", "d"), 0)
               for p in ("e", "m")}
        for k in claves:
            if e != "global" and not k.endswith("__" + e):
                continue
            gt = corpus[k.split("__")[0]]["gt"]
            gp = " ".join(m.normalizar_lineas(gt))
            for p, R in (("e", RE), ("m", RM)):
                c, n, ok = descomponer(gt, R[k]["texto"])
                for kk, v in c.items():
                    acc[p][kk] += v
                acc[p]["n"] += n
                acc[p]["ok"] += ok
                acc[p]["L"] += len(gp)
                acc[p]["d"] += Levenshtein.distance(gp, " ".join(m.normalizar_lineas(R[k]["texto"])))
        L = acc["e"]["L"]
        dif = {kk: (acc["e"][kk] - acc["m"][kk]) / L * 100 for kk in ("no_detectado", "espurio", "num_sust", "letra_sust")}
        print(f"{e:8s} brecha {(acc['e']['d']-acc['m']['d'])/L*100:5.2f} | " +
              " ".join(f"{kk} {v:5.2f}" for kk, v in dif.items()) +
              f" | números exactos {acc['e']['ok']/acc['e']['n']*100:.1f}% / {acc['m']['ok']/acc['m']['n']*100:.1f}%")

    print("\n== Escalada por umbral de prop_conf_baja (equilibrado) -> maximo")
    for u in (0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.15, 0.35):
        esc = [k for k in claves if (RE[k]["diagnostico"].get("prop_conf_baja") or 0) > u]
        s = set(esc)
        c = cer_estratos([(FM if k in s else FE)[k] for k in claves])
        t = te + sum(RM[k]["tiempo_ms"] for k in s)
        ahorro = sum(((RM[k]["diagnostico"].get("tiempos_ms") or {}).get("pre", 0)
                      + (RM[k]["diagnostico"].get("tiempos_ms") or {}).get("orientacion", 0)) for k in s)
        print(f"pcb>{u:.2f} n={len(esc):3d} CER {c['global']:.4f} "
              f"[{c['limpia']:.4f} {c['leve']:.4f} {c['media']:.4f} {c['fuerte']:.4f}] "
              f"recupera {(be['global']-c['global'])/brecha*100:5.1f}%  tiempo {t/te:.2f}x (optimista {(t-ahorro)/te:.2f}x)")


if __name__ == "__main__":
    main()
