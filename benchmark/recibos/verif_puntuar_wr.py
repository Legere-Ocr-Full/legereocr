"""Puntúa A/B de ``verif_comparar.py`` sobre WildReceipt (SROIE-like, banco de PRUEBA fresco) con IC95 pareado.

    python -I -X utf8 benchmark/recibos/verif_puntuar_wr.py --res CARPETA/wr --test RUTA/test.txt

Verdad: las anotaciones de caja (texto sin espacios). ``alf`` = fracción de anotaciones (sin ``Ignore``) cuyo texto
alfanumérico aparece literal en la salida; ``difusa`` = media de ``partial_ratio`` (tolerante a 1-2 caracteres);
``alf_val`` = igual que ``alf`` solo con etiquetas de valor (nombre, dirección, fecha, producto, precio, total...).
Estratos: ``chico`` (la verdad ocupa < 40 % de la imagen: ticket pequeño en una foto grande), ``largo`` (alto/ancho >= 2),
``peq`` (lado < 600: la compuerta no actúa), ``dispara`` (B disparó).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa" / "vlm_api"))
import comun  # noqa: E402

VALOR = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23}


def _al(s: str) -> str:
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", s).lower())


def puntuar(plano: str, anot: list[dict]) -> dict:
    from rapidfuzz import fuzz
    o = _al(plano)
    v = [(a["label"], _al(a["text"])) for a in anot if a["label"] != 0]
    v = [(l, t) for l, t in v if len(t) >= 2]
    if not v:
        return {}
    ex = [t in o for _, t in v]
    vv = [t in o for l, t in v if l in VALOR]
    di = [fuzz.partial_ratio(t, o) / 100.0 for _, t in v]
    return {"alf": sum(ex) / len(ex), "alf_val": sum(vv) / len(vv) if vv else None, "difusa": statistics.fmean(di)}


def resumen(nombre: str, filas: list[dict], clave: str) -> None:
    f = [r for r in filas if r.get(clave + "_a") is not None and r.get(clave + "_b") is not None]
    if not f:
        return
    a, b = [r[clave + "_a"] for r in f], [r[clave + "_b"] for r in f]
    d = comun.ic95_pareado(b, a)
    print(f"  {nombre:10s} {clave:8s} n={len(f):3d} A={statistics.fmean(a):.3f} B={statistics.fmean(b):.3f} "
          f"d={d.get('dif', float('nan')):+.4f} [{d.get('lo', float('nan')):+.4f}, {d.get('hi', float('nan')):+.4f}] "
          f"{'S' if d.get('signif') else 'ns'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    verdad = [json.loads(x) for x in Path(a.test).read_text(encoding="utf8").splitlines() if x.strip()]
    filas = []
    for fr in sorted(Path(a.res).glob("wr*.json")):
        k = int(fr.stem[2:])
        r = json.loads(fr.read_text(encoding="utf8"))
        if "error" in r:
            continue
        d = verdad[k]
        h, w = d["height"], d["width"]
        xs = [c for an in d["annotations"] for c in an["box"][0::2]]
        ys = [c for an in d["annotations"] for c in an["box"][1::2]]
        frac = (max(xs) - min(xs)) * (max(ys) - min(ys)) / (h * w) if xs else 1.0
        sa, sb = puntuar(r["plano_a"], d["annotations"]), puntuar(r["plano_b"], d["annotations"])
        if not sa:
            continue
        fila = {"id": fr.stem, "dispara": r["directo"], "chico": frac < 0.40, "largo": h / w >= 2.0,
                "peq": max(h, w) < 600, "seg_a": r["seg_a"], "seg_b": r["seg_b"], "h": h, "w": w, "identico": r["identico"]}
        for m in ("alf", "alf_val", "difusa"):
            fila[m + "_a"], fila[m + "_b"] = sa[m], sb[m]
        filas.append(fila)
    estratos = {"todo": lambda r: True, "dispara": lambda r: r["dispara"], "no_dispara": lambda r: not r["dispara"],
                "lado>=600": lambda r: not r["peq"], "chico": lambda r: r["chico"],
                "chico&>=600": lambda r: r["chico"] and not r["peq"], "largo": lambda r: r["largo"],
                "peq<600": lambda r: r["peq"], "vert&>=600&grande": lambda r: not r["peq"] and r["h"] >= r["w"] and not r["chico"]}
    for nom, fn in estratos.items():
        sub = [r for r in filas if fn(r)]
        print(nom, len(sub))
        for m in ("alf", "alf_val", "difusa"):
            resumen(nom, sub, m)
    ndis = [r for r in filas if not r["dispara"]]
    print("no disparan e idénticos:", sum(r["identico"] for r in ndis), "/", len(ndis))
    if a.json:
        Path(a.json).write_text(json.dumps(filas), encoding="utf8")


if __name__ == "__main__":
    main()
