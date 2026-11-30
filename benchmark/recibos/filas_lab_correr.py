"""Parte B: puntúa las variantes de agrupado en filas (``filas_lab``) sobre las salidas guardadas por ``filas_correr``.

    python -I -X utf8 benchmark/recibos/filas_lab_correr.py --raiz BANCOS --corridas CARPETA --bancos aj,pr,tr \
        [--variantes base,incl,banda,curva] [--tol 0.5] [--salida res.json]

Cada banco: filas de la verdad con >= 2 elementos; tasa ``exacta`` (la fila entera en UNA línea, sin mezclar otra)
del layout-texto y del Markdown guardados, de cada variante de agrupado, y del techo (cajas de la verdad con el
texto de la verdad, mismo agrupado). IC95 pareado contra ``base``.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "recibos"))
import filas_lab as lab  # noqa: E402
import filas_puntuar as fp  # noqa: E402

from legereocr.tipos import Linea, Pagina, Transformacion  # noqa: E402


def pagina_oraculo(verdad: dict) -> Pagina:
    lineas = []
    for ln in verdad["lineas"]:
        if not ln["p"]:
            continue
        xs = [q for p in ln["p"] for q in p["q"][0::2]]
        ys = [q for p in ln["p"] for q in p["q"][1::2]]
        lineas.append(Linea(" ".join(p["t"] for p in ln["p"]), (min(xs), min(ys), max(xs), max(ys)), 1.0, []))
    return Pagina(indice=0, ancho=1000, alto=1000, lineas=lineas, transformacion=Transformacion())


LARGO = 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--corridas", required=True)
    ap.add_argument("--bancos", default="aj,pr,tr")
    ap.add_argument("--variantes", default=",".join(lab.VARIANTES))
    ap.add_argument("--tol", type=float, default=0.5)
    ap.add_argument("--salida", default="")
    ap.add_argument("--largo-min", type=int, default=1, help="3 = solo nombre y precio de cada fila (sin la cantidad)")
    a = ap.parse_args()
    variantes = a.variantes.split(",")
    todo: dict[str, dict[str, list[dict]]] = {}
    for b in a.bancos.split(","):
        V = fp.cargar_verdades(Path(a.raiz), b)
        res: dict[str, list[dict]] = {}
        for k, v in V.items():
            p = Path(a.corridas) / b / f"{k}.pkl"
            if not p.exists():
                continue
            d = pickle.loads(p.read_bytes())
            d["layout"] = "\n".join(x for x in d["layout"].split("\n") if not x.startswith("=== P"))
            pg = d["doc"].paginas[0]
            res.setdefault("md", []).append(fp.puntuar_recibo(v, d["md"], largo_min=a.largo_min))
            res.setdefault("layout", []).append(fp.puntuar_recibo(v, d["layout"], largo_min=a.largo_min))
            for var in variantes:
                res.setdefault(f"lay_{var}", []).append(fp.puntuar_recibo(v, lab.layout_variante(pg, var, a.tol), largo_min=a.largo_min))
            from legereocr.salidas.layout_texto import filas_compactas
            fc = filas_compactas(pg)
            res.setdefault("md_ticket", []).append(fp.puntuar_recibo(v, chr(10).join(fc or []), largo_min=a.largo_min))
            po = pagina_oraculo(v)
            for var in variantes:
                res.setdefault(f"techo_{var}", []).append(fp.puntuar_recibo(v, lab.layout_variante(po, var, a.tol), largo_min=a.largo_min))
        todo[b] = res
        print(f"== banco {b} ({len(res.get('md', []))} recibos)")
        base = res.get("lay_base")
        for nombre, r in res.items():
            s = fp.resumen(r)
            ic = ""
            if base is not None and nombre != "lay_base" and nombre.startswith("lay_"):
                d0, lo, hi = fp.ic_pareado(base, r)
                ic = f"  delta exacta vs lay_base {d0:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            print(f"{nombre:14} filas {s['filas']} unida {s['unida']:.3f} exacta {s['exacta']:.3f} hallada {s['hallada']:.3f} "
                  f"exacta/hallada {s['exacta_de_hallada']:.3f}{ic}")
    if a.salida:
        Path(a.salida).write_text(json.dumps(todo), encoding="utf8")


if __name__ == "__main__":
    main()
