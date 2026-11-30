r"""Análisis por tabla de las variantes de tablas dentro de página: descomposición del error y comparación pareada.

    python benchmark\tablas_pagina\analisis.py desc  ETIQUETA            # de dónde sale lo que se pierde
    python benchmark\tablas_pagina\analisis.py comp  BASE VARIANTE [...] # pareado (ajuste+prueba juntas) con IC95
    python benchmark\tablas_pagina\analisis.py mover BASE VARIANTE       # tablas que mejoran / empeoran y por qué
Lee ``resultados/<etiqueta>_<particion>.json`` y el caché de ``correr_tp.carpeta(etiqueta)``. Solo cifras.
"""
from __future__ import annotations

import json
import pickle
import random
import re
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
for ruta in ("benchmark/markdown", "benchmark/externos"):
    sys.path.insert(0, str(RAIZ / ruta))
sys.path.insert(0, str(AQUI))
import analizar  # noqa: E402
import correr_tp  # noqa: E402
import descomponer  # noqa: E402

_GT = None


def _gt():
    global _GT
    if _GT is None:
        _GT = {p["page_info"]["image_path"]: p for p in json.loads((analizar.BASE / "OmniDocBench.json").read_text(encoding="utf8"))}
    return _GT


def filas(etiqueta: str) -> dict:
    """{(particion, imagen, k): fila} con TEDS, estructura, IoU de la mejor detección y tamaños de la tabla."""
    res = {}
    for part in ("ajuste", "prueba"):
        f = AQUI / "resultados" / f"{etiqueta}_{part}.json"
        if not f.exists():
            continue
        por_tabla = json.loads(f.read_text(encoding="utf8"))["por_tabla"]
        for n, k, caja, info in descomponer.gt_tablas(part):
            with open(correr_tp.carpeta(etiqueta) / analizar.ruta_cache(n).name, "rb") as fh:
                c = pickle.load(fh)
            e = c["pagina"].ancho / info["width"]
            cj = tuple(v * e for v in caja)
            ts = c["pagina"].tablas or []
            mejor = max(ts, key=lambda t: descomponer.iou(cj, t.region), default=None)
            i = descomponer.iou(cj, mejor.region) if mejor else 0.0
            r = por_tabla.get(f"{n}_[{k}]", {"TEDS": 0.0, "TEDS_structure_only": 0.0})
            g = [t for t in _gt()[n]["layout_dets"] if t["category_type"] == "table" and not t.get("ignore")][k]
            html = g.get("html", "")
            res[(part, n, k)] = dict(teds=r["TEDS"], est=r["TEDS_structure_only"], iou=i,
                                     gt_filas=len(re.findall("<tr", html)), gt_celdas=len(re.findall("<td", html)),
                                     filas=mejor.n_filas if mejor else 0, celdas=len(mejor.celdas) if mejor else 0,
                                     alto_gt=(caja[3] - caja[1]) / info["height"])
    return res


def comparar(a: dict, b: dict, n_boot: int = 4000, semilla: int = 7):
    claves = sorted(set(a) & set(b))
    d = [b[k]["teds"] - a[k]["teds"] for k in claves]
    rnd = random.Random(semilla)
    medias = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    return sum(d) / len(d), medias[int(0.025 * n_boot)], medias[int(0.975 * n_boot)], len(d)


def main() -> None:
    cmd, *args = sys.argv[1:]
    if cmd == "desc":
        f = filas(args[0])
        N = len(f)
        cat: dict[str, list] = {}
        for k, r in f.items():
            c = descomponer.categoria(r["iou"])
            cat.setdefault(c, []).append(r)
        print(f"{args[0]}: {N} tablas, TEDS {100*sum(r['teds'] for r in f.values())/N:.1f} estr {100*sum(r['est'] for r in f.values())/N:.1f}")
        det = estr = cont = 0.0
        for c, g in sorted(cat.items()):
            sd = sum(r["teds"] for r in g); se = sum(r["est"] for r in g)
            print(f"  {c:<26} n={len(g):<3} TEDS {100*sd/len(g):5.1f} estr {100*se/len(g):5.1f}  pierde de 100: {100*(len(g)-sd)/N:5.2f} pts")
            if c.startswith("bien"):
                estr += (len(g) - se) / N; cont += (se - sd) / N
            else:
                det += (len(g) - sd) / N
        print(f"  => puntos perdidos: deteccion {100*det:.2f}  estructura (bien recortadas) {100*estr:.2f}  contenido {100*cont:.2f}")
    elif cmd == "comp":
        base = filas(args[0])
        for v in args[1:]:
            m, lo, hi, n = comparar(base, filas(v))
            sig = "significativo" if lo > 0 or hi < 0 else "no significativo"
            print(f"{v} vs {args[0]}: {100*m:+.2f} pts [{100*lo:+.2f}, {100*hi:+.2f}] n={n} ({sig})")
    elif cmd == "mover":
        a, b = filas(args[0]), filas(args[1])
        for k in sorted(set(a) & set(b)):
            d = b[k]["teds"] - a[k]["teds"]
            if abs(d) > 0.01:
                x, y = a[k], b[k]
                print(f"{k[0][:2]} {k[1][:12]} #{k[2]} {100*d:+6.1f}  teds {100*x['teds']:.0f}->{100*y['teds']:.0f}  gt filas {x['gt_filas']} "
                      f"leidas {x['filas']}->{y['filas']}  celdas gt {x['gt_celdas']} {x['celdas']}->{y['celdas']}  iou {x['iou']:.2f}")


if __name__ == "__main__":
    main()
