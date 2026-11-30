"""B.5: encabezados, pies y folios en OmniDocBench. Detección (P/R) de Legere y Paddle y efecto en el texto ED.

    python -I -X utf8 benchmark/sindato/margenes.py deteccion --particion prueba
    python -I -X utf8 benchmark/sindato/margenes.py efecto --particion prueba [--variantes base,v3,gt]

Entorno: ver ``omni.py`` (+ ``LEGERE_MD_CACHE=_v3``; ``LEGERE_PADDLE_LINEAS`` = carpeta con ``paddle_lineas_<particion>.json``).
Solo cifras agregadas; sin texto de documentos.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
import omni  # noqa: E402
import analizar  # noqa: E402

GT_MARGEN = {"header", "footer", "page_number", "page_footnote"}      # lo que el evaluador oficial IGNORA
PADDLE_MARGEN = {"header", "footer", "number", "footnote", "header_image", "footer_image"}
V3_MARGEN_ANTES = {"header", "footer", "number"}   # lo que medía B.5 y lo que descartaba el producto hasta oct-20
V3_MARGEN = {"header", "footer", "number", "footnote", "header_image", "footer_image"}   # lo que el banco define como ignorable (incluye footnote); el producto descarta solo md_regiones.MARGENES (sin footnote)


def _bbox(poly):
    xs, ys = poly[0::2], poly[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def _smallest(cx, cy, cajas):
    mejor, area_m = None, float("inf")
    for etq, (a, b, c, d) in cajas:
        if a <= cx <= c and b <= cy <= d and (c - a) * (d - b) < area_m:
            mejor, area_m = etq, (c - a) * (d - b)
    return mejor


def _gt(datos: Path) -> dict:
    gt = json.loads((datos / "OmniDocBench.json").read_text(encoding="utf8"))
    return {p["page_info"]["image_path"]: p for p in gt}


def _paddle(particion: str) -> dict:
    d = Path(os.environ.get("LEGERE_PADDLE_LINEAS") or analizar.BASE / "cache_md")
    f = d / f"paddle_lineas_{particion}.json"
    return json.loads(f.read_text(encoding="utf8")) if f.exists() else {}   # sin archivo (ajuste): solo Legere y la verdad


def lineas_marcadas(pagina, gt_p, pad_p, es_margen, es_folio):
    """Por línea de Legere: marca de la verdad y de cada detector (heurística, V3, Paddle)."""
    ancho_gt, alto_gt = gt_p["page_info"]["width"], gt_p["page_info"]["height"]
    fx, fy = ancho_gt / pagina.ancho, alto_gt / pagina.alto
    cajas_gt = [(d["category_type"], _bbox(d["poly"])) for d in gt_p["layout_dets"] if d.get("poly")]
    cajas_v3 = [(r.clase, tuple(r.caja)) for r in pagina.regiones or []]
    cajas_pad = [(l[0], tuple(l[1:5])) for l in (pad_p["layout"] if pad_p else [])]
    filas = []
    for ln in pagina.lineas:
        cx, cy = (ln.caja[0] + ln.caja[2]) / 2, (ln.caja[1] + ln.caja[3]) / 2
        cg = _smallest(cx * fx, cy * fy, cajas_gt)
        cv = _smallest(cx, cy, cajas_v3)
        cp = _smallest(cx * fx, cy * fy, cajas_pad) if pad_p else None
        h = es_margen(ln, pagina.alto)
        filas.append({"gt": cg in GT_MARGEN, "clase_gt": cg, "heur": h, "folio": h and es_folio(ln.texto),
                      "v3": cv in V3_MARGEN, "v3_antes": cv in V3_MARGEN_ANTES, "v3_prod": cv in V3_MARGEN - {"footnote"}, "pad": cp in PADDLE_MARGEN if pad_p else None})
    return filas


def deteccion(particion: str) -> dict:
    from legereocr.post.parrafos import es_margen, es_numero_pagina
    datos = Path(os.environ["LEGERE_OMNI_DATOS"])
    gt, pad = _gt(datos), _paddle(particion)
    tp, fp, fn = Counter(), Counter(), Counter()
    rec_clase: dict = defaultdict(Counter)
    paginas = 0
    for n in analizar.paginas_locales(particion):
        if pad and n not in pad:
            continue
        paginas += 1
        pg = analizar.cargar(n)["pagina"]
        for f in lineas_marcadas(pg, gt[n], pad.get(n), es_margen, es_numero_pagina):
            for k in ("heur", "folio", "v3_antes", "v3", "pad"):
                if f[k] and f["gt"]:
                    tp[k] += 1
                elif f[k]:
                    fp[k] += 1
                elif f["gt"]:
                    fn[k] += 1
            if f["gt"]:
                for k in ("heur", "v3_antes", "v3", "pad"):
                    rec_clase[f["clase_gt"]][k] += int(bool(f[k]))
                rec_clase[f["clase_gt"]]["n"] += 1
    r: dict = {"particion": particion, "paginas": paginas}
    for k in ("heur", "folio", "v3_antes", "v3", "pad"):
        p = tp[k] / max(1, tp[k] + fp[k])
        rc = tp[k] / max(1, tp[k] + fn[k])
        r[k] = {"tp": tp[k], "fp": fp[k], "fn": fn[k], "P": round(p, 3), "R": round(rc, 3),
                "F1": round(2 * p * rc / max(1e-9, p + rc), 3)}
    r["recall_por_clase_gt"] = {c: {k: (round(v[k] / v["n"], 3) if k != "n" else v[k]) for k in v}
                                for c, v in rec_clase.items()}
    return r


def con_regiones_diminutas(pagina, lineas_marcar):
    """Copia de la página con una región «header» del tamaño de cada línea marcada (la más pequeña gana)."""
    regs = list(pagina.regiones or [])
    if not regs:
        return pagina
    nuevas = [dataclasses.replace(regs[0], clase="header", caja=tuple(ln.caja)) for ln in lineas_marcar]
    return dataclasses.replace(pagina, regiones=regs + nuevas)


def sin_lineas(pagina, marcadas):
    """Copia de la página sin las líneas marcadas (se quitan antes de armar los párrafos)."""
    import copy
    ids = {id(ln) for ln in marcadas}
    copia = copy.copy(pagina)
    copia.lineas = [ln for ln in pagina.lineas if id(ln) not in ids]
    return copia


def efecto(particion: str, variantes: list[str]) -> dict:
    from legereocr.post.parrafos import es_margen, es_numero_pagina
    import variantes as var
    datos = Path(os.environ["LEGERE_OMNI_DATOS"])
    gt, pad = _gt(datos), _paddle(particion)
    nombres = [n for n in analizar.paginas_locales(particion) if n in pad or not pad]
    tr = omni.trabajo()
    salida = {}
    for v in variantes:
        sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
        import evaluador_aislado
        d = evaluador_aislado.carpeta_pred_unica(tr / "pred", f"{v}_{particion[:2]}")
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for n in nombres:
            pg = analizar.cargar(n)["pagina"]
            fn = var.reg_base
            if v in ("v3", "v3_antes", "v3_prod"):
                from legereocr.salidas import md_regiones
                md_regiones.MARGENES = frozenset(V3_MARGEN if v == "v3" else (V3_MARGEN - {"footnote"} if v == "v3_prod" else V3_MARGEN_ANTES))
                fn = var.reg_sin_margen
            elif v != "base":
                f = lineas_marcadas(pg, gt[n], pad.get(n), es_margen, es_numero_pagina)
                pg = sin_lineas(pg, [ln for ln, fl in zip(pg.lineas, f) if fl[v]])
            (d / (Path(n).stem + ".md")).write_text(fn(pg, n), encoding="utf8")
        r = omni.evaluar(f"mar_{v}_{particion}", d, nombres)
        salida[v] = r
        print(f"{v:<8} {particion} n={r['paginas']} texto={r['texto']:.4f} orden={r['orden']:.4f}", flush=True)
    base = salida.get("base")
    if base:
        for v, r in salida.items():
            if v != "base":
                m, lo, hi = omni.bootstrap_pareado(base["texto_pagina"], r["texto_pagina"])
                print(f"  {v} - base (texto): {m:+.4f} IC95 [{lo:+.4f}, {hi:+.4f}]")
    return salida


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["deteccion", "efecto"])
    ap.add_argument("--particion", choices=["ajuste", "prueba"], required=True)
    ap.add_argument("--variantes", default="base,v3_antes,v3,gt,pad")
    a = ap.parse_args()
    (AQUI / "resultados").mkdir(exist_ok=True)
    if a.modo == "deteccion":
        r = deteccion(a.particion)
        print(json.dumps(r, indent=1, ensure_ascii=False))
        (AQUI / "resultados" / f"margenes_deteccion_{a.particion}.json").write_text(json.dumps(r, indent=1), encoding="utf8")
    else:
        s = efecto(a.particion, a.variantes.split(","))
        (AQUI / "resultados" / f"margenes_efecto_{a.particion}.json").write_text(
            json.dumps({k: {"texto": v["texto"], "orden": v["orden"], "paginas": v["paginas"]} for k, v in s.items()}, indent=1),
            encoding="utf8")


if __name__ == "__main__":
    main()
