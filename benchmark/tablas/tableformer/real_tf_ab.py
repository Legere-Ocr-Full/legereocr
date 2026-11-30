"""A/B en documentos REALES: estructura de hoy (auto) contra TableFormer ONNX (solo conteos; sin contenido).

Basado en real_consenso_ab.py. A = defecto de hoy; T = LEGERE_TABLAS_ESTRUCTURA=tableformer (consenso auto); S = slanet. Pares T/S contra A.


Mismas paginas, tres configuraciones, en un solo proceso (el contenido de las celdas solo se compara en memoria):
  A = anterior (estructura slanet, consenso siempre)
  B = nuevo defecto (estructura auto, consenso auto)
  C = estructura auto, consenso siempre (la alternativa si B quita rescates)
Por tabla (emparejadas por IoU >= 0.5 de la region en la misma pagina): aritmetica que cuadra (relaciones de total),
dudosa, etiqueta de consenso, celdas que cambian. Por documento: tiempo.
Uso: python -I -X utf8 real_consenso_ab.py --corpus --pliegos --salida s.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
CONFIGS = {"A": {"LEGERE_TABLAS_ESTRUCTURA": "auto", "LEGERE_TABLAS_CONSENSO": "auto", "LEGERE_TABLAS_TF_ESCANEO": "perezoso"},
           "T": {"LEGERE_TABLAS_ESTRUCTURA": "tableformer", "LEGERE_TABLAS_CONSENSO": "auto", "LEGERE_TABLAS_TF_ESCANEO": "perezoso"},
           # tf_auto: escaneo perezoso (TableFormer primero) y escaneo con el defecto (SLANeXt, como hoy)
           "F": {"LEGERE_TABLAS_ESTRUCTURA": "tf_auto", "LEGERE_TABLAS_CONSENSO": "auto", "LEGERE_TABLAS_TF_ESCANEO": "perezoso"},
           "D": {"LEGERE_TABLAS_ESTRUCTURA": "tf_auto", "LEGERE_TABLAS_CONSENSO": "auto", "LEGERE_TABLAS_TF_ESCANEO": "defecto"}}


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def _firma(t):
    return {(c.fila, c.columna): c.texto for c in t.celdas}


def _correr(ocr, ruta, paginas, cfg):
    os.environ.update(CONFIGS[cfg])
    t0 = time.perf_counter()
    try:
        doc = ocr.analizar(ruta, paginas=paginas, tablas=True)
    except Exception:
        return None, round(time.perf_counter() - t0, 2)
    return [list(p.tablas or []) for p in doc.paginas], round(time.perf_counter() - t0, 2)


def _resumen(tablas):
    return {"n": len(tablas), "dudosas": sum(bool(t.dudosa) for t in tablas),
            "con_aritmetica": sum(1 for t in tablas if (t.verificacion or {}).get("aritmetica")),
            "relaciones": sum(len((t.verificacion or {}).get("aritmetica") or []) for t in tablas),
            "consenso": dict(collections.Counter((t.verificacion or {}).get("consenso", "?") for t in tablas)),
            "estruct_xl": sum(1 for t in tablas if "slanext" in str((t.verificacion or {}).get("estructura", "")).lower())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="store_true")
    ap.add_argument("--pliegos", action="store_true")
    ap.add_argument("--raiz-corpus", type=Path, default=os.environ.get("LEGERE_CORPUS_REAL"), required="LEGERE_CORPUS_REAL" not in os.environ, help="por defecto, la variable de entorno LEGERE_CORPUS_REAL (corpus real A)")
    ap.add_argument("--dir-pliegos", type=Path, default=(os.path.join(os.environ["LEGERE_CORPUS_REAL_B"], "extraido") if "LEGERE_CORPUS_REAL_B" in os.environ else None), required="LEGERE_CORPUS_REAL_B" not in os.environ, help="por defecto, LEGERE_CORPUS_REAL_B/extraido (corpus real B)")
    ap.add_argument("--lista", type=Path, default=Path(__file__).resolve().parents[3] / "benchmark" / "salidas" / "piloto-tablas" / "comparacion.json")
    ap.add_argument("--paginas", type=int, default=8)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    from legereocr.api import Legere
    ocr = Legere(perfil="auto", modelos_dir=MODELOS)

    trabajos = []
    if a.corpus:
        for it in json.loads(a.lista.read_text(encoding="utf-8")):
            trabajos.append(("corpus", a.raiz_corpus / it["ruta"], slice(it["pagina"], it["pagina"] + 1)))
    if a.pliegos:
        pdfs = sorted(a.dir_pliegos.rglob("*.pdf"))
        if a.max_docs:
            pdfs = pdfs[: a.max_docs]
        trabajos += [("pliegos", p, slice(0, a.paginas)) for p in pdfs]

    acum = {g: {c: {"tablas": [], "s": 0.0, "fallos": 0} for c in CONFIGS} for g in ("corpus", "pliegos")}
    pares = {g: {c: collections.Counter() for c in ("T", "F", "D")} for g in ("corpus", "pliegos")}
    for grupo, ruta, pags in trabajos:
        res = {}
        for cfg in CONFIGS:
            r, s = _correr(ocr, ruta, pags, cfg)
            acum[grupo][cfg]["s"] += s
            if r is None:
                acum[grupo][cfg]["fallos"] += 1
            res[cfg] = r
            if r:
                acum[grupo][cfg]["tablas"] += [t for pg in r for t in pg]
        if not all(res.values()):
            continue
        for cfg in ("T", "F", "D"):
            cnt = pares[grupo][cfg]
            for pa, pn in zip(res["A"], res[cfg]):
                usados = set()
                for ta in pa:
                    mejor = max(((i, _iou(ta.region, tn.region)) for i, tn in enumerate(pn) if i not in usados),
                                key=lambda x: x[1], default=(None, 0))
                    if mejor[1] < 0.5:
                        cnt["sin_pareja"] += 1
                        continue
                    usados.add(mejor[0]); tn = pn[mejor[0]]
                    cnt["pares"] += 1
                    fa, fn = _firma(ta), _firma(tn)
                    if (ta.n_filas, ta.n_columnas) != (tn.n_filas, tn.n_columnas):
                        cnt["dims_distintas"] += 1
                    ca, cn = len(fa.get(0, "")) and 0, 0
                    claves = set(fa) | set(fn)
                    cambian = sum(1 for k in claves if fa.get(k) != fn.get(k))
                    cnt["celdas_totales"] += len(claves); cnt["celdas_cambian"] += cambian
                    cnt["tablas_con_cambio"] += int(cambian > 0)
                    aa = len((ta.verificacion or {}).get("aritmetica") or [])
                    an = len((tn.verificacion or {}).get("aritmetica") or [])
                    cnt["arit_mejor"] += int(an > aa); cnt["arit_peor"] += int(an < aa)
                    cnt["dudosa_A_no_X_si"] += int((not ta.dudosa) and tn.dudosa)
                    cnt["dudosa_A_si_X_no"] += int(ta.dudosa and not tn.dudosa)
                nuevas = len(pn) - len(usados)
                cnt["tablas_nuevas"] += nuevas
        print(grupo, ruta.name[:0], {c: round(acum[grupo][c]["s"]) for c in CONFIGS}, flush=True)
    salida = {}
    for g in acum:
        if not any(acum[g][c]["tablas"] for c in CONFIGS):
            continue
        salida[g] = {c: {"s": round(acum[g][c]["s"], 1), "fallos": acum[g][c]["fallos"], **_resumen(acum[g][c]["tablas"])}
                     for c in CONFIGS}
        for c in ("T", "F", "D"):
            salida[g][f"pares_{c}_vs_A"] = dict(pares[g][c])
    args = json.dumps(salida, ensure_ascii=False, indent=1)
    a.salida.write_text(args, encoding="utf-8")
    print(args)


if __name__ == "__main__":
    main()
