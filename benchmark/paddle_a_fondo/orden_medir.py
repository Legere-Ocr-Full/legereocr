"""Orden de lectura con verdad (OmniDocBench, campo `order` de cada bloque): Legere contra xycut_enhanced.

Fase 1  `preparar`: arma la entrada para orden_xycut_paddle.py (venv de Paddle) con los bloques que predice
        PP-DocLayout_plus-L (postproceso de PP-StructureV3), los bloques de VERDAD (techo con layout perfecto),
        las lineas detectadas por Legere y las regiones de PP-DocBlockLayout.
Fase 2  `medir`: ordena las MISMAS lineas con cada metodo y compara con la verdad de lineas.

Verdad de lineas: cada linea detectada va al bloque de verdad que mas la cubre (>= 50 %); su rango es
(orden del bloque, y, x). Las lineas sin bloque no puntuan pero SI se ordenan (entran a los metodos).
Metricas por pagina (promedio de paginas): distancia de edicion normalizada entre la secuencia ordenada y la de
verdad (la de OmniDocBench; 0 = perfecta) y concordancia de pares (fraccion de pares de lineas en el orden
correcto; 1 = perfecta).

Metodos: y_x (base), legere (post.orden.ordenar), legere_v3 (ordenar_por_regiones con las regiones y el orden
de la red PP-DocLayoutV3, opt-in actual), paddle_l (xycut_enhanced sobre bloques L, una region), paddle_l_reg
(con regiones de PP-DocBlockLayout), paddle_gt (xycut_enhanced sobre bloques de verdad), paddle_l_legere
(orden de bloques de Paddle + XY-cut de Legere dentro de cada bloque), legere_gt_regiones (Legere dentro de los
bloques de verdad en orden de Paddle: techo del enfoque mixto).

Uso: python -I orden_medir.py preparar|medir --omni RUTA_OmniDocBench.json --imagenes CARPETA --dir DIRDATOS"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout_evaluar import L as VOCAB_L, V3 as VOCAB_V3  # noqa: E402

OMNI_A_PADDLE = {"text_block": "text", "title": "paragraph_title", "figure": "image", "table": "table",
                 "header": "header", "footer": "footer", "page_number": "number", "figure_caption": "figure_title",
                 "table_caption": "figure_title", "page_footnote": "footnote", "figure_footnote": "footnote",
                 "table_footnote": "footnote", "equation_isolated": "formula", "reference": "reference",
                 "code_txt": "algorithm", "abandon": "aside_text"}


def cobertura(linea, caja):
    ix = min(linea[2], caja[2]) - max(linea[0], caja[0])
    iy = min(linea[3], caja[3]) - max(linea[1], caja[1])
    return max(ix, 0) * max(iy, 0) / max((linea[2] - linea[0]) * (linea[3] - linea[1]), 1e-9)


def cargar(a):
    d = Path(a.dir)
    omni = json.load(open(a.omni, encoding="utf-8"))
    lineas = json.load(open(d / "lineas_omni.json", encoding="utf-8"))
    dims = json.load(open(d / "dims_omni.json", encoding="utf-8"))
    pl = {p["archivo"]: p["dets"] for p in json.load(open(d / "pred_lpipe_omni.json", encoding="utf-8"))["paginas"]}
    pr = {p["archivo"]: [x[2:6] for x in p["dets"]]
          for p in json.load(open(d / "pred_blockreg_omni.json", encoding="utf-8"))["paginas"]}
    pv3 = {p["archivo"]: p["dets"] for p in json.load(open(d / "pred_v3_omni.json", encoding="utf-8"))["paginas"]}
    paginas = []
    for p in omni:
        n = Path(p["page_info"]["image_path"]).name
        if n not in lineas:
            continue
        w, h = dims[n]
        sx, sy = w / p["page_info"]["width"], h / p["page_info"]["height"]
        gt = []
        for b in p["layout_dets"]:
            if b.get("ignore") or b["category_type"] not in OMNI_A_PADDLE or not isinstance(b.get("order"), int):
                continue
            q = b["poly"]
            gt.append({"label": OMNI_A_PADDLE[b["category_type"]], "orden": b["order"],
                       "bbox": [min(q[0], q[2], q[4], q[6]) * sx, min(q[1], q[3], q[5], q[7]) * sy,
                                max(q[0], q[2], q[4], q[6]) * sx, max(q[1], q[3], q[5], q[7]) * sy]})
        paginas.append({"archivo": n, "ancho": w, "alto": h, "origen": p["page_info"]["page_attribute"]["data_source"],
                        "lineas": lineas[n], "gt": gt, "l": pl.get(n, []), "reg": pr.get(n, []), "v3": pv3.get(n, [])})
    return paginas


def preparar(a):
    entrada = {}
    for p in cargar(a):
        bl = [{"label": VOCAB_L[int(x[0])], "bbox": x[2:6]} for x in p["l"] if int(x[0]) < len(VOCAB_L)]
        base = {"lineas": p["lineas"], "ancho": p["ancho"], "alto": p["alto"]}
        entrada[p["archivo"] + "|l"] = dict(base, bloques=bl, regiones=p["reg"])
        entrada[p["archivo"] + "|gt"] = dict(base, bloques=[{"label": g["label"], "bbox": g["bbox"]} for g in p["gt"]],
                                              regiones=None)
    out = Path(a.dir) / "entrada_orden.json"
    out.write_text(json.dumps(entrada), encoding="utf-8")
    print(len(entrada), "entradas ->", out)


# ----------------------------------------------------------------- metricas
def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def metricas(orden_pred, rango_gt):
    """orden_pred: indices de lineas evaluables en el orden predicho; rango_gt: rango verdadero por indice."""
    r = np.array([rango_gt[i] for i in orden_pred])
    n = len(r)
    if n < 2:
        return None
    ed = levenshtein(list(r), sorted(r.tolist())) / n
    sup = np.triu(np.ones((n, n), bool), 1)
    conc = float(((r[:, None] < r[None, :]) & sup).sum() / sup.sum())
    return ed, conc


def medir(a):
    from legereocr.post.orden import _xy_cut, ordenar
    from legereocr.post.orden_red import CLASES_V3, Region, ordenar_por_regiones, _region_de
    from legereocr.tipos import Linea

    paginas = cargar(a)
    pad = json.load(open(Path(a.dir) / "salida_orden.json", encoding="utf-8"))
    acum = {}
    for p in paginas:
        L = [Linea("", tuple(c), 1.0, []) for c in p["lineas"]]
        n = len(L)
        # verdad de lineas
        rango = {}
        for i, c in enumerate(p["lineas"]):
            mejor, cob = None, 0.5
            for gi, g in enumerate(p["gt"]):
                v = cobertura(c, g["bbox"])
                if v >= cob:
                    mejor, cob = gi, v
            if mejor is not None:
                rango[i] = (p["gt"][mejor]["orden"], (c[1] + c[3]) / 2, c[0])
        if len(rango) < 5:
            continue
        orden_rango = {i: k for k, i in enumerate(sorted(rango, key=lambda i: rango[i]))}
        ids = {l.caja: i for i, l in enumerate(L)}

        def idx(lineas_ordenadas):
            return [ids[l.caja] for l in lineas_ordenadas if ids[l.caja] in orden_rango]

        resultados = {}
        resultados["y_x"] = idx(sorted(L, key=lambda l: (l.caja[1], l.caja[0])))
        resultados["legere"] = idx(sorted(ordenar(L, p["ancho"], p["alto"]), key=lambda l: l.orden))
        regs_v3 = sorted([Region(CLASES_V3[int(x[0])], x[1], tuple(x[2:6]), x[6]) for x in p["v3"]
                          if x[1] >= 0.4 and int(x[0]) < len(CLASES_V3)], key=lambda r: r.orden)
        resultados["legere_v3"] = idx(sorted(ordenar_por_regiones(L, regs_v3, p["ancho"], p["alto"]), key=lambda l: l.orden))

        def desde_bloques(orden_bloques, bloques):
            """Lineas por bloque en el orden dado; dentro del bloque, (y, x). Sin bloque -> el mas cercano."""
            regs = [Region(b["label"], 1.0, tuple(b["bbox"]), k) for k, b in enumerate(bloques)]
            util = [k for k, b in enumerate(bloques) if b["label"] not in ("image", "chart", "seal")]
            if not util:
                return None
            pos = {b: k for k, b in enumerate(orden_bloques)}
            ru = [regs[k] for k in util]
            grupos = {}
            for l in L:
                grupos.setdefault(util[_region_de(l, ru)], []).append(l)
            salida = []
            for b in sorted(grupos, key=lambda b: pos.get(b, 10 ** 6)):
                salida += sorted(grupos[b], key=lambda l: (l.caja[1], l.caja[0]))
            return salida, grupos, pos, regs

        for variante, clave in (("paddle_l", "l"), ("paddle_gt", "gt")):
            sal = pad.get(p["archivo"] + "|" + clave)
            bloques = ([{"label": VOCAB_L[int(x[0])], "bbox": x[2:6]} for x in p["l"] if int(x[0]) < len(VOCAB_L)]
                       if clave == "l" else [{"label": g["label"], "bbox": g["bbox"]} for g in p["gt"]])
            for modo, etq in (("plano", variante), ("regiones", variante + "_reg")):
                if not sal or sal.get(modo) is None:
                    continue
                r = desde_bloques(sal[modo], bloques)
                if r is None:
                    continue
                resultados[etq] = idx(r[0])
                if modo == "plano":
                    rr = [Region(b["label"], 1.0, tuple(b["bbox"]), sal[modo].index(k)) for k, b in enumerate(bloques) if k in sal[modo]]
                    resultados[variante + "_legere"] = idx(sorted(ordenar_por_regiones(L, rr, p["ancho"], p["alto"]),
                                                                  key=lambda l: l.orden))
        for etq, orden in resultados.items():
            m = metricas(orden, orden_rango)
            if m:
                acum.setdefault(etq, []).append((p["origen"], *m, len(orden)))
    tabla = {}
    for etq, lst in acum.items():
        tabla[etq] = {"paginas": len(lst), "ed": float(np.mean([x[1] for x in lst])), "conc": float(np.mean([x[2] for x in lst]))}
        for origen in sorted({x[0] for x in lst}):
            s = [x for x in lst if x[0] == origen]
            tabla[etq][origen] = {"n": len(s), "ed": float(np.mean([x[1] for x in s])), "conc": float(np.mean([x[2] for x in s]))}
    Path(a.dir, "res_orden.json").write_text(json.dumps(tabla, indent=1), encoding="utf-8")
    orig = sorted({o for t in tabla.values() for o in t if isinstance(t[o], dict)})
    print("| metodo | pags | ED (menor=mejor) | concordancia | " + " | ".join(f"{o} ED" for o in orig) + " |")
    for etq, t in sorted(tabla.items(), key=lambda kv: kv[1]["ed"]):
        print(f"| {etq} | {t['paginas']} | {t['ed']:.3f} | {t['conc']:.3f} | "
              + " | ".join(f"{t[o]['ed']:.3f}" if o in t else "-" for o in orig) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fase", choices=["preparar", "medir"])
    ap.add_argument("--omni", required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    (preparar if a.fase == "preparar" else medir)(a)
