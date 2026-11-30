"""Ordena bloques de layout con el xycut_enhanced REAL de PaddleX (3.7.2), como lo arma pipeline_v2.py.
Correr en <venv-paddle>.

Entrada JSON: {archivo: {"bloques": [{"label": str, "bbox": [x0,y0,x1,y1]}], "lineas": [[x0,y0,x1,y1]],
                         "regiones": [[x0,y0,x1,y1]] | null, "ancho": int, "alto": int}}
Salida JSON: {archivo: {"plano": [indices de bloques en orden], "regiones": [...] | null}}
 - plano: una sola region (la pagina), como PP-StructureV3 con use_region_detection=False.
 - regiones: con las regiones de PP-DocBlockLayout; los bloques se asignan por solape 'small' > 0.6 con
   crecimiento de la caja de la region (pipeline_v2.py:526-600); los que sobran (cabeceras, pies, sin region)
   forman una region suplementaria. Simplificacion: no se reproduce shrink_supplement_region_bbox.
text_line_height/width y num_of_lines de cada bloque salen de las lineas detectadas que caen dentro (>= 50 %)."""
import json
import sys
from pathlib import Path

import numpy as np
from paddlex.inference.pipelines.layout_parsing.layout_objects import LayoutBlock, LayoutRegion
from paddlex.inference.pipelines.layout_parsing.setting import BLOCK_LABEL_MAP, REGION_SETTINGS
from paddlex.inference.pipelines.layout_parsing.utils import (
    calculate_minimum_enclosing_bbox,
    calculate_overlap_ratio,
)
from paddlex.inference.pipelines.layout_parsing.xycut_enhanced import xycut_enhanced

MASK = (BLOCK_LABEL_MAP["unordered_labels"] + BLOCK_LABEL_MAP["header_labels"]
        + BLOCK_LABEL_MAP["footer_labels"])


def cobertura(linea, caja):
    ix = min(linea[2], caja[2]) - max(linea[0], caja[0])
    iy = min(linea[3], caja[3]) - max(linea[1], caja[1])
    area = max((linea[2] - linea[0]) * (linea[3] - linea[1]), 1e-9)
    return max(ix, 0) * max(iy, 0) / area


def construir_bloque(b, i, lineas):
    blk = LayoutBlock(label=b["label"], bbox=b["bbox"])
    blk.orig = i
    dentro = [l for l in lineas if cobertura(l, b["bbox"]) >= 0.5]
    if dentro and b["label"] not in ("image", "chart", "seal", "table"):
        blk.text_line_height = float(np.mean([l[3] - l[1] for l in dentro]))
        blk.text_line_width = float(np.mean([l[2] - l[0] for l in dentro]))
        blk.num_of_lines = len(dentro)
    return blk


def ordenar(bloques, lineas, regiones, ancho, alto):
    objs = [construir_bloque(b, i, lineas) for i, b in enumerate(bloques)]
    if regiones is None:
        grupos = [(list(range(len(objs))), [0, 0, ancho, alto])]
    else:
        regs = sorted(regiones, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
        libres = set(range(len(objs)))
        grupos = []
        for r in regs:
            m = [i for i in libres if bloques[i]["label"] not in MASK
                 and calculate_overlap_ratio(r, bloques[i]["bbox"], mode="small") > REGION_SETTINGS["match_block_overlap_ratio_threshold"]]
            if m:
                vieja = []
                while len(vieja) != len(m):
                    vieja = list(m)
                    nueva = calculate_minimum_enclosing_bbox([bloques[i]["bbox"] for i in vieja])
                    m = [i for i in libres if bloques[i]["label"] not in MASK
                         and calculate_overlap_ratio(nueva, bloques[i]["bbox"], mode="small") > REGION_SETTINGS["match_block_overlap_ratio_threshold"]]
                libres -= set(m)
                grupos.append((m, [int(v) for v in nueva]))
        if libres:
            sup = calculate_minimum_enclosing_bbox([bloques[i]["bbox"] for i in libres])
            grupos.append((sorted(libres), [int(v) for v in sup]))
    regiones_obj = [LayoutRegion(bbox=np.array(bb).astype(int), blocks=[objs[i] for i in idx]) for idx, bb in grupos if idx]
    if not regiones_obj:
        return []
    cajas_pagina = np.array([r.bbox for r in regiones_obj])
    pagina = LayoutRegion(bbox=np.array([cajas_pagina[:, 0].min(), cajas_pagina[:, 1].min(),
                                         cajas_pagina[:, 2].max(), cajas_pagina[:, 3].max()]).astype(int),
                          blocks=regiones_obj)
    salida = []
    for region in xycut_enhanced(pagina):
        for blk in xycut_enhanced(region):
            salida.append(blk.orig)
    return salida


def main():
    entrada = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out, fallos = {}, 0
    for arch, p in entrada.items():
        r = {}
        for modo, regs in (("plano", None), ("regiones", p.get("regiones"))):
            if modo == "regiones" and regs is None:
                r[modo] = None
                continue
            try:
                r[modo] = [int(i) for i in ordenar(p["bloques"], p["lineas"], regs, p["ancho"], p["alto"])]
            except Exception as e:  # noqa: BLE001 - se cuenta y se informa
                fallos += 1
                r[modo] = None
                r["error_" + modo] = f"{type(e).__name__}: {e}"[:200]
        out[arch] = r
    Path(sys.argv[2]).write_text(json.dumps(out), encoding="utf-8")
    print(len(out), "paginas;", fallos, "fallos")


main()
