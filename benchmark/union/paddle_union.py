"""Aplica el código REAL de PaddleX a las estructuras volcadas por ``correr.py`` (corre en el venv de Paddle).

Uso: <venv-paddle>\\Scripts\\python.exe -I paddle_union.py ESTRUCTURAS.json SALIDA.json

* Tablas: ``merge_table.can_merge_tables(pagina_previa, ultima_tabla, pagina_actual, primera_tabla)``.
* Párrafos: ``LayoutParsingPipelineV2.merge_text_across_page`` (el método no usa ``self``): hay unión cuando el
  primer bloque de texto de la página siguiente queda en el mismo grupo que el último de la anterior.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from paddlex.inference.pipelines.layout_parsing.merge_table import can_merge_tables
from paddlex.inference.pipelines.layout_parsing.pipeline_v2 import _LayoutParsingPipelineV2


def bloque(d):
    return SimpleNamespace(
        label=d["label"], bbox=d["bbox"], content=d["content"], text=d.get("text", ""),
        start_coordinate=d.get("start", d["bbox"][0]), end_coordinate=d.get("end", d["bbox"][2]),
        seg_start_coordinate=d.get("seg_start", d["bbox"][0]), seg_end_coordinate=d.get("seg_end", d["bbox"][2]),
        num_of_lines=d.get("n_lineas", 1), width=d.get("width", d["bbox"][2] - d["bbox"][0]))


def main():
    estructuras = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    salida = {}
    for clave, paginas in estructuras.items():
        pags = [[bloque(d) for d in p] for p in paginas]
        tablas, parrafos = [], []
        for i in range(1, len(pags)):
            prev_t = [b for b in pags[i - 1] if b.label == "table"]
            curr_t = [b for b in pags[i] if b.label == "table"]
            if prev_t and curr_t and can_merge_tables(pags[i - 1], prev_t[-1], pags[i], curr_t[0])[0]:
                tablas.append(i - 1)
        # los encabezados y pies no entran en el flujo de texto de Paddle
        flujo = [[b for b in p if b.label not in ("header", "footer")] for p in pags]
        fusionadas = _LayoutParsingPipelineV2.merge_text_across_page(None, flujo)
        grupos_pagina = [[getattr(b, "group_id", None) for b in p] for p in flujo]
        for i in range(1, len(flujo)):
            if flujo[i - 1] and flujo[i] and flujo[i - 1][-1].label == "text" and flujo[i][0].label == "text" \
                    and grupos_pagina[i][0] == grupos_pagina[i - 1][-1]:
                parrafos.append(i - 1)
        salida[clave] = {"tabla": tablas, "parrafo": parrafos}
    Path(sys.argv[2]).write_text(json.dumps(salida), encoding="utf-8")


main()
