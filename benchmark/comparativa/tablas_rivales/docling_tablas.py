"""Docling TableFormer (modos ``accurate`` y ``fast``) sobre tablas RECORTADAS: mismas 60 tablas por banco.

La imagen ES la tabla (sin layout), como ``medir_paddle.py --motor v2`` y ``medir_externos.py --modo region``. Se llama
al ``TableStructureModel`` de Docling por su método para recortes (``_do_prediction_on_image_to_table``) con el recuadro
de toda la imagen y, como texto, las líneas de RapidOCR con los modelos y parámetros que Docling usa por defecto
(PP-OCRv6 small, backend torch: lo que resuelve su OCR automatico en un venv sin onnxruntime). Salida: jsonl con ``html_pred`` (se puntúa aparte con ``puntuar.py``).

    LEGERE_MUESTRAS=... DOCLING_ARTIFACTS_PATH=... python -I -X utf8 docling_tablas.py --modo accurate --salida a.jsonl
Bajo ``benchmark/con_tope.py --gb 8``. Entorno: ``docling==2.142.0``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402


def _pico():
    import psutil
    p = psutil.Process()
    est = {"pico": 0}
    fin = threading.Event()

    def bucle():
        while not fin.is_set():
            try:
                est["pico"] = max(est["pico"], p.memory_info().rss + sum(h.memory_info().rss for h in p.children(recursive=True)))
            except Exception:
                pass
            fin.wait(0.2)
    threading.Thread(target=bucle, daemon=True).start()
    return est, fin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["accurate", "fast"], required=True)
    ap.add_argument("--bancos", nargs="+", default=comun.BANCOS)
    ap.add_argument("--muestras", default=None)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--escala", default="auto")
    ap.add_argument("--sin-matching", action="store_true", help="do_cell_matching=False (texto por el respaldo)")
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    muestras = comun.carpeta_muestras(a.muestras)
    arte = os.environ.get("DOCLING_ARTIFACTS_PATH")
    if not arte:
        sys.exit("Falta DOCLING_ARTIFACTS_PATH (carpeta con docling-project--docling-models y RapidOcr).")
    arte = Path(arte)

    import cv2
    import torch
    torch.set_num_threads(a.hilos)
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import Cluster
    from docling.datamodel.pipeline_options import RapidOcrOptions, TableFormerMode, TableStructureOptions
    from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel
    from docling.models.stages.table_structure.table_structure_model import TableStructureModel
    from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel
    from docling_core.types.doc.page import BoundingRectangle, TextCell
    from PIL import Image

    acc = AcceleratorOptions(num_threads=a.hilos, device="cpu")
    est, fin = _pico()
    t0 = time.perf_counter()
    modo = TableFormerMode.ACCURATE if a.modo == "accurate" else TableFormerMode.FAST
    tsm = TableStructureModel(True, arte, TableStructureOptions(mode=modo, do_cell_matching=not a.sin_matching), acc)
    ocr = RapidOcrModel(True, arte, RapidOcrOptions(backend="torch"), acc)
    carga = round(time.perf_counter() - t0, 1)

    ya = comun.hechos(a.salida)
    with a.salida.open("a", encoding="utf-8") as fh:
        for banco in a.bancos:
            lista = comun.items(muestras, banco)
            if a.max:
                lista = lista[: a.max]
            for it in lista:
                if (banco, it["id"]) in ya:
                    continue
                img = comun.preparar(comun.cargar_imagen(muestras, banco, it["id"]), a.escala)
                h, w = img.shape[:2]
                reg = {"motor": f"docling-{a.modo}", "banco": banco, "id": it["id"], "particion": it["particion"]}
                t1 = time.perf_counter()
                try:
                    r = ocr.reader(img)
                    cells = []
                    if r is not None and r.boxes is not None:
                        for ix, (bx, tx, sc) in enumerate(zip(r.boxes.tolist(), r.txts, r.scores)):
                            rect = BoundingBox.from_tuple(coord=(bx[0][0], bx[0][1], bx[2][0], bx[2][1]), origin=CoordOrigin.TOPLEFT)
                            cells.append(TextCell(index=ix, text=tx, orig=tx, confidence=sc, from_ocr=True,
                                                  rect=BoundingRectangle.from_bounding_box(rect)))
                    reg["n_celdas_ocr"] = len(cells)
                    cl = Cluster(id=0, label=DocItemLabel.TABLE,
                                 bbox=BoundingBox(l=0, t=0, r=w, b=h, coord_origin=CoordOrigin.TOPLEFT), cells=cells)
                    tabla = tsm._do_prediction_on_image_to_table(
                        table_image=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), table_cluster=cl, page_no=0)
                    celdas = [(c.start_row_offset_idx, c.start_col_offset_idx, c.row_span, c.col_span, c.text)
                              for c in tabla.table_cells]
                    reg.update(detectada=bool(celdas), n_tablas=1, filas=tabla.num_rows, columnas=tabla.num_cols)
                    if celdas:
                        reg["html_pred"] = comun.celdas_a_html(celdas, tabla.num_rows, tabla.num_cols)
                except Exception as e:  # noqa: BLE001
                    reg.update(detectada=False, error=f"{type(e).__name__}: {e}"[:200])
                reg["s"] = round(time.perf_counter() - t1, 2)
                reg["html_gt"] = it["html"]
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                print(banco, it["id"][:24], reg.get("filas"), reg.get("columnas"), f"{reg['s']}s", reg.get("error", ""), flush=True)
    fin.set()
    print("carga_s", carga, "ram_pico_gb", round(est["pico"] / 2**30, 2))


if __name__ == "__main__":
    main()
