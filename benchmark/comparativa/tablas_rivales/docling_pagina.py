"""Docling (pipeline completo: layout + TableFormer + OCR) sobre las páginas de OmniDocBench: un ``.md`` por página.

Misma configuración que ``benchmark/comparativa/correr_rival.py`` (``docling``): ``PdfPipelineOptions`` por defecto,
``do_ocr`` con OCR forzado de página completa, TableFormer en el modo indicado. Las tablas se escriben como HTML
(``TableItem.export_to_html``, con rowspan/colspan), igual que Paddle PP-StructureV3 y Legere, no como tabla de
Markdown con barras (que pierde las celdas combinadas); el resto de elementos, como texto en orden de lectura.

    LEGERE_OMNI_BASE=<carpeta con images/> DOCLING_ARTIFACTS_PATH=<modelos> \\
        python -I -X utf8 docling_pagina.py --particion prueba --modo accurate --salida DIR_MD
Bajo ``benchmark/con_tope.py --gb 8``. Reanudable. Escribe ``tiempos.json`` (segundos por página, con carga).
La partición es la de ``benchmark/markdown/analizar.py``: ``prueba`` = hash sha1 del nombre con último byte impar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def paginas(base: Path, particion: str) -> list[str]:
    nombres = sorted(p.name for p in (base / "images").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    impar = lambda n: bool(hashlib.sha1(n.encode("utf8")).digest()[-1] & 1)  # noqa: E731
    return [n for n in nombres if impar(n) == (particion == "prueba")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--particion", choices=["ajuste", "prueba"], default="prueba")
    ap.add_argument("--modo", choices=["accurate", "fast"], default="accurate")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--solo-con-tabla", action="store_true", help="solo las paginas con tabla en la verdad (TEDS); sin las demas no hay conteo de tablas falsas")
    ap.add_argument("--hilos", type=int, default=8)
    a = ap.parse_args()
    base = Path(os.environ.get("LEGERE_OMNI_BASE") or sys.exit("Falta LEGERE_OMNI_BASE"))
    arte = os.environ.get("DOCLING_ARTIFACTS_PATH") or sys.exit("Falta DOCLING_ARTIFACTS_PATH")

    import torch
    torch.set_num_threads(a.hilos)
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, ImageFormatOption
    from docling_core.types.doc import PictureItem, SectionHeaderItem, TableItem, TextItem

    opc = PdfPipelineOptions()
    opc.do_ocr = True
    opc.artifacts_path = arte
    opc.ocr_options.force_full_page_ocr = True
    opc.table_structure_options.mode = TableFormerMode.ACCURATE if a.modo == "accurate" else TableFormerMode.FAST
    opc.accelerator_options = AcceleratorOptions(num_threads=a.hilos, device="cpu")
    t0 = time.perf_counter()
    conv = DocumentConverter(format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=opc)})
    a.salida.mkdir(parents=True, exist_ok=True)
    tiempos_p = a.salida / "tiempos.json"
    tiempos = json.loads(tiempos_p.read_text()) if tiempos_p.exists() else {}
    lista = paginas(base, a.particion)
    if a.solo_con_tabla:
        gt = {p["page_info"]["image_path"]: p for p in json.loads((base / "OmniDocBench.json").read_text(encoding="utf8"))}
        lista = [n for n in lista if any(t["category_type"] == "table" and not t.get("ignore") for t in gt[n]["layout_dets"])]
    if a.max:
        lista = lista[: a.max]
    for i, n in enumerate(lista):
        destino = a.salida / (Path(n).stem + ".md")
        if destino.exists():
            continue
        t1 = time.perf_counter()
        try:
            doc = conv.convert(str(base / "images" / n)).document
            partes = []
            n_tablas = 0
            for it, _ in doc.iterate_items():
                if isinstance(it, TableItem):
                    n_tablas += 1
                    partes.append(it.export_to_html(doc=doc))
                elif isinstance(it, PictureItem):
                    continue
                elif isinstance(it, TextItem) and it.text.strip():
                    partes.append(("## " if isinstance(it, SectionHeaderItem) else "") + it.text)
            destino.write_text("\n\n".join(partes), encoding="utf8")
            tiempos[n] = {"s": round(time.perf_counter() - t1, 2), "tablas": n_tablas}
        except Exception as e:  # noqa: BLE001
            destino.write_text("", encoding="utf8")
            tiempos[n] = {"s": round(time.perf_counter() - t1, 2), "tablas": 0, "error": f"{type(e).__name__}: {e}"[:200]}
        tiempos_p.write_text(json.dumps(tiempos))
        print(i + 1, len(lista), f"{tiempos[n]['s']}s", tiempos[n]["tablas"], tiempos[n].get("error", ""), flush=True)
    print("total_s", round(time.perf_counter() - t0, 1))


if __name__ == "__main__":
    main()
