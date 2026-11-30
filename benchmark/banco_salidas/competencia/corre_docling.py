"""Docling (pipeline completo: layout + TableFormer + OCR de pagina completa) -> markdown, html, texto por pagina.

Docling no exporta Word/Excel/PDF buscable/hOCR/ALTO. Variables: ``DOCLING_ARTIFACTS_PATH`` (modelos), ``SALIDAS_*``.
Correr con el python del venv de Docling, bajo el tope de 8 GB.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

MOTOR = "docling"


def main() -> None:
    import os
    import importlib.metadata as im
    arte = os.environ.get("DOCLING_ARTIFACTS_PATH") or sys.exit("Falta DOCLING_ARTIFACTS_PATH")
    ids = sys.argv[1:] or None
    import torch
    torch.set_num_threads(8)
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, ImageFormatOption

    opc = PdfPipelineOptions()
    opc.do_ocr = True
    opc.artifacts_path = arte
    opc.ocr_options.force_full_page_ocr = True
    opc.table_structure_options.mode = TableFormerMode.ACCURATE
    opc.accelerator_options = AcceleratorOptions(num_threads=8, device="cpu")
    ver = im.version("docling")
    with comun.PicoRam() as ram, tempfile.TemporaryDirectory(prefix="docl_") as t:
        t0 = time.perf_counter()
        conv = DocumentConverter(format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=opc)})
        carga = round(time.perf_counter() - t0, 1)
        for pid0, ruta in comun.entradas(ids):
            for pid, png in comun.paginas_png(pid0, ruta, Path(t), dpi=200):
                if comun.ya_hecha(MOTOR, pid):
                    continue
                ram.reiniciar()
                dest = comun.carpeta_pagina(MOTOR, pid)
                t1 = time.perf_counter()
                try:
                    doc = conv.convert(str(png)).document
                    seg = round(time.perf_counter() - t1, 2)
                    (dest / "markdown.md").write_text(doc.export_to_markdown(), encoding="utf-8")
                    (dest / "html.html").write_text(doc.export_to_html(), encoding="utf-8")
                    (dest / "texto.txt").write_text(doc.export_to_text(), encoding="utf-8")
                    gen = {k: (dest / n).stat().st_size for k, n in
                           (("markdown", "markdown.md"), ("html", "html.html"), ("texto", "texto.txt"))}
                    comun.escribir_meta(MOTOR, pid, motor="Docling", version=ver,
                                        comando="DocumentConverter(ImageFormatOption: do_ocr, force_full_page_ocr, TableFormer ACCURATE, cpu 8 hilos).convert",
                                        segundos=seg, segundos_carga_modelos=carga, ram_pico_gb=ram.gb, generados=gen)
                    print(pid, seg, ram.gb, list(gen), flush=True)
                except Exception as e:
                    comun.escribir_meta(MOTOR, pid, error=f"{type(e).__name__}: {e}"[:300])
                    print(pid, "ERROR", f"{type(e).__name__}: {e}"[:100], flush=True)


if __name__ == "__main__":
    main()
