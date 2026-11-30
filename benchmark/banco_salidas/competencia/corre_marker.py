"""Marker (marker-pdf de PyPI, CPU, sin LLM) -> markdown y html por pagina. Licencia GPL/OpenRAIL: SOLO para medir el techo.

Correr con el python del venv de Marker, bajo el tope de 8 GB, con ``TORCH_DEVICE=cpu``.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

MOTOR = "marker"


def main() -> None:
    import importlib.metadata as im
    ids = sys.argv[1:] or None
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered
    ver = im.version("marker-pdf")
    with comun.PicoRam() as ram, tempfile.TemporaryDirectory(prefix="mark_") as t:
        t0 = time.perf_counter()
        modelos = create_model_dict(device="cpu")
        conv_md = PdfConverter(artifact_dict=modelos, config={"output_format": "markdown", "disable_image_extraction": True})
        conv_html = PdfConverter(artifact_dict=modelos, config={"output_format": "html", "disable_image_extraction": True})
        carga = round(time.perf_counter() - t0, 1)
        for pid0, ruta in comun.entradas(ids):
            for pid, png in comun.paginas_png(pid0, ruta, Path(t), dpi=200):
                if comun.ya_hecha(MOTOR, pid):
                    continue
                ram.reiniciar()
                dest = comun.carpeta_pagina(MOTOR, pid)
                try:
                    t1 = time.perf_counter()
                    md, _, _ = text_from_rendered(conv_md(str(png)))
                    seg = round(time.perf_counter() - t1, 2)
                    (dest / "markdown.md").write_text(md, encoding="utf-8")
                    gen = {"markdown": (dest / "markdown.md").stat().st_size}
                    try:
                        ht, _, _ = text_from_rendered(conv_html(str(png)))
                        (dest / "html.html").write_text(ht, encoding="utf-8")
                        gen["html"] = (dest / "html.html").stat().st_size
                    except Exception as e:
                        gen["html_error"] = type(e).__name__
                    comun.escribir_meta(MOTOR, pid, motor="Marker", version=ver,
                                        comando="PdfConverter(output_format markdown|html, cpu, sin LLM)(png)",
                                        segundos=seg, segundos_nota="solo la pasada de markdown", segundos_carga_modelos=carga,
                                        ram_pico_gb=ram.gb, generados=gen)
                    print(pid, seg, ram.gb, list(gen), flush=True)
                except Exception as e:
                    comun.escribir_meta(MOTOR, pid, error=f"{type(e).__name__}: {e}"[:300])
                    print(pid, "ERROR", f"{type(e).__name__}: {e}"[:100], flush=True)


if __name__ == "__main__":
    main()
