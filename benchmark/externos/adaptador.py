"""Adaptador Legere -> benchmarks externos (OmniDocBench, olmOCR-bench).

Usa solo la API pública: ``Legere.analizar(ruta, tablas=True)`` y ``salidas.markdown.markdown_pagina``.
Ajustes propios del adaptador (no tocan la librería):
- El Markdown de Legere escapa ``<``, ``>`` y ``[`` para que sea seguro al renderizarse; un benchmark compara
  texto, no lo renderiza, así que se deshace el escape (``&lt;`` -> ``<``, ``\\[`` -> ``[``).
- Con ``tablas_html=True`` cada tabla en pipes se sustituye por su ``<table>`` HTML (la verdad-terreno de
  OmniDocBench es HTML, y el HTML conserva rowspan/colspan que las pipes pierden).
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path


def abrir_legere(perfil: str = "maximo"):
    """Instancia de Legere con RAM plana (la máquina de medición tiene otras cargas)."""
    os.environ.setdefault("LEGERE_ARENA", "0")
    from legereocr import Legere
    return Legere(perfil)


def _desescapar(md: str) -> str:
    return md.replace("&lt;", "<").replace("&gt;", ">").replace("\\[", "[")


def _sin_vallas(md: str) -> str:
    """Quita las vallas ``` (bloques monoespaciados que Legere usa para conservar la maqueta) y colapsa espacios."""
    lineas = [re.sub(r"[ \t]{2,}", " ", l).strip() for l in md.splitlines() if not l.strip().startswith("```")]
    return "\n".join(lineas)


def pagina_a_markdown(pagina, tablas_html: bool = False, sin_vallas: bool = False) -> str:
    from legereocr.salidas.markdown import markdown_pagina
    md = markdown_pagina(pagina)
    if tablas_html:
        for tabla in getattr(pagina, "tablas", None) or []:
            try:
                en_pipes, en_html = tabla.markdown(), tabla.html()
            except Exception:  # noqa: BLE001 - una tabla rara no tumba la página
                continue
            if en_pipes and en_html and en_pipes in md:
                md = md.replace(en_pipes, en_html, 1)
    if sin_vallas:
        md = _sin_vallas(md)
    return _desescapar(md).strip() + "\n"


def convertir(legere, ruta: str | Path, tablas: bool = True, tablas_html: bool = False,
              sin_vallas: bool = False):
    """Devuelve ``(lista_de_markdown_por_pagina, segundos, errores)`` de un archivo."""
    t0 = time.perf_counter()
    doc = legere.analizar(ruta, tablas=tablas)
    mds = [pagina_a_markdown(p, tablas_html, sin_vallas) for p in doc.paginas]
    errores = [p.diagnostico["error"] for p in doc.paginas if (p.diagnostico or {}).get("error")]
    return mds, time.perf_counter() - t0, errores


def rasterizar_pdf(ruta: str | Path, destino: str | Path, dpi: int = 200) -> list[Path]:
    """Renderiza un PDF a PNG (para medir el OCR puro, sin la capa de texto nativa)."""
    import pypdfium2 as pdfium
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    salida = []
    pdf = pdfium.PdfDocument(str(ruta))
    try:
        for i in range(len(pdf)):
            png = destino / f"{Path(ruta).stem}_{i + 1}.png"
            pdf[i].render(scale=dpi / 72).to_pil().convert("RGB").save(png)
            salida.append(png)
    finally:
        pdf.close()
    return salida
