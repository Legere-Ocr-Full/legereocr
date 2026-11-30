"""Inicio rápido (API en español): OCR de un PDF escaneado de ejemplo y PDF buscable.

Uso:  python ejemplos/inicio_rapido.py [ruta.pdf]
Necesita los modelos ONNX en ``modelos/`` (ver el README). La salida va a una carpeta temporal (se imprime al final).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from legereocr import Legere
from legereocr.salidas import markdown

AQUI = Path(__file__).resolve().parent


def main(argv: list[str]) -> int:
    pdf = Path(argv[0]) if argv else AQUI / "acta_inicio_escaneada.pdf"
    salidas = Path(tempfile.gettempdir()) / "legere_ejemplos"
    salidas.mkdir(exist_ok=True)
    with Legere(perfil="equilibrado", idioma="es") as ocr:
        doc = ocr.analizar(pdf, paginas=slice(0, 1))
        pagina = doc.paginas[0]
        primera = pagina.lineas[0]
        print(f"{len(pagina.lineas)} líneas; la primera: {primera.texto!r} (confianza {primera.confianza:.2f})")
        print(markdown(doc)[:300])
        destino = salidas / f"{pdf.stem}_buscable.pdf"
        ocr.pdf_buscable(pdf, destino)
    print(f"PDF buscable: {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
