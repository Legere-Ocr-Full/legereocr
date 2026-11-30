"""Quickstart (English API): OCR a scanned example PDF and write a searchable PDF.

Run:  python ejemplos/quickstart.py [path.pdf]
Needs the ONNX models in ``modelos/`` (see the README). Output goes to a temporary folder (printed at the end).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from legereocr import Legere
from legereocr.salidas import markdown

HERE = Path(__file__).resolve().parent


def main(argv: list[str]) -> int:
    pdf = Path(argv[0]) if argv else HERE / "acta_inicio_escaneada.pdf"
    out_dir = Path(tempfile.gettempdir()) / "legere_ejemplos"
    out_dir.mkdir(exist_ok=True)
    with Legere(profile="balanced", lang="es") as ocr:
        doc = ocr.analyze(pdf, pages=slice(0, 1))
        page = doc.pages[0]
        print(f"{len(page.lines)} lines; first: {page.lines[0].text!r} (confidence {page.lines[0].confidence:.2f})")
        print(markdown(doc)[:300])
        target = out_dir / f"{pdf.stem}_searchable.pdf"
        ocr.searchable_pdf(pdf, target)
    print(f"searchable PDF: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
