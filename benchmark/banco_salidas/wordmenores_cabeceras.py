"""Cabeceras oscuras de tabla en el Word (frente 1 de ``RESULTADOS-wordmenores-oct25.md``).

Para cada imagen de una carpeta (tablas recortadas con cabecera oscura) escribe el Word con el pipeline actual y mide:
el relleno (``w:shd``) y el color de letra de las celdas de la fila 0, y el CER de la cabecera (renglones OCR cuyo
centro cae en la banda oscura) contra la verdad (celdas de la verdad dentro de esa banda).
Las variables ``LEGERE_*`` van en el entorno (así se compara cada variante).

    python -I -X utf8 benchmark/banco_salidas/wordmenores_cabeceras.py --entrada CARPETA --verdad v.json --salida DIR --resultados r.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(os.environ.get("LEGERE_PAQUETE") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def _lev(a: str, b: str) -> int:
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def banda_oscura(gris) -> int:
    """Alto (px) de la banda oscura superior: filas contiguas desde arriba con >= 30 % de píxeles oscuros."""
    h = 0
    for y in range(gris.shape[0]):
        if float((gris[y] < 120).mean()) >= 0.30:
            h = y + 1
        elif y > h + 6:
            break
    return h


def analizar_docx(ruta: Path) -> dict:
    from docx import Document
    from docx.oxml.ns import qn

    d = Document(str(ruta))
    res = {"tablas": len(d.tables), "fila0": []}
    if not d.tables:
        return res
    for c in d.tables[0].rows[0].cells:
        tc = c._tc.tcPr
        shd = tc.find(qn("w:shd")) if tc is not None else None
        fill = shd.get(qn("w:fill")) if shd is not None else ""
        colores = set()
        for p in c.paragraphs:
            for r in p.runs:
                if r.font.color is not None and r.font.color.rgb is not None:
                    colores.add(str(r.font.color.rgb))
        res["fila0"].append({"texto": c.text.strip(), "fill": fill or "", "color_letra": sorted(colores)})
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", type=Path, required=True)
    ap.add_argument("--verdad", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--resultados", type=Path, required=True)
    a = ap.parse_args()
    from legereocr import Legere

    verdad = json.loads(a.verdad.read_text("utf-8"))
    a.salida.mkdir(parents=True, exist_ok=True)
    lg = Legere()
    out = {}
    for img in sorted(a.entrada.glob("*.png")):
        gris = cv2.imdecode(np.fromfile(str(img), np.uint8), cv2.IMREAD_GRAYSCALE)
        banda = banda_oscura(gris)
        dest = a.salida / (img.stem + ".docx")
        doc = lg.word(img, dest)
        pag = doc.paginas[0]
        sx = gris.shape[1] / max(1, pag.ancho)
        ocr = "".join(_norm(ln.texto) for ln in sorted(pag.lineas, key=lambda l: (l.caja[1], l.caja[0]))
                      if (ln.caja[1] + ln.caja[3]) / 2 * sx < banda)
        gt = "".join(_norm(c["t"]) for c in sorted(verdad[img.stem]["cells"], key=lambda c: (c["bbox"][1], c["bbox"][0]))
                     if c["bbox"][3] < banda + 2)
        cer = _lev(ocr, gt) / max(1, len(gt)) if gt else None
        out[img.stem] = {"banda_px": banda, "gt_header": gt, "ocr_header": ocr, "cer_header": cer,
                         "docx": analizar_docx(dest)}
        print(img.stem, banda, None if cer is None else round(cer, 3), flush=True)
    a.resultados.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
