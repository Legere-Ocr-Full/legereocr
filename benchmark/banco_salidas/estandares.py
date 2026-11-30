"""Genera, para cada entrada de una carpeta, las salidas que se validan contra su estándar.

Por entrada (``SALIDA/<nombre>/``): ``fiel.pdf``, ``pdfa.pdf`` (presentable + PDF/A-2B), ``pdfa_mrc.pdf`` (presentable +
MRC-lite + PDF/A-2B), ``transcrito.pdf``, ``hocr.html``, ``alto.xml``, ``word.docx``, ``excel.xlsx`` y ``info.json``
(tiempos y errores). Sigue lo que ya existe (``--reutilizar``). La validación la hace ``validar_estandares.py``.

Uso (corrida pesada: bajo ``benchmark/con_tope.py --gb 6``):
  python -I -X utf8 benchmark/banco_salidas/estandares.py --entradas DIR --salida DIR [--solo a,b] [--reutilizar]
Variables: ``LEGERE_MODELOS`` (carpeta de modelos); ``LEGERE_REPO_PRINCIPAL`` opcional.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("LEGERE_ARENA", "0")

EXTENSIONES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SALIDAS = ("fiel.pdf", "pdfa.pdf", "pdfa_mrc.pdf", "transcrito.pdf", "hocr.html", "alto.xml", "word.docx", "excel.xlsx")


def _medir(info: dict, clave: str, f) -> None:
    t0 = time.perf_counter()
    try:
        f()
        info[clave] = {"s": round(time.perf_counter() - t0, 2)}
    except Exception as exc:  # noqa: BLE001
        info[clave] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        traceback.print_exc(limit=2)


def generar(ocr, ruta: Path, carpeta: Path, reutilizar: bool) -> dict:
    from legereocr.salidas.alto import alto
    from legereocr.salidas.hocr import hocr

    carpeta.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    falta = {s for s in SALIDAS if not (reutilizar and (carpeta / s).is_file())}
    if not falta:
        return info
    if "fiel.pdf" in falta:
        _medir(info, "fiel", lambda: ocr.pdf_buscable(ruta, carpeta / "fiel.pdf", modo="fiel"))
    if "pdfa.pdf" in falta:
        _medir(info, "pdfa", lambda: ocr.pdf_buscable(ruta, carpeta / "pdfa.pdf", modo="presentable", pdfa=True))
    if "pdfa_mrc.pdf" in falta:
        _medir(info, "pdfa_mrc", lambda: ocr.pdf_buscable(ruta, carpeta / "pdfa_mrc.pdf", modo="presentable",
                                                          mrc_lite=True, pdfa=True))
    if "transcrito.pdf" in falta:
        _medir(info, "transcrito", lambda: ocr.pdf_transcrito(ruta, carpeta / "transcrito.pdf"))
    if falta & {"hocr.html", "alto.xml"}:
        doc = {}
        _medir(info, "analisis", lambda: doc.update(d=ocr.analizar(ruta, regiones=True, tablas=True)))
        if "d" in doc:
            if "hocr.html" in falta:
                _medir(info, "hocr", lambda: (carpeta / "hocr.html").write_text(hocr(doc["d"]), "utf-8"))
            if "alto.xml" in falta:
                _medir(info, "alto", lambda: (carpeta / "alto.xml").write_text(alto(doc["d"]), "utf-8"))
    if "word.docx" in falta:
        _medir(info, "word", lambda: ocr.word(ruta, carpeta / "word.docx"))
    if "excel.xlsx" in falta:
        _medir(info, "excel", lambda: ocr.excel(ruta, carpeta / "excel.xlsx"))
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--entradas", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--solo", default="")
    ap.add_argument("--reutilizar", action="store_true")
    a = ap.parse_args()
    from legereocr import Legere
    solo = set(filter(None, a.solo.split(",")))
    rutas = sorted(p for p in a.entradas.iterdir() if p.suffix.lower() in EXTENSIONES and (not solo or p.stem in solo))
    with Legere() as ocr:
        for i, r in enumerate(rutas, 1):
            carpeta = a.salida / r.stem
            info = generar(ocr, r, carpeta, a.reutilizar)
            if info:
                previo = {}
                if (carpeta / "info.json").is_file():
                    previo = json.loads((carpeta / "info.json").read_text("utf-8"))
                previo.update(info)
                (carpeta / "info.json").write_text(json.dumps(previo, ensure_ascii=False, indent=1), "utf-8")
            errs = [k for k, v in info.items() if "error" in v]
            print(f"[{i}/{len(rutas)}] {r.name} errores={errs}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
