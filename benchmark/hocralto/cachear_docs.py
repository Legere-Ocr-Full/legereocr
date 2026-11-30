"""Guarda (pickle) los Documentos del banco de salidas, filas legere y verdad, para iterar los escritores hOCR/ALTO sin re-correr el OCR.

  LEGERE_REPO_PRINCIPAL=<repo con modelos> python -I -X utf8 benchmark/hocralto/cachear_docs.py --banco B --salida S [--solo id,id]
Los pickles son locales (fuera del repo); no se versionan.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "banco_salidas"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--solo", default="")
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    principal = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ)
    os.environ.setdefault("LEGERE_MODELOS", str(principal / "modelos"))
    import legereocr
    assert Path(legereocr.__file__).resolve().parents[1] == RAIZ, legereocr.__file__
    import generar as G
    from legereocr import Legere, foliacion
    from legereocr.post import union_paginas
    man = json.loads((a.banco / "manifiesto.json").read_text("utf-8"))
    solo = set(filter(None, a.solo.split(",")))
    pags = [m for m in man if not solo or m["id"] in solo]
    verdades = {m["id"]: json.loads((a.banco / "verdad" / f"{m['id']}.json").read_text("utf-8")) for m in pags}
    registro = {}
    for v in verdades.values():
        vv = G.verdad_de_pagina(v, a.banco)
        if vv is not None:
            registro[str(Path(v["imagen"]).resolve())] = vv
    G.instalar_verdad(registro)
    ocr = Legere()
    try:
        for fila in ("legere", "verdad"):
            for m in pags:
                if fila == "verdad" and G.verdad_de_pagina(verdades[m["id"]], a.banco) is None:
                    continue
                dest = a.salida / "docs" / fila / f"{m['id']}.pkl"
                if dest.is_file():
                    continue
                G.ESTADO["verdad"] = fila == "verdad"
                t0 = time.perf_counter()
                doc = ocr.analizar(Path(m["imagen"]), regiones=True, tablas=True)
                foliacion.anotar_documento(doc)
                union_paginas.anotar_documento(doc)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(pickle.dumps(doc))
                print(fila, m["id"], round(time.perf_counter() - t0, 1), flush=True)
    finally:
        ocr.cerrar()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
