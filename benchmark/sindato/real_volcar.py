"""Vuelca, de un corpus real de PDF (SOLO LECTURA), las líneas que la capa nativa entrega por página.

    python -I -X utf8 benchmark/sindato/real_volcar.py CARPETA SALIDA.json [--raiz ARBOL] [--max-paginas 20]

``--raiz`` elige el árbol de código (p. ej. una copia de otra rama) para comparar antes/después. La SALIDA contiene
texto real: va fuera del repo (gitignorada); lo que se versiona son solo los conteos de ``real_comparar.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--raiz", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--max-paginas", type=int, default=20)
    a = ap.parse_args()
    sys.path.insert(0, str(a.raiz))
    sys.dont_write_bytecode = True
    import legereocr
    from legereocr import api
    from legereocr.ingesta import pdf as m
    print("codigo:", "propio" if Path(legereocr.__file__).resolve().is_relative_to(a.raiz.resolve()) else "AJENO")
    salida = []
    for d, ruta in enumerate(sorted(a.carpeta.rglob("*.pdf"))):
        try:
            crudas = list(m.iterar_paginas_pdf(ruta, paginas=slice(0, a.max_paginas)))
        except Exception:
            continue
        import pypdfium2
        try:
            doc = pypdfium2.PdfDocument(str(ruta))
        except Exception:
            doc = None
        for c in crudas:
            if c.texto_nativo is None or not getattr(c, "lineas_nativas", None):
                continue
            try:
                pag = api._pagina_nativa(c, {})
            except Exception:
                continue
            salida.append({"doc": d, "pag": c.indice, "rot": (doc[c.indice].get_rotation() if doc is not None else 0),
                           "lineas": [ln.texto for ln in pag.lineas],
                           "cajas": [[round(v, 1) for v in ln.caja] for ln in pag.lineas]})
    a.salida.write_text(json.dumps(salida), encoding="utf-8")
    print("paginas nativas:", len(salida))


if __name__ == "__main__":
    main()
