"""A.6: ¿cuántas páginas nativas de un conjunto de PDF reales pasan a OCR por la guarda de fuentes sin Unicode?

    python -I -X utf8 benchmark/sindato/fuentes_conteo.py CARPETA_DE_PDF [--max 600]

Solo imprime CONTEOS (páginas, nativas con y sin guarda, documentos afectados); nunca nombres ni texto.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("--max", type=int, default=600, help="páginas máximas")
    a = ap.parse_args()
    from legereocr.ingesta import pdf as m
    paginas = nat_sin = nat_con = docs = docs_afectados = 0
    for ruta in sorted(a.carpeta.rglob("*.pdf")):
        if paginas >= a.max:
            break
        docs += 1
        antes = despues = 0
        try:
            os.environ[m.VAR_CAPA_SIN_UNICODE] = "1"
            antes = sum(1 for c in m.iterar_paginas_pdf(ruta, paginas=slice(0, 20)) if c.texto_nativo is not None)
            os.environ[m.VAR_CAPA_SIN_UNICODE] = "0"
            lista = list(m.iterar_paginas_pdf(ruta, paginas=slice(0, 20)))
            despues = sum(1 for c in lista if c.texto_nativo is not None)
            paginas += len(lista)
        except Exception:
            continue
        nat_sin += antes
        nat_con += despues
        docs_afectados += antes != despues
    print(f"documentos={docs} paginas={paginas} nativas_sin_guarda={nat_sin} nativas_con_guarda={nat_con} "
          f"paginas_a_ocr_por_la_guarda={nat_sin - nat_con} documentos_afectados={docs_afectados}")


if __name__ == "__main__":
    main()
