"""¿Cuánto se pierde por lo que la compuerta NO deja pasar? Fuerza la ruta directa en TODAS las imágenes de la lista.

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/verif_forzado.py \
        --lista LISTA.json --salida CARPETA

``LISTA.json`` = ``[[id, ruta], ...]``. Parchea ``es_ticket_geometria`` y los filtros baratos para que siempre digan sí
(solo laboratorio) y guarda ``CARPETA/<id>.json`` con el texto leído y el tiempo; se puntúa contra la verdad con
``verif_puntuar_wr.py``-style y se compara con la lectura normal ya hecha por ``verif_comparar.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lista", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    os.environ["LEGERE_RECIBO_DIRECTO"] = "1"
    from legereocr import Legere, recibo_auto

    recibo_auto.es_ticket_geometria = lambda r: True
    recibo_auto.pasa_filtros_baratos = lambda alto, ancho: True
    dest = Path(a.salida)
    dest.mkdir(parents=True, exist_ok=True)
    ocr = Legere()
    try:
        for ident, ruta in json.loads(Path(a.lista).read_text(encoding="utf8")):
            f = dest / f"{ident}.json"
            if f.exists():
                continue
            t = time.perf_counter()
            try:
                pg = ocr.analizar(ruta).paginas[0]
                reg = {"plano": "\n".join(ln.texto for ln in pg.lineas), "seg": time.perf_counter() - t,
                       "directo": "recibo_directo" in (pg.diagnostico or {})}
            except Exception as exc:
                reg = {"error": type(exc).__name__}
            f.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf8")
    finally:
        ocr.cerrar()


if __name__ == "__main__":
    main()
