"""Parte B: corre Legere sobre los bancos de CORD y guarda, por recibo, el Documento (pickle PROPIO, solo para
re-puntuar sin re-correr el modelo), el layout-texto y el Markdown.

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/filas_correr.py \
        --raiz BANCOS --salida CARPETA --bancos aj,pr,tr [--perfil auto]

El pickle NO es un formato de intercambio: solo se lee en la misma máquina, lo escribió este script. Reanudable.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--bancos", default="aj,pr,tr")
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    import legereocr
    from legereocr import Legere
    from legereocr.salidas.layout_texto import layout_texto
    from legereocr.salidas.markdown import markdown

    print("legereocr desde", Path(legereocr.__file__).resolve().parents[1].name, flush=True)
    with Legere(perfil=a.perfil) as ocr:
        for b in a.bancos.split(","):
            dest = Path(a.salida) / b
            dest.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(sorted((Path(a.raiz) / b / "img").glob("cord*"))[: a.n], 1):
                p = dest / f"{f.stem}.pkl"
                if p.exists():
                    continue
                t0 = time.perf_counter()
                doc = ocr.analizar(f)
                seg = time.perf_counter() - t0
                pg = doc.paginas[0]
                tr = pg.transformacion
                meta = {"seg": seg, "ancho": pg.ancho, "alto": pg.alto, "rot": tr.rotacion, "deskew": tr.deskew_grados,
                        "escala": tr.escala, "invertible": tr.invertible,
                        "recibo_auto": "recibo_auto" in (pg.diagnostico or {})}
                with p.open("wb") as fh:
                    pickle.dump({"doc": doc, "meta": meta, "layout": layout_texto(doc), "md": markdown(doc)}, fh)
                if i % 20 == 0:
                    print(b, i, flush=True)
    print("fin", flush=True)


if __name__ == "__main__":
    main()
