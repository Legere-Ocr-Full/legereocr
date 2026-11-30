"""Compara, imagen a imagen e INTERCALADO en el mismo proceso, la ruta directa de tickets apagada (``A``) y encendida (``B``).

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/compuerta_comparar.py \
        --lista LISTA.json --salida CARPETA [--bancos gt,xfund,...]

``LISTA.json`` = ``{banco: [[id, ruta], ...]}``. Deja ``CARPETA/{A,B}/<banco>/<id>.json`` con ``plano`` (texto en orden),
``seg`` y, en B, ``directo`` (la compuerta disparó). Resumen por banco: páginas que dispararon, salida idéntica en las
que NO dispararon (debe ser todas) y cociente de tiempos B/A en las que no dispararon (el costo de la compuerta).
Tiempos con carga de la máquina: solo valen como cociente.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lista", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--bancos", default="")
    ap.add_argument("--solo-b", action="store_true", help="solo la ruta encendida: cuenta qué páginas disparan (sin comparar salidas)")
    a = ap.parse_args()
    import legereocr
    from legereocr import Legere

    print("legereocr desde", Path(legereocr.__file__).resolve().parents[1].name, flush=True)
    lista = json.loads(Path(a.lista).read_text(encoding="utf8"))
    os.environ["LEGERE_RECIBO_DIRECTO"] = "0"
    ocr_a = Legere()
    os.environ["LEGERE_RECIBO_DIRECTO"] = "1"
    ocr_b = Legere()
    dest = Path(a.salida)
    try:
        for banco in [b for b in a.bancos.split(",") if b] or list(lista):
            for k in "AB":
                (dest / k / banco).mkdir(parents=True, exist_ok=True)
            n = 0
            for ident, ruta in lista[banco]:
                fa, fb = dest / "A" / banco / f"{ident}.json", dest / "B" / banco / f"{ident}.json"
                if fb.exists() and (a.solo_b or fa.exists()):
                    continue
                orden = ((ocr_a, fa, False), (ocr_b, fb, True))
                if a.solo_b:
                    orden = orden[1:]
                elif n % 2:
                    orden = orden[::-1]
                for ocr, f, es_b in orden:
                    t = time.perf_counter()
                    doc = ocr.analizar(ruta)
                    seg = time.perf_counter() - t
                    pg = doc.paginas[0]
                    reg = {"plano": "\n".join(ln.texto for ln in pg.lineas), "seg": seg,
                           "directo": "recibo_directo" in (pg.diagnostico or {})}
                    f.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf8")
                n += 1
            print(banco, "listo", flush=True)
    finally:
        ocr_a.cerrar()
        ocr_b.cerrar()
    if a.solo_b:
        for banco in [b for b in a.bancos.split(",") if b] or list(lista):
            fs = [json.loads(f.read_text(encoding="utf8"))["directo"] for f in sorted((dest / "B" / banco).glob("*.json"))]
            print(f"{banco}: {len(fs)} páginas, disparó {sum(fs)}")
        return
    for banco in [b for b in a.bancos.split(",") if b] or list(lista):
        dis = idem = tot = 0
        ra = []
        for fa in sorted((dest / "A" / banco).glob("*.json")):
            fb = dest / "B" / banco / fa.name
            if not fb.exists():
                continue
            ja, jb = json.loads(fa.read_text(encoding="utf8")), json.loads(fb.read_text(encoding="utf8"))
            tot += 1
            if jb["directo"]:
                dis += 1
            else:
                idem += ja["plano"] == jb["plano"]
                ra.append(jb["seg"] / max(ja["seg"], 1e-9))
        no = tot - dis
        print(f"{banco}: {tot} páginas, disparó {dis}, sin disparar idénticas {idem}/{no}, "
              f"B/A mediana (sin disparar) {statistics.median(ra) if ra else float('nan'):.3f}")


if __name__ == "__main__":
    main()
