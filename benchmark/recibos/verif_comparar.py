"""Verificación independiente de la ruta directa de tickets: A (apagada) contra B (encendida), INTERCALADOS por imagen.

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/verif_comparar.py \
        --lista LISTA.json --salida CARPETA [--bancos a,b] [--sin-texto]

``LISTA.json`` = ``{banco: [[id, ruta, pagina|null], ...]}`` (``pagina`` 0-based para PDF). Por elemento deja
``CARPETA/<banco>/<id>.json`` con tiempos de A y B, si B disparó, confianza media (ponderada por caracteres) de ambas
lecturas, caracteres, CER de B contra A y, si B NO disparó, si el texto es idéntico. Con ``--sin-texto`` no se guarda
ningún texto (corpus real: solo números). Los tiempos valen solo como cociente (la máquina tiene carga).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def _norm(s: str) -> str:
    return "".join(unicodedata.normalize("NFKC", s).lower().split())


def _conf(pg) -> tuple[float, int]:
    n = sum(len(ln.texto) for ln in pg.lineas)
    c = sum(ln.confianza * len(ln.texto) for ln in pg.lineas)
    return (c / n if n else 0.0), n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lista", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--bancos", default="")
    ap.add_argument("--sin-texto", action="store_true")
    a = ap.parse_args()
    import legereocr
    from legereocr import Legere
    from rapidfuzz.distance import Levenshtein

    print("legereocr desde", Path(legereocr.__file__).resolve().parents[1].name, flush=True)
    lista = json.loads(Path(a.lista).read_text(encoding="utf8"))
    os.environ["LEGERE_RECIBO_DIRECTO"] = "0"
    ocr_a = Legere()
    os.environ["LEGERE_RECIBO_DIRECTO"] = "1"
    ocr_b = Legere()
    dest = Path(a.salida)
    try:
        for banco in [b for b in a.bancos.split(",") if b] or list(lista):
            (dest / banco).mkdir(parents=True, exist_ok=True)
            n = 0
            for ident, ruta, pag in lista[banco]:
                f = dest / banco / f"{ident}.json"
                if f.exists():
                    continue
                orden = (("a", ocr_a), ("b", ocr_b))
                if n % 2:
                    orden = orden[::-1]
                r: dict = {}
                pgs = {}
                try:
                    for k, ocr in orden:
                        t = time.perf_counter()
                        doc = ocr.analizar(ruta, paginas=None if pag is None else slice(pag, pag + 1))
                        r["seg_" + k] = time.perf_counter() - t
                        pgs[k] = doc.paginas[0]
                    pa, pb = pgs["a"], pgs["b"]
                    ta, tb = "\n".join(ln.texto for ln in pa.lineas), "\n".join(ln.texto for ln in pb.lineas)
                    r["directo"] = "recibo_directo" in (pb.diagnostico or {})
                    r["conf_a"], r["chars_a"] = _conf(pa)
                    r["conf_b"], r["chars_b"] = _conf(pb)
                    na, nb = _norm(ta), _norm(tb)
                    r["cer_ab"] = Levenshtein.distance(na, nb) / max(1, len(na))
                    r["identico"] = ta == tb
                    r["orig"] = pa.origen_texto
                    r["alto"], r["ancho"] = int(pa.alto), int(pa.ancho)
                    if r["directo"]:
                        r["rasgos"] = pb.diagnostico["recibo_directo"]
                    if not a.sin_texto:
                        r["plano_a"], r["plano_b"] = ta, tb
                except Exception as exc:                      # una página rota no frena el lote
                    r["error"] = type(exc).__name__
                f.write_text(json.dumps(r, ensure_ascii=False), encoding="utf8")
                n += 1
                if n % 25 == 0:
                    print(banco, n, "/", len(lista[banco]), flush=True)
            print(banco, "listo", flush=True)
    finally:
        ocr_a.cerrar()
        ocr_b.cerrar()


if __name__ == "__main__":
    main()
