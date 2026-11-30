"""Pasa SOLO la compuerta (sin leer) por TODAS las páginas de un corpus y cuenta disparos y casi-disparos.

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/verif_compuerta_corpus.py \
        --raiz CARPETA --salida R.json [--max-pags 0]

Recorre PDF e imágenes; las páginas con texto nativo se saltan (la ruta directa no las toca). Aproxima la compuerta real:
no aplica la orientación previa. Guarda SOLO números por página (ids numéricos, sin nombres ni texto): rasgos, qué criterios
fallan y, para las que disparan, ``[doc, página]`` por índice para releerlas después con ``verif_comparar.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def criterios(r: dict) -> list[str]:
    from legereocr import recibo_auto as ra
    f = []
    if not ra.DIR_MIN_CAJAS <= r["cajas"] <= ra.DIR_MAX_CAJAS:
        f.append("cajas")
    if not ra.DIR_MIN_COBERTURA <= r["cobertura"] <= ra.DIR_MAX_COBERTURA:
        f.append("cobertura")
    if r["cortas"] < ra.DIR_MIN_CORTAS:
        f.append("cortas")
    if r["derecha"] < ra.DIR_MIN_DERECHA:
        f.append("derecha")
    if r["ancho_texto"] < ra.DIR_MIN_ANCHO:
        f.append("ancho")
    if not ra.DIR_X_CENTRO[0] <= r["centro_x"] <= ra.DIR_X_CENTRO[1]:
        f.append("centro")
    if r["alto_ancho"] < ra.DIR_MIN_ALTO_ANCHO:
        f.append("vertical")
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--max-pags", type=int, default=0)
    a = ap.parse_args()
    from legereocr import Legere, ingesta, recibo_auto
    from legereocr.motores.giro import detectar_reducido

    ocr = Legere()
    detector, _, _ = ocr._asegurar_motores()
    docs = sorted(p for p in Path(a.raiz).rglob("*") if p.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png"))
    out = []
    t0 = time.perf_counter()
    for di, p in enumerate(docs):
        n = 0
        try:
            for cruda in ingesta.iterar_paginas(p):
                if cruda.texto_nativo:
                    out.append({"doc": di, "pag": n, "nativa": True})
                else:
                    img = cruda.cargar_imagen()
                    reg = {"doc": di, "pag": n, "nativa": False, "lado": int(max(img.shape[:2]))}
                    if max(img.shape[:2]) >= recibo_auto.LADO_MINIMO:
                        r = recibo_auto.rasgos_geometria(detectar_reducido(detector, img, recibo_auto.LADO_COMPUERTA), img.shape[0], img.shape[1])
                        reg.update({k: round(float(v), 3) for k, v in r.items()})
                        reg["falla"] = criterios(r)
                        reg["dispara"] = recibo_auto.es_ticket_geometria(r)
                    out.append(reg)
                n += 1
                if a.max_pags and n >= a.max_pags:
                    break
        except Exception as exc:
            out.append({"doc": di, "error": type(exc).__name__})
        if di % 5 == 0:
            print(di, "/", len(docs), round(time.perf_counter() - t0), "s", flush=True)
            Path(a.salida).write_text(json.dumps(out), encoding="utf8")
    Path(a.salida).write_text(json.dumps(out), encoding="utf8")
    ocr.cerrar()
    ev = [r for r in out if "falla" in r]
    print("docs", len(docs), "págs", len(out), "nativas", sum(r.get("nativa", False) for r in out), "evaluadas", len(ev),
          "disparos", sum(r["dispara"] for r in ev), "falla solo 1 criterio", sum(len(r["falla"]) == 1 for r in ev),
          "errores", sum("error" in r for r in out))


if __name__ == "__main__":
    main()
