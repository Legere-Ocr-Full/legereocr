"""A/B INTERCALADO del filtro de hojas Carta/A4 de la compuerta de tickets (``LEGERE_COMPUERTA_PAPEL``).

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/compuerta_papel_ab.py \
        (--lista LISTA.json | --raiz CARPETA) --salida R.json [--bancos a,b]

Por documento corre A (filtro apagado: la compuerta detecta siempre) y B (encendido), alternando quién va primero. Compara por
página la ruta (``recibo_directo`` en el diagnóstico), el texto y las cajas (redondeadas a 0.01 px) y suma segundos.
Cuenta las páginas donde B ya no corre la detección de la compuerta. Solo números: ids numéricos, ningún nombre ni texto.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def huella(pg) -> tuple[str, str]:
    texto = "\n".join(ln.texto for ln in pg.lineas)
    cajas = json.dumps([[round(float(v), 2) for v in ln.caja] if hasattr(ln, "caja") and ln.caja is not None else []
                        for ln in pg.lineas])
    return hashlib.sha256(texto.encode("utf8")).hexdigest()[:16], hashlib.sha256(cajas.encode("utf8")).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--lista")
    g.add_argument("--raiz")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--bancos", default="")
    a = ap.parse_args()
    import legereocr
    from legereocr import Legere, recibo_auto

    print("legereocr desde", Path(legereocr.__file__).resolve().parents[1], flush=True)
    if a.lista:
        lista = json.loads(Path(a.lista).read_text(encoding="utf8"))
        trabajos = [(b, i, r) for b in ([x for x in a.bancos.split(",") if x] or list(lista)) for i, r in lista[b]]
    else:
        docs = sorted(p for p in Path(a.raiz).rglob("*") if p.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png"))
        trabajos = [("real", str(i), p) for i, p in enumerate(docs)]

    ocr = Legere(workers=1)
    llamadas = {"n": 0}
    original = ocr._recibo_directo

    def cuenta(cruda, base, hotwords, detector, previo):
        llamadas["n"] += 1
        img = previo[0]
        llamadas["det"] = llamadas.get("det", 0) + int(recibo_auto.pasa_filtros_baratos(img.shape[0], img.shape[1]))
        return original(cruda, base, hotwords, detector, previo)

    ocr._recibo_directo = cuenta
    res: dict[str, dict] = {}
    for k, (banco, ident, ruta) in enumerate(trabajos):
        corridas = {}
        for modo in (("0", "1") if k % 2 == 0 else ("1", "0")):
            os.environ["LEGERE_COMPUERTA_PAPEL"] = modo
            llamadas["n"] = llamadas["det"] = 0
            t = time.perf_counter()
            try:
                doc = ocr.analizar(ruta)
                pgs = [(("recibo_directo" in (p.diagnostico or {})), *huella(p)) for p in doc.paginas]
                err = None
            except Exception as exc:
                pgs, err = [], type(exc).__name__
            corridas[modo] = {"seg": time.perf_counter() - t, "pgs": pgs, "err": err, "gate": llamadas["n"], "con_det": llamadas["det"]}
        A, B = corridas["0"], corridas["1"]
        r = res.setdefault(banco, {"docs": 0, "pags": 0, "ruta_igual": 0, "texto_igual": 0, "cajas_igual": 0, "dir_A": 0, "dir_B": 0,
                                   "gate_A": 0, "det_A": 0, "det_B": 0, "seg_A": [], "seg_B": [], "err_dif": 0})
        r["docs"] += 1
        r["err_dif"] += int(A["err"] != B["err"])
        r["seg_A"].append(A["seg"]); r["seg_B"].append(B["seg"])
        r["gate_A"] += A["gate"]; r["det_A"] += A["con_det"]; r["det_B"] += B["con_det"]
        if len(A["pgs"]) != len(B["pgs"]):
            r["err_dif"] += 1
            continue
        for pa, pb in zip(A["pgs"], B["pgs"]):
            r["pags"] += 1
            r["ruta_igual"] += pa[0] == pb[0]; r["texto_igual"] += pa[1] == pb[1]; r["cajas_igual"] += pa[2] == pb[2]
            r["dir_A"] += pa[0]; r["dir_B"] += pb[0]
        if k % 20 == 0:
            print(k, "/", len(trabajos), flush=True)
    ocr.cerrar()
    out = {}
    for b, r in res.items():
        sa, sb = sum(r.pop("seg_A")), sum(r.pop("seg_B"))
        r.update(seg_A=round(sa, 2), seg_B=round(sb, 2), cociente_B_A=round(sb / sa, 4) if sa else None)
        out[b] = r
        print(b, r, flush=True)
    Path(a.salida).write_text(json.dumps(out, indent=1), encoding="utf8")
    print("fin", flush=True)


if __name__ == "__main__":
    main()
