"""Por página, los rasgos baratos de la imagen que llega a la compuerta de tickets y su decisión a varios lados.

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/compuerta_filtros_datos.py \
        (--lista LISTA.json | --raiz CARPETA_CORPUS) --salida SALIDA.jsonl [--lados 800,640,576,480]

``LISTA.json`` = ``{banco: [[id, ruta], ...]}``. Con ``--raiz`` recorre PDF e imágenes (solo ids numéricos en la salida,
nunca nombres). Lee con la API normal (``workers=1``) y envuelve ``Legere._recibo_directo``: en cada página que llega a la
compuerta guarda forma, forma, DPI, diagnóstico de ``pre``, giro, y los rasgos de caja + decisión a cada lado. La lectura
sigue su camino normal. Solo números; la salida va a carpetas gitignoradas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--lista")
    g.add_argument("--raiz")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--lados", default="800,640,576,480")
    ap.add_argument("--bancos", default="")
    a = ap.parse_args()
    import legereocr
    from legereocr import Legere, recibo_auto
    from legereocr.motores.giro import cobertura_tinta, detectar_reducido

    print("legereocr desde", Path(legereocr.__file__).resolve().parents[1], flush=True)
    lados = [int(x) for x in a.lados.split(",") if x]
    if a.lista:
        lista = json.loads(Path(a.lista).read_text(encoding="utf8"))
        sel = [b for b in a.bancos.split(",") if b] or list(lista)
        trabajos = [(b, i, r) for b in sel for i, r in lista[b]]
    else:
        docs = sorted(p for p in Path(a.raiz).rglob("*") if p.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png"))
        trabajos = [("real", str(i), p) for i, p in enumerate(docs)]

    ocr = Legere(workers=1)
    original = ocr._recibo_directo
    registros: list[dict] = []

    def envoltorio(cruda, base, hotwords, detector, previo):
        img = previo[0]
        reg: dict = {"pag": int(cruda.indice), "alto": int(img.shape[0]), "ancho": int(img.shape[1]), "dpi": int(base.get("dpi_efectivo") or 0),
                     "giro": {k: v for k, v in (previo[2] or {}).items() if isinstance(v, (bool, int, float, str))},
                     "angulo": int(previo[1]),
                     "diag": {k: v for k, v in previo[4].items() if isinstance(v, (bool, int, float))},
                     "cob": cobertura_tinta(img), "pasa_vieja": recibo_auto.pasa_filtros_baratos(*img.shape[:2])}
        por_lado = {}
        for lado in lados:
            t = time.perf_counter()
            cajas = detectar_reducido(detector, img, lado)
            seg = time.perf_counter() - t
            r = recibo_auto.rasgos_geometria(cajas, img.shape[0], img.shape[1])
            por_lado[str(lado)] = {"r": {k: round(float(v), 4) for k, v in r.items()},
                                   "ticket": bool(recibo_auto.es_ticket_geometria(r)), "seg": round(seg, 4)}
        reg["lados"] = por_lado
        registros.append(reg)
        return original(cruda, base, hotwords, detector, previo)

    ocr._recibo_directo = envoltorio
    out = Path(a.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf8") as f:
        for banco, ident, ruta in trabajos:
            registros.clear()
            try:
                doc = ocr.analizar(ruta)
            except Exception as exc:
                f.write(json.dumps({"banco": banco, "id": ident, "error": type(exc).__name__}) + "\n")
                continue
            # cada página que llegó a la compuerta deja un registro (en orden); las demás no
            for pg_i, pg in enumerate(doc.paginas):
                f.write(json.dumps({"banco": banco, "id": ident, "pag": pg_i, "directo": "recibo_directo" in (pg.diagnostico or {}),
                                    "n_regs": len(registros)}) + "\n")
            for reg in registros:
                f.write(json.dumps({"banco": banco, "id": ident, "reg": reg}) + "\n")
            n += 1
            if n % 25 == 0:
                print(n, "/", len(trabajos), flush=True)
                f.flush()
    ocr.cerrar()
    print("fin", n, flush=True)


if __name__ == "__main__":
    main()
