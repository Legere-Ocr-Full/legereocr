"""A/B en documentos REALES de las mejoras de tablas (ajuste al OCR, partir filas, reglas finas): solo conteos.

Un solo OCR por pagina; las tablas se extraen con tres politicas sobre la misma imagen:
  A = anterior (LEGERE_TABLAS_AJUSTE=0, LEGERE_TABLAS_PARTIR_FILAS=0, reglas finas apagadas)
  B = nuevo defecto (ajuste + partir filas)
  C = B + LEGERE_TABLAS_REGLAS_FINAS=1
Por tabla (pareja por IoU >= 0.5 en la pagina): dudosa, dimensiones, celdas que cambian. Con ``--cambiadas RUTA.json`` guarda
(en RUTA, FUERA del repo) donde estan las tablas que cambian, para mirarlas. Nunca escribe contenido en la salida.

Uso: LEGERE_CORPUS_REAL_B=... python -I -X utf8 benchmark/tablas/real_tabsal_ab.py --pliegos --salida s.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
POLITICAS = {"A": {"LEGERE_TABLAS_AJUSTE": "0", "LEGERE_TABLAS_PARTIR_FILAS": "0", "LEGERE_TABLAS_REGLAS_FINAS": "0"},
             "B": {"LEGERE_TABLAS_AJUSTE": "1", "LEGERE_TABLAS_PARTIR_FILAS": "1", "LEGERE_TABLAS_REGLAS_FINAS": "0"},
             "C": {"LEGERE_TABLAS_AJUSTE": "1", "LEGERE_TABLAS_PARTIR_FILAS": "1", "LEGERE_TABLAS_REGLAS_FINAS": "1"}}


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def _firma(t):
    return {(c.fila, c.columna): c.texto for c in t.celdas}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pliegos", action="store_true")
    ap.add_argument("--corpus", action="store_true")
    ap.add_argument("--raiz-corpus", type=Path, default=os.environ.get("LEGERE_CORPUS_REAL"))
    ap.add_argument("--dir-pliegos", type=Path, default=(Path(os.environ["LEGERE_CORPUS_REAL_B"]) / "extraido"
                                                          if "LEGERE_CORPUS_REAL_B" in os.environ else None))
    ap.add_argument("--lista", type=Path, default=Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ)
                    / "benchmark" / "salidas" / "piloto-tablas" / "comparacion.json")
    ap.add_argument("--paginas", type=int, default=8)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--cambiadas", type=Path)
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    from legereocr.api import Legere
    from legereocr.tablas import extraer_tablas

    ocr = Legere(perfil="auto", modelos_dir=MODELOS)
    por_pagina: dict[int, dict] = {}

    def adjuntar(self, pagina, imagen, layout=None):
        res = {}
        for pol, env in POLITICAS.items():
            os.environ.update(env)
            try:
                res[pol] = list(extraer_tablas(pagina, imagen, modelos_dir=self._modelos_dir, perfil=self._perfil))
            except Exception:
                res[pol] = None
        por_pagina[id(pagina)] = res
        pagina.tablas = res["B"] or []
    ocr.__class__._adjuntar_tablas = adjuntar

    trabajos = []
    if a.corpus:
        for it in json.loads(a.lista.read_text(encoding="utf-8")):
            trabajos.append(("corpus", a.raiz_corpus / it["ruta"], slice(it["pagina"], it["pagina"] + 1)))
    if a.pliegos:
        pdfs = sorted(a.dir_pliegos.rglob("*.pdf"))
        trabajos += [("pliegos", p, slice(0, a.paginas)) for p in (pdfs[: a.max_docs] if a.max_docs else pdfs)]

    cnt = {g: {p: collections.Counter() for p in POLITICAS} for g in ("corpus", "pliegos")}
    cambiadas = []
    for k, (grupo, ruta, pags) in enumerate(trabajos):
        por_pagina.clear()
        try:
            doc = ocr.analizar(ruta, paginas=pags, tablas=True)
        except Exception:
            cnt[grupo]["B"]["fallos"] += 1
            continue
        for pg in doc.paginas:
            res = por_pagina.get(id(pg)) or {}
            if not all(res.get(p) is not None for p in POLITICAS):
                continue
            for pol in POLITICAS:
                c = cnt[grupo][pol]
                c["tablas"] += len(res[pol]); c["dudosas"] += sum(bool(t.dudosa) for t in res[pol])
            for pol in ("B", "C"):
                c = cnt[grupo][pol]
                usadas = set()
                for ta in res["A"]:
                    mejor = max(((i, _iou(ta.region, tn.region)) for i, tn in enumerate(res[pol]) if i not in usadas),
                                key=lambda x: x[1], default=(None, 0))
                    if mejor[1] < 0.5:
                        c["sin_pareja"] += 1
                        continue
                    usadas.add(mejor[0]); tn = res[pol][mejor[0]]
                    c["pares"] += 1
                    fa, fn = _firma(ta), _firma(tn)
                    cambio = fa != fn
                    c["cambian"] += int(cambio)
                    c["dims_distintas"] += int((ta.n_filas, ta.n_columnas) != (tn.n_filas, tn.n_columnas))
                    c["dudosa_si_a_no"] += int(ta.dudosa and not tn.dudosa)
                    c["dudosa_no_a_si"] += int((not ta.dudosa) and tn.dudosa)
                    if cambio and a.cambiadas:
                        cambiadas.append({"grupo": grupo, "doc": k, "pagina": pg.indice, "pol": pol,
                                          "dims_A": [ta.n_filas, ta.n_columnas], "dims_N": [tn.n_filas, tn.n_columnas],
                                          "dudosa_A": bool(ta.dudosa), "dudosa_N": bool(tn.dudosa),
                                          "consenso_A": (ta.verificacion or {}).get("consenso"),
                                          "consenso_N": (tn.verificacion or {}).get("consenso")})
                c["nuevas"] += len(res[pol]) - len(usadas)
        if k % 10 == 0:
            print(k, len(trabajos), flush=True)
    salida = {g: {p: dict(v) for p, v in d.items()} for g, d in cnt.items() if any(d[p] for p in d)}
    a.salida.write_text(json.dumps(salida, indent=1), encoding="utf-8")
    if a.cambiadas:
        a.cambiadas.write_text(json.dumps(cambiadas, indent=1), encoding="utf-8")
    print(json.dumps(salida, indent=1))


if __name__ == "__main__":
    main()
