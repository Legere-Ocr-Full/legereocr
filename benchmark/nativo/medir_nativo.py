"""Comparación Legere vs PyMuPDF en páginas PDF NATIVAS (con capa de texto), sin GT.

Dos mitades; este script cubre ambas y NO escribe contenido de documentos:

* ``--pdfs RUTA...`` / ``--dir DIR``: PDFs reales (solo lectura). Por página nativa mide
  completitud, adyacencia de pares horizontales (ver abajo), tablas y crashes.
* ``--sintetico``: banco con verdad (``benchmark/nativo/sintetico.py``).

El script corre en DOS intérpretes porque PyMuPDF vive en un venv aparte (nunca en
``.venv``): ``--motor legere`` (venv del repo) y ``--motor mupdf`` (venv aparte) escriben un
JSON de salidas por página (texto/markdown/campos/tablas, fuera del repo, nunca versionado)
y ``--comparar`` los junta y calcula las métricas, que sí son solo conteos.

Métrica de orden sin GT: la geometría de referencia sale de las palabras de PyMuPDF
(cajas), independiente del orden en que cada salida las emite. Se agrupan en filas visuales
(centro-y dentro de 0.5 alto) y cada par de palabras CONSECUTIVAS de una fila separadas por
menos de 1.5 alto es un «par horizontal» (etiqueta→valor en formularios, celda→celda en
tablas). Es contiguo en una salida si el bigrama de tokens (último token de la palabra
izquierda, primero de la derecha) aparece en la secuencia de tokens de la salida. «Pares de
etiqueta» = los que arrancan en una palabra terminada en «:».
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
_TOK = re.compile(r"[^\W_]+", re.UNICODE)


def tokens(texto: str) -> list[str]:
    return _TOK.findall(unicodedata.normalize("NFKC", texto).lower())


# ------------------------------ motores ------------------------------

def _paginas_legere(ruta: Path, maxp: int, tablas: bool) -> list[dict]:
    sys.path.insert(0, str(RAIZ))
    from legereocr import Legere
    from legereocr.salidas.markdown import markdown_pagina
    from legereocr.post import lineas_confiables
    from legereocr.ingesta.pdf import iterar_paginas_pdf
    out = []
    try:
        nativas = [c.indice for c in iterar_paginas_pdf(ruta, paginas=slice(0, maxp))
                   if c.texto_nativo is not None]
    except Exception as exc:
        return [{"crash": f"{type(exc).__name__}"}]
    if not nativas:
        return []
    paginas_doc = []
    t0 = time.perf_counter()
    try:
        with Legere() as lg:
            for i in nativas:     # solo las nativas: sin OCR de páginas escaneadas
                paginas_doc += lg.analizar(ruta, paginas=slice(i, i + 1), tablas=tablas).paginas
    except Exception as exc:  # crash de documento
        return [{"crash": f"{type(exc).__name__}"}]
    dt = time.perf_counter() - t0

    class _Doc:
        paginas = paginas_doc
    doc = _Doc
    for p in doc.paginas:
        if p.origen_texto != "nativo":
            out.append({"i": p.indice, "nativa": False})
            continue
        try:
            md = markdown_pagina(p)
            err = None
        except Exception as exc:
            md, err = "", f"{type(exc).__name__}"
        out.append({
            "i": p.indice, "nativa": True,
            "texto": "\n".join(l.texto for l in lineas_confiables(p) if l.texto),
            "markdown": md, "crash": err,
            "n_campos": len(p.campos or []),
            "campos": [[c.etiqueta, c.valor] for c in (p.campos or [])],
            "n_bloques": len(p.bloques or []),
            "n_tablas": len(getattr(p, "tablas", None) or []),
            "tablas_celdas": [[[c.fila, c.columna, c.texto] for c in t.celdas]
                              for t in (getattr(p, "tablas", None) or [])],
            "t_doc_s": dt / max(1, len(doc.paginas)),
        })
    return out


def _paginas_mupdf(ruta: Path, maxp: int, tablas: bool) -> list[dict]:
    import pymupdf
    out = []
    try:
        doc = pymupdf.open(str(ruta))
    except Exception as exc:
        return [{"crash": f"{type(exc).__name__}"}]
    if doc.needs_pass:
        return [{"crash": "cifrado"}]
    for i in range(min(len(doc), maxp)):
        try:
            pg = doc[i]
        except Exception as exc:
            out.append({"i": i, "crash": f"{type(exc).__name__}", "texto": "", "palabras": [],
                        "n_tablas": 0, "tablas_md": []})
            continue
        reg: dict = {"i": i}
        t0 = time.perf_counter()
        try:
            reg["texto"] = pg.get_text("text", sort=True)
            reg["palabras"] = [[w[0], w[1], w[2], w[3], w[4]] for w in pg.get_text("words")]
        except Exception as exc:
            reg["texto"], reg["palabras"], reg["crash"] = "", [], f"{type(exc).__name__}"
        try:
            ts = pg.find_tables().tables
            reg["n_tablas"] = len(ts)
            reg["tablas_celdas"] = [[[r, c, v] for r, fila in enumerate(t.extract())
                                     for c, v in enumerate(fila) if v] for t in ts]
            md = []
            for t in ts:
                try:
                    md.append(t.to_markdown())
                except Exception:
                    pass
            reg["tablas_md"] = md
        except Exception as exc:
            reg["n_tablas"], reg["tablas_md"], reg["tablas_celdas"] = 0, [], []
            reg["crash_tablas"] = f"{type(exc).__name__}"
        reg["t_s"] = time.perf_counter() - t0
        out.append(reg)
    return out


# ------------------------------ métricas ------------------------------

def pares_horizontales(palabras: list) -> list[tuple[str, str, bool]]:
    """[(tok_izq, tok_der, es_etiqueta)] de palabras consecutivas de una fila visual."""
    ws = [w for w in palabras if tokens(w[4]) and w[3] > w[1]]
    ws.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    filas: list[list] = []
    for w in ws:
        cy = (w[1] + w[3]) / 2
        if filas:
            f = filas[-1]
            fy = sum((x[1] + x[3]) / 2 for x in f) / len(f)
            fh = sum(x[3] - x[1] for x in f) / len(f)
            if abs(cy - fy) <= 0.5 * fh:
                f.append(w)
                continue
        filas.append([w])
    pares = []
    for f in filas:
        f.sort(key=lambda w: w[0])
        for a, b in zip(f, f[1:]):
            alto = max(a[3] - a[1], b[3] - b[1])
            if b[0] - a[2] <= 1.5 * alto:
                pares.append((tokens(a[4])[-1], tokens(b[4])[0],
                              a[4].rstrip().endswith(":")))
    return pares


def _bigramas(toks: list[str]) -> set[tuple[str, str]]:
    return set(zip(toks, toks[1:]))


def recall(ref: list[str], salida: list[str]) -> tuple[int, int]:
    cr, cs = collections.Counter(ref), collections.Counter(salida)
    return sum(min(v, cs[k]) for k, v in cr.items()), sum(cr.values())


def metricas_pagina(ref_palabras: list, ref_pdfium: str, salidas: dict[str, str]) -> dict:
    ref_m = [t for w in ref_palabras for t in tokens(w[4])]
    ref_p = tokens(ref_pdfium)
    pares = pares_horizontales(ref_palabras)
    res = {"n_tokens_mupdf": len(ref_m), "n_pares": len(pares),
           "n_pares_etiqueta": sum(1 for p in pares if p[2])}
    for nombre, txt in salidas.items():
        ts = tokens(txt)
        big = _bigramas(ts)
        res[nombre] = {
            "rec_mupdf": recall(ref_m, ts), "rec_pdfium": recall(ref_p, ts),
            "pares_ok": sum(1 for a, b, _ in pares if (a, b) in big),
            "pares_etiqueta_ok": sum(1 for a, b, e in pares if e and (a, b) in big),
        }
    return res


def sumar(paginas: list[dict], nombre: str) -> dict:
    def s(f):
        return sum(f(p[nombre]) for p in paginas if nombre in p)
    pares = sum(p["n_pares"] for p in paginas if nombre in p)
    pet = sum(p["n_pares_etiqueta"] for p in paginas if nombre in p)
    return {
        "paginas": sum(1 for p in paginas if nombre in p),
        "rec_mupdf": round(s(lambda m: m["rec_mupdf"][0]) / max(1, s(lambda m: m["rec_mupdf"][1])), 4),
        "rec_pdfium": round(s(lambda m: m["rec_pdfium"][0]) / max(1, s(lambda m: m["rec_pdfium"][1])), 4),
        "pares": pares, "pares_ok": s(lambda m: m["pares_ok"]),
        "pares_contiguos": round(s(lambda m: m["pares_ok"]) / max(1, pares), 4),
        "pares_etiqueta": pet, "pares_etiqueta_ok": s(lambda m: m["pares_etiqueta_ok"]),
        "pares_etiqueta_contiguos": round(s(lambda m: m["pares_etiqueta_ok"]) / max(1, pet), 4),
    }


def comparar(a_leg: dict, a_mu: dict) -> dict:
    """Junta salidas por (doc, página) y calcula las métricas agregadas."""
    paginas = []
    crashes = {"legere_doc": 0, "legere_md": 0, "mupdf_doc": 0, "mupdf_tablas": 0}
    tablas = {"legere": 0, "mupdf": 0, "paginas_con_tabla_legere": 0, "paginas_con_tabla_mupdf": 0}
    campos_leg = 0
    for doc, leg in a_leg.items():
        mu = a_mu.get(doc, [])
        if leg and "crash" in leg[0] and "i" not in leg[0]:
            crashes["legere_doc"] += 1
            continue
        if mu and "crash" in mu[0] and "i" not in mu[0]:
            crashes["mupdf_doc"] += 1
            continue
        mu_por_i = {r["i"]: r for r in mu}
        for r in leg:
            if not r.get("nativa"):
                continue
            m = mu_por_i.get(r["i"])
            if m is None:
                continue
            if r.get("crash"):
                crashes["legere_md"] += 1
            if m.get("crash_tablas"):
                crashes["mupdf_tablas"] += 1
            tablas["legere"] += r["n_tablas"]
            tablas["mupdf"] += m["n_tablas"]
            tablas["paginas_con_tabla_legere"] += r["n_tablas"] > 0
            tablas["paginas_con_tabla_mupdf"] += m["n_tablas"] > 0
            campos_leg += r["n_campos"]
            salidas = {"legere_texto": r["texto"], "legere_markdown": r["markdown"],
                       "mupdf_texto": m["texto"],
                       "mupdf_texto_y_tablas": m["texto"] + "\n" + "\n".join(m["tablas_md"])}
            paginas.append(metricas_pagina(m["palabras"], r["texto"],
                                           salidas))
    return {"paginas_nativas": len(paginas), "crashes": crashes, "tablas": tablas,
            "campos_legere": campos_leg,
            "salidas": {n: sumar(paginas, n) for n in
                        ("legere_texto", "legere_markdown", "mupdf_texto", "mupdf_texto_y_tablas")}}


def _listar(a) -> list[Path]:
    rutas = [Path(p) for p in (a.pdfs or [])]
    if a.dir:
        for d in a.dir:
            rutas += sorted(Path(d).rglob("*.pdf"))
    return rutas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--motor", choices=("legere", "mupdf"))
    ap.add_argument("--pdfs", nargs="*")
    ap.add_argument("--dir", nargs="*")
    ap.add_argument("--paginas", type=int, default=12)
    ap.add_argument("--sin-tablas", action="store_true")
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--comparar", nargs=2, metavar=("LEGERE_JSON", "MUPDF_JSON"))
    a = ap.parse_args()
    if a.comparar:
        leg = json.loads(Path(a.comparar[0]).read_text(encoding="utf-8"))
        mu = json.loads(Path(a.comparar[1]).read_text(encoding="utf-8"))
        res = comparar(leg, mu)
        print(json.dumps(res, indent=1))
        if a.salida:
            a.salida.write_text(json.dumps(res, indent=1), encoding="utf-8")
        return
    os.environ.setdefault("LEGERE_ARENA", "0")
    rutas = _listar(a)
    fn = _paginas_legere if a.motor == "legere" else _paginas_mupdf
    todo = {}
    for n, ruta in enumerate(rutas):
        clave = f"d{n:03d}"
        todo[clave] = fn(ruta, a.paginas, not a.sin_tablas)
        print(clave, len(todo[clave]), flush=True)
    a.salida.write_text(json.dumps(todo, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
