"""Filtros de falsos para `comparar` probados como POST-filtros sobre la `Comparacion` (sin re-leer): cada uno baja a
`incierto` ciertos `cambio`. Se miden con `comparar_fp.py medir --variante NOMBRE`.

  banda      agregado/quitado de cualquier largo en el 15 % superior (cabeceras con logo)
  banda2     lo anterior y el 10 % inferior (pie de pagina)
  conf99     agregado/quitado/modificado/cifra con confianza < 0.99 y OCR de por medio
  doble      el cambio debe PERSISTIR en una segunda lectura del escaneo (perfil distinto)
  banda_doble  banda + doble
  img, img1, img2   texto del escaneo dentro de una caja de imagen del PDF nativo (margen 0, 1 %, 2 % de la página)
  traz_todo         lo anterior (margen 1 %) y dentro de cualquier trazado denso del nativo
  traz_vacio        lo anterior pero solo trazados SIN texto nativo dentro (un recuadro de tabla con texto no cuenta)
"""
from __future__ import annotations

import dataclasses
import difflib
import pickle
import re
import unicodedata
from pathlib import Path

TOP, BAJO = 0.15, 0.90


def _hay_ocr(*docs):
    return any(p.origen_texto != "nativo" for d in docs for p in d.paginas)


def _y(d, doc_a, doc_b):
    lado, doc = (d.b, doc_b) if d.b and d.b.texto else (d.a, doc_a)
    if not lado or not lado.ubicaciones:
        return None
    u = lado.ubicaciones[0]
    alto = doc.paginas[u["pagina"]].alto or 0
    return (u["caja"][1] + u["caja"][3]) / 2 / alto if alto else None


def _a_incierto(comp, quitar):
    nuevas = [dataclasses.replace(d, estado="incierto") if (d.estado == "cambio" and quitar(d)) else d for d in comp.diferencias]
    return dataclasses.replace(comp, diferencias=nuevas)


def banda(comp, doc_a, doc_b, datos, i, x, y, abajo=False):
    if not _hay_ocr(doc_a, doc_b):
        return comp

    def q(d):
        if d.tipo not in ("agregado", "quitado"):
            return False
        v = _y(d, doc_a, doc_b)
        return v is not None and (v < TOP or (abajo and v > BAJO))
    return _a_incierto(comp, q)


def conf99(comp, doc_a, doc_b, datos, i, x, y):
    if not _hay_ocr(doc_a, doc_b):
        return comp
    return _a_incierto(comp, lambda d: d.tipo in ("agregado", "quitado", "modificado", "cifra") and d.confianza < 0.99)


def _n(t):
    t = unicodedata.normalize("NFKD", (t or "").lower())
    t = "".join(c for c in t if not unicodedata.combining(c)).translate(str.maketrans("01589", "olsbg"))
    return re.sub(r"[^a-z]", "", t)


def _igual(a, b):
    return a == b or (a and b and difflib.SequenceMatcher(None, a, b).ratio() >= 0.85)


def _doc2(datos, i, nombre):
    p = Path(datos) / "cache2" / f"{i}_{nombre}.pkl"
    return pickle.loads(p.read_bytes()) if p.exists() else None


def _doc1(datos, i, nombre):
    return pickle.loads((Path(datos) / "cache" / f"{i}_{nombre}.pkl").read_bytes())


def doble(comp, doc_a, doc_b, datos, i, x, y):
    from legereocr import comparar as cm
    # primera lectura del lado que es escaneo -> segunda lectura; el nativo se conserva
    a2 = doc_a if all(p.origen_texto == "nativo" for p in doc_a.paginas) else _doc2(datos, i, x)
    b2 = doc_b if all(p.origen_texto == "nativo" for p in doc_b.paginas) else _doc2(datos, i, y)
    if a2 is None or b2 is None or (a2 is doc_a and b2 is doc_b):
        return comp
    comp2 = cm.comparar_documentos(a2, b2)
    claves2 = [(_n(d.a.texto if d.a else ""), _n(d.b.texto if d.b else "")) for d in comp2.diferencias if d.estado == "cambio"]

    def q(d):
        ka, kb = _n(d.a.texto if d.a else ""), _n(d.b.texto if d.b else "")
        return not any(_igual(ka, k2a) and _igual(kb, k2b) for k2a, k2b in claves2)
    return _a_incierto(comp, q)


def _componer(*fs):
    def f(comp, *r):
        for g in fs:
            comp = g(comp, *r)
        return comp
    return f


_CACHE_GEOM = {}


def _geom(datos, i, x):
    """(imagenes, trazados, centros de palabras nativas) del PDF nativo, en fracciones de pagina (pagina 0)."""
    k = (str(datos), i, x)
    if k not in _CACHE_GEOM:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from comparar_fp_geom import cajas_pdf
        imgs, rutas = cajas_pdf(Path(datos) / f"{i}_{x}.pdf")
        _CACHE_GEOM[k] = (imgs, [r for r in rutas if (r[2] - r[0]) > 0.015 and (r[3] - r[1]) > 0.015])
    return _CACHE_GEOM[k]


def _centros_nativos(doc):
    out = []
    for pg in doc.paginas:
        for ln in pg.lineas:
            c = ln.caja
            out.append(((c[0] + c[2]) / 2 / pg.ancho, (c[1] + c[3]) / 2 / pg.alto))
    return out


def _cajas_nativas(doc):
    out = []
    for pg in doc.paginas:
        for ln in pg.lineas:
            c = ln.caja
            out.append((c[0] / pg.ancho, c[1] / pg.alto, c[2] / pg.ancho, c[3] / pg.alto))
    return out


def _caja_ocr(d, doc_a, doc_b):
    lado, doc = (d.b, doc_b) if d.b and d.b.texto else (d.a, doc_a)
    if not lado or not lado.ubicaciones:
        return None
    u = lado.ubicaciones[0]
    pg = doc.paginas[u["pagina"]]
    return (u["caja"][0] / pg.ancho, u["caja"][1] / pg.alto, u["caja"][2] / pg.ancho, u["caja"][3] / pg.alto)


def geom(comp, doc_a, doc_b, datos, i, x, y, margen=0.0, trazados=None, sin_texto=0.0, max_pal=0):
    nat_a = all(p.origen_texto == "nativo" for p in doc_a.paginas)
    nat_b = all(p.origen_texto == "nativo" for p in doc_b.paginas)
    if nat_a == nat_b:
        return comp
    nombre, ndoc = (x, doc_a) if nat_a else (y, doc_b)
    imgs, rutas = _geom(datos, i, nombre)
    if trazados == "vacio":
        cen = _centros_nativos(ndoc)
        rutas = [r for r in rutas if not any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for cx, cy in cen)]
    cajas = list(imgs) + (list(rutas) if trazados else [])
    lin = _cajas_nativas(ndoc) if sin_texto else []

    def q(d):
        if d.tipo not in ("agregado", "modificado", "cifra", "movido"):
            return False
        c = _caja_ocr(d, doc_a, doc_b)
        if c is None:
            return False
        if max_pal:
            lado = d.b if d.b and d.b.texto else d.a
            if len(lado.texto.split()) > max_pal:
                return False
        cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
        if sin_texto and any(b[0] - sin_texto <= cx <= b[2] + sin_texto and b[1] - sin_texto <= cy <= b[3] + sin_texto
                             for b in lin):
            return False                      # ahi la capa nativa SI tiene texto: es una diferencia de verdad
        return any(b[0] - margen <= cx <= b[2] + margen and b[1] - margen <= cy <= b[3] + margen for b in cajas)
    return _a_incierto(comp, q)


VARIANTES = {
    **{f"imgN{n}": (lambda n: lambda c, *r: geom(c, *r, margen=0.01, sin_texto=0.004, max_pal=n))(n) for n in (10, 14, 20, 30)},
    **{f"trazN{n}": (lambda n: lambda c, *r: geom(c, *r, margen=0.01, trazados="todo", sin_texto=0.004, max_pal=n))(n)
       for n in (14, 20, 30)},
    "imgT": lambda c, *r: geom(c, *r, margen=0.01, sin_texto=0.004),
    "imgT2": lambda c, *r: geom(c, *r, margen=0.01, sin_texto=0.015),
    "trazT": lambda c, *r: geom(c, *r, margen=0.01, trazados="todo", sin_texto=0.004),
    "trazT2": lambda c, *r: geom(c, *r, margen=0.01, trazados="todo", sin_texto=0.015),
    "img": lambda c, *r: geom(c, *r),
    "img1": lambda c, *r: geom(c, *r, margen=0.01),
    "img2": lambda c, *r: geom(c, *r, margen=0.02),
    "traz_todo": lambda c, *r: geom(c, *r, margen=0.01, trazados="todo"),
    "traz_vacio": lambda c, *r: geom(c, *r, margen=0.01, trazados="vacio"),
    "banda": banda,
    "banda2": lambda c, *r: banda(c, *r, abajo=True),
    "conf99": conf99,
    "doble": doble,
    "banda_doble": _componer(banda, doble),
}
