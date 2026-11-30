"""Métricas puras del banco de salidas (sin E/S de pipeline; se prueban rápido en ``tests/test_banco_salidas.py``).

Convención: una caja es ``[x0, y0, x1, y1]``; una palabra es ``{"t": texto, "c": caja, "p": página (opcional)}``.
Todas las cajas de una comparación viven en el MISMO marco (el de la imagen original de trabajo). Los errores de
posición se expresan en puntos tras normalizar la página a 792 pt de alto (Carta): ``err_px / alto_px * 792``.
"""
from __future__ import annotations

import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "word_excel"))

import comun  # noqa: E402  (emparejar_palabras, iou, normalizar, cer, percentil)
from banco import agrupar_lineas  # noqa: E402

ALTO_PAGINA_PT = 792.0


def cargar_medir():
    """``medir.py`` de este banco bajo el nombre ``banco_medir`` (``benchmark/word_excel`` también tiene un ``medir``)."""
    import importlib.util
    if "banco_medir" not in sys.modules:
        spec = importlib.util.spec_from_file_location("banco_medir", AQUI / "medir.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["banco_medir"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["banco_medir"]


def norm(t: str) -> str:
    return comun.normalizar(t)


def _tokens(texto: str) -> list[str]:
    return [n for n in (norm(t) for t in (texto or "").split()) if n]


def iou(a, b) -> float:
    return comun.iou(a, b)


def mediana(v: list[float]) -> float | None:
    return float(statistics.median(v)) if v else None


def media(v: list[float]) -> float | None:
    return float(sum(v) / len(v)) if v else None


# ------------------------------------------------------------------ texto
def f1_bolsa(ref: list[str], hip: list[str]) -> dict:
    """Bolsa de palabras: F1, perdidas (fracción de la verdad que falta) e inventadas (fracción de lo emitido que sobra)."""
    cr, ch = Counter(ref), Counter(hip)
    comun_n = sum((cr & ch).values())
    perdidas = (sum(cr.values()) - comun_n) / sum(cr.values()) if cr else 0.0
    inventadas = (sum(ch.values()) - comun_n) / sum(ch.values()) if ch else (0.0 if not cr else 0.0)
    p = comun_n / sum(ch.values()) if ch else 0.0
    r = comun_n / sum(cr.values()) if cr else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"f1_palabras": f1, "perdidas": perdidas, "inventadas": inventadas}


def ed_secuencia(ref: list[str], hip: list[str]) -> float | None:
    """Distancia de edición entre listas de palabras / largo de la verdad (0 = idéntico)."""
    if not ref:
        return None
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(ref, hip) / len(ref)


def cer_texto(ref: str, hip: str) -> float:
    return comun.cer(ref, hip)


def metricas_texto(texto_ref: str | None, tokens_hip: list[str], orden_fiable: bool) -> dict:
    """Texto emitido contra el texto de la verdad: bolsa siempre; ED de caracteres en orden solo si el orden es fiable."""
    if not texto_ref:
        return {}
    ref = _tokens(texto_ref)
    m = f1_bolsa(ref, tokens_hip)
    if orden_fiable:
        m["cer_orden"] = cer_texto(" ".join(ref), " ".join(tokens_hip))
    return m


# ------------------------------------------------------------------ cajas
def emparejar(ref: list[dict], hip: list[dict]) -> list[tuple[int, int]]:
    """Pares (i_ref, i_hip) por texto normalizado (misma regla que el banco de Word)."""
    if not ref or not hip:
        return []
    return comun.emparejar_palabras([{"t": p["t"], "caja": p["c"]} for p in ref],
                                    [{"t": p["t"], "caja": p["c"]} for p in hip])


def _centro(c):
    return (c[0] + c[2]) / 2, (c[1] + c[3]) / 2


def posicion(ref: list[dict], hip: list[dict], pares, alto_px: float) -> dict:
    """Error de posición de las palabras emparejadas y fracción de la verdad dentro de media altura de línea."""
    if not ref:
        return {}
    k = ALTO_PAGINA_PT / alto_px
    errs, dentro, ious = [], 0, []
    for i, j in pares:
        r, h = ref[i]["c"], hip[j]["c"]
        if hip[j].get("p", 0) != 0:
            errs.append(alto_px * k)
            ious.append(0.0)
            continue
        (rx, ry), (hx, hy) = _centro(r), _centro(h)
        d = ((rx - hx) ** 2 + (ry - hy) ** 2) ** 0.5
        errs.append(d * k)
        ious.append(iou(r, h))
        if d <= 0.5 * max(r[3] - r[1], 1.0):
            dentro += 1
    out = {"pos_med_pt": mediana(errs), "pos_p90_pt": comun.percentil(errs, 0.9),
           "pct_media_altura": 100.0 * dentro / len(ref), "palabras_emparejadas": len(pares) / len(ref)}
    out["iou_palabras"] = sum(ious) / len(ref)       # lo no emparejado vale 0
    return out


def solapes(hip: list[dict], umbral: float = 0.3) -> dict:
    """Pares de cajas de palabra solapadas (intersección / caja menor > umbral), por cada 100 palabras."""
    por_pagina: dict[int, list[list[float]]] = {}
    for p in hip:
        por_pagina.setdefault(p.get("p", 0), []).append(p["c"])
    pares = 0
    for cajas in por_pagina.values():
        a = np.asarray(cajas, dtype=float)
        if len(a) < 2:
            continue
        x0 = np.maximum(a[:, None, 0], a[None, :, 0])
        y0 = np.maximum(a[:, None, 1], a[None, :, 1])
        x1 = np.minimum(a[:, None, 2], a[None, :, 2])
        y1 = np.minimum(a[:, None, 3], a[None, :, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
        menor = np.minimum(area[:, None], area[None, :])
        m = (inter > umbral * np.maximum(menor, 1e-9)) & (menor > 0)
        pares += int((np.triu(m, 1)).sum())
    return {"solapes_x100": 100.0 * pares / max(len(hip), 1)}


def variacion_tamano(hip: list[dict]) -> dict:
    """Variación del tamaño de letra dentro de un renglón: media de (desv. típica / media) por renglón de >= 3 palabras.
    El tamaño sale del campo ``tam`` (fuente) y, si falta, de la altura de la caja."""
    cvs = []
    for p in sorted({q.get("p", 0) for q in hip}):
        ws = [w for w in hip if w.get("p", 0) == p]
        for ln in agrupar_lineas([{"t": w["t"], "c": w["c"]} for w in ws]):
            if len(ln["p"]) < 3:
                continue
            ts = [(ws[i].get("tam") or (ws[i]["c"][3] - ws[i]["c"][1])) for i in ln["p"]]
            m = sum(ts) / len(ts)
            if m > 0:
                cvs.append(statistics.pstdev(ts) / m)
    return {"var_tam_renglon": media(cvs)}


def duplicados(hip: list[dict]) -> dict:
    """Palabras repetidas en el mismo sitio (mismo texto e IoU > 0.5 con una anterior): una capa de texto duplicada."""
    vistos: dict[str, list[list[float]]] = {}
    dup = 0
    for w in hip:
        t = norm(w["t"])
        if not t:
            continue
        if any(iou(w["c"], c) > 0.5 for c in vistos.get(t, [])):
            dup += 1
        vistos.setdefault(t, []).append(w["c"])
    return {"duplicados_pct": 100.0 * dup / max(len(hip), 1)}


def renglones(ref: list[dict], hip: list[dict], pares) -> dict:
    """Renglones partidos distinto que el original: fracción de renglones visuales de la verdad (de >= 2 palabras
    emparejadas) cuyo conjunto de palabras NO es exactamente un renglón de la salida (se parte o se funde)."""
    if not ref or not pares:
        return {}
    lr = agrupar_lineas([{"t": p["t"], "c": p["c"]} for p in ref])
    lh = agrupar_lineas([{"t": p["t"], "c": p["c"]} for p in hip])
    ref_a_hip = dict(pares)
    hip_linea = {}
    for k, ln in enumerate(lh):
        for j in ln["p"]:
            hip_linea[j] = k
    tamano_hip = Counter(hip_linea.values())
    total = distintos = 0
    for ln in lr:
        js = [ref_a_hip[i] for i in ln["p"] if i in ref_a_hip]
        if len(js) < 2:
            continue
        total += 1
        ks = {hip_linea.get(j) for j in js}
        if len(ks) != 1 or tamano_hip[next(iter(ks))] != len(js):
            distintos += 1
    return {"renglones_distintos_pct": 100.0 * distintos / total if total else None}


# ------------------------------------------------------------------ imagen
def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM (ventana gaussiana 11x11, sigma 1.5) entre dos imágenes del mismo tamaño, en gris."""
    import cv2
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64) if a.ndim == 3 else a.astype(np.float64)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64) if b.ndim == 3 else b.astype(np.float64)
    if ga.shape != gb.shape:
        gb = cv2.resize(gb, (ga.shape[1], ga.shape[0]), interpolation=cv2.INTER_AREA)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def g(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = g(ga), g(gb)
    saa = g(ga * ga) - mu_a ** 2
    sbb = g(gb * gb) - mu_b ** 2
    sab = g(ga * gb) - mu_a * mu_b
    mapa = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return float(mapa.mean())


def mascara_tinta(img: np.ndarray) -> np.ndarray:
    """Máscara booleana de tinta (umbral adaptativo, robusto a fotos), ensanchada 1 px para tolerar el borde."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    lado = max(15, (min(g.shape) // 40) | 1)
    m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, lado, 12)
    return cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0


def iou_tinta(original: np.ndarray, render: np.ndarray) -> float:
    import cv2
    if render.shape[:2] != original.shape[:2]:
        render = cv2.resize(render, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_AREA)
    a, b = mascara_tinta(original), mascara_tinta(render)
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 1.0


# ------------------------------------------------------------------ conjuntos por tipo de salida
def palabras_a_marco(palabras: list[dict], dims_pagina: dict[int, tuple[float, float]], ancho: float, alto: float) -> list[dict]:
    """Lleva las cajas de cada página (en las unidades de su ``dims``) al marco (ancho, alto) de trabajo."""
    out = []
    for w in palabras:
        pw, ph = dims_pagina.get(w.get("p", 0), (ancho, alto))
        sx, sy = ancho / pw, alto / ph
        c = w["c"]
        d = {**w, "c": [c[0] * sx, c[1] * sy, c[2] * sx, c[3] * sy]}
        if d.get("tam"):
            d["tam"] = d["tam"] * sy
        out.append(d)
    return out


def metricas_reconstruccion(verdad: dict, hip: list[dict], ancho: float, alto: float, n_paginas: int) -> dict:
    """PDF transcrito, Word (maqueta) y SVG mixto: posición, palabras, solapes, tamaño, páginas y renglones."""
    ref = verdad.get("palabras_marco")
    out: dict = {"paginas_de_mas": max(0, n_paginas - 1)}
    out.update(metricas_texto(verdad.get("texto"), [t for t in (norm(w["t"]) for w in hip) if t], verdad.get("orden_fiable", False)))
    out.update(solapes(hip))
    out.update(variacion_tamano(hip))
    if ref:
        pares = emparejar(ref, hip)
        out.update(posicion(ref, hip, pares, alto))
        out.update(renglones(ref, hip, pares))
    return out


def metricas_pdf_fiel(verdad: dict, hip: list[dict], ancho: float, alto: float) -> dict:
    """PDF fiel: IoU de la caja de cada palabra de la capa de texto con la palabra de la verdad, texto copiado, duplicados."""
    out = metricas_texto(verdad.get("texto"), [t for t in (norm(w["t"]) for w in hip) if t], verdad.get("orden_fiable", False))
    out.update(duplicados(hip))
    ref = verdad.get("palabras_marco")
    if ref:
        pares = emparejar(ref, hip)
        out.update(posicion(ref, hip, pares, alto))
    return out


# ------------------------------------------------------------------ hOCR / ALTO
def _atributo(attrs: str, nombre: str) -> str | None:
    """Valor de un atributo con comillas dobles o simples (Tesseract usa simples y deja comillas dobles dentro)."""
    m = re.search(nombre + r"""\s*=\s*(["'])(.*?)\1""", attrs, re.S)
    return m.group(2) if m else None


def leer_hocr(texto: str) -> dict:
    """Páginas, líneas y palabras de un hOCR: cajas desde ``title="bbox x0 y0 x1 y1"`` (comillas dobles o simples)."""
    lineas, palabras, dims = [], [], [1.0, 1.0]
    clases_linea = {"ocr_line", "ocr_header", "ocr_caption", "ocr_textfloat"}
    for m in re.finditer(r"<(?:span|div|p)\b([^>]*)>", texto):
        clase, titulo = _atributo(m.group(1), "class"), _atributo(m.group(1), "title")
        caja = re.search(r"bbox (-?\d+) (-?\d+) (-?\d+) (-?\d+)", titulo or "")
        if not clase or not caja:
            continue
        c = [float(caja.group(i)) for i in (1, 2, 3, 4)]
        if clase == "ocr_page" and dims == [1.0, 1.0]:
            dims = [c[2] - c[0], c[3] - c[1]]
        elif clase in clases_linea:
            lineas.append({"t": "", "c": c})
        elif clase == "ocrx_word":
            fin = texto.find("</span>", m.end())
            t = re.sub(r"<[^>]+>", "", texto[m.end():fin if fin >= 0 else m.end()])
            t = t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
            palabras.append({"t": t, "c": c})
    return {"dims": dims, "lineas": lineas, "palabras": palabras}


def leer_alto(texto: str) -> dict:
    from lxml import etree
    raiz = etree.fromstring(texto.encode("utf-8"))
    ns = {"a": raiz.nsmap.get(None) or "http://www.loc.gov/standards/alto/ns-v4#"}
    pag = raiz.find(".//a:Page", ns)
    dims = [float(pag.get("WIDTH", 1)), float(pag.get("HEIGHT", 1))] if pag is not None else [1.0, 1.0]

    def caja(e):
        x, y, w, h = (float(e.get(k, 0)) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
        return [x, y, x + w, y + h]
    lineas = [{"t": "", "c": caja(e)} for e in raiz.iterfind(".//a:TextLine", ns)]
    palabras = [{"t": e.get("CONTENT", ""), "c": caja(e)} for e in raiz.iterfind(".//a:String", ns)]
    return {"dims": dims, "lineas": lineas, "palabras": palabras}


# El XSD de ALTO importa ``http://www.loc.gov/standards/xlink/xlink.xsd``: la LoC responde 429 («cachee los XSD») a las
# repeticiones y la validación fallaba al azar. Se resuelve ese import con un esquema local equivalente (solo el grupo
# ``simpleLink``, el único que usa ALTO, con los atributos de XLink 1.0).
XLINK_LOCAL = b"""<?xml version="1.0" encoding="UTF-8"?>
<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" xmlns:xlink="http://www.w3.org/1999/xlink"
           targetNamespace="http://www.w3.org/1999/xlink" elementFormDefault="qualified">
  <xs:attribute name="type" type="xs:token"/>
  <xs:attribute name="href" type="xs:anyURI"/>
  <xs:attribute name="role" type="xs:token"/>
  <xs:attribute name="arcrole" type="xs:token"/>
  <xs:attribute name="title" type="xs:token"/>
  <xs:attribute name="show" type="xs:token"/>
  <xs:attribute name="actuate" type="xs:token"/>
  <xs:attributeGroup name="simpleLink">
    <xs:attribute ref="xlink:type" fixed="simple"/>
    <xs:attribute ref="xlink:href"/>
    <xs:attribute ref="xlink:role"/>
    <xs:attribute ref="xlink:arcrole"/>
    <xs:attribute ref="xlink:title"/>
    <xs:attribute ref="xlink:show"/>
    <xs:attribute ref="xlink:actuate"/>
  </xs:attributeGroup>
</xs:schema>
"""


def validar_alto(texto: str, xsd: Path) -> tuple[bool, str]:
    """Valida un ALTO contra el XSD v4 de la Biblioteca del Congreso. Devuelve (válido, primer error).
    El import de xlink se resuelve en local (``XLINK_LOCAL``): sin red, sin 429."""
    from lxml import etree

    class _Local(etree.Resolver):
        def resolve(self, url, id_, context):  # noqa: ARG002
            if url and url.endswith("xlink.xsd"):
                return self.resolve_string(XLINK_LOCAL, context)
            return None

    try:
        analizador = etree.XMLParser()
        analizador.resolvers.add(_Local())
        esquema = etree.XMLSchema(etree.parse(str(xsd), analizador))
        doc = etree.fromstring(texto.encode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"[:160]
    if esquema.validate(doc):
        return True, ""
    return False, str(esquema.error_log.last_error)[:160]


def validar_hocr(texto: str) -> tuple[bool, str]:
    """hOCR 1.2 no trae XSD: se exige XML bien formado, un ``ocr_page`` con bbox, y que cada ``ocrx_word`` lleve bbox
    dentro de la página y esté dentro de un ``ocr_line``."""
    from lxml import etree
    try:
        raiz = etree.fromstring(texto.encode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"mal formado: {exc}"[:160]
    ns = {"h": "http://www.w3.org/1999/xhtml"}
    paginas = raiz.xpath("//h:div[@class='ocr_page']", namespaces=ns) or raiz.xpath("//*[@class='ocr_page']")
    if not paginas:
        return False, "sin ocr_page"
    d = leer_hocr(texto)
    if not d["palabras"]:
        return True, ""
    w, h = d["dims"]
    for p in d["palabras"]:
        c = p["c"]
        if c[2] < c[0] or c[3] < c[1] or c[0] < -1 or c[1] < -1 or c[2] > w + 1 or c[3] > h + 1:
            return False, "ocrx_word con bbox fuera de la página o invertido"
    sueltas = raiz.xpath("//*[@class='ocrx_word'][not(ancestor::*[@class='ocr_line' or @class='ocr_header' or @class='ocr_caption' or @class='ocr_textfloat'])]")
    if sueltas:
        return False, "ocrx_word fuera de una línea"
    return True, ""


def metricas_estructurales(verdad: dict, leido: dict, ancho: float, alto: float) -> dict:
    """hOCR y ALTO: IoU de líneas (renglones visuales de la verdad) y de palabras, en el marco de trabajo."""
    sx, sy = ancho / leido["dims"][0], alto / leido["dims"][1]

    def esc(c):
        return [c[0] * sx, c[1] * sy, c[2] * sx, c[3] * sy]
    hip_p = [{"t": p["t"], "c": esc(p["c"])} for p in leido["palabras"]]
    hip_l = [esc(ln["c"]) for ln in leido["lineas"]]
    out: dict = {"n_palabras": len(hip_p), "n_lineas": len(hip_l)}
    ref_p = verdad.get("palabras_marco")
    if ref_p:
        pares = emparejar(ref_p, hip_p)
        ious = [0.0] * len(ref_p)
        for i, j in pares:
            ious[i] = iou(ref_p[i]["c"], hip_p[j]["c"])
        out["iou_palabras"] = sum(ious) / len(ref_p)
        ref_l = agrupar_lineas([{"t": p["t"], "c": p["c"]} for p in ref_p])
        mejores = [max((iou(r["c"], h) for h in hip_l), default=0.0) for r in ref_l]
        out["iou_lineas"] = sum(mejores) / len(mejores) if mejores else None
        out["lineas_n_ratio"] = len(hip_l) / len(ref_l) if ref_l else None
    return out


# ------------------------------------------------------------------ Markdown
_LISTA = re.compile(r"^\s{0,3}([-*+]|\d{1,9}[.)])\s+\S")
_FILA_TABLA = re.compile(r"^\s*\|.*\|\s*$")
_SEP_TABLA = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def roturas_html(md: str, html: str) -> dict:
    """Roturas del Markdown ya renderizado: tablas y listas que quedaron como párrafo, y HTML crudo escapado.

    Una tabla del Markdown (fila de barras seguida de separador) debe salir como ``<table>``; una lista, como
    ``<ul>/<ol>``. Se cuentan los bloques del fuente que no se renderizaron así (comparando conteos)."""
    lineas = md.splitlines()
    tablas = 0
    en_bloque = False
    for k, ln in enumerate(lineas):
        if _FILA_TABLA.match(ln) and k + 1 < len(lineas) and _SEP_TABLA.match(lineas[k + 1]) and not en_bloque:
            tablas += 1
            en_bloque = True
        elif not _FILA_TABLA.match(ln) and not _SEP_TABLA.match(ln):
            en_bloque = False
    listas = 0
    prev = False
    for ln in lineas:
        es = bool(_LISTA.match(ln))
        if es and not prev:
            listas += 1
        prev = es or (prev and ln.startswith("  ") and ln.strip() != "")
    t_html = len(re.findall(r"<table", html))
    l_html = len(re.findall(r"<(ul|ol)[ >]", html))
    escapado = len(re.findall(r"&lt;/?(table|tr|td|th|ul|ol|li|div|span|br)\b", html))
    return {"tablas_md": tablas, "tablas_html": t_html, "listas_md": listas, "listas_html": l_html,
            "html_crudo": escapado,
            "roturas": max(0, tablas - t_html) + max(0, listas - l_html) + escapado}
