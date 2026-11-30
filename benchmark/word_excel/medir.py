"""Mide un .docx / .xlsx contra el original.

Uso:
    .venv\\Scripts\\python.exe -I benchmark\\word_excel\\medir.py ORIGINAL SALIDA.docx [--verdad v.json] [--json out.json]
    .venv\\Scripts\\python.exe -I benchmark\\word_excel\\medir.py ORIGINAL SALIDA.xlsx --verdad v.json

ORIGINAL = PDF o imagen. Con ``--verdad`` (corpus sintético) la referencia sale del PDF fuente;
sin ella (escaneo real) la referencia son las cajas OCR de ``Legere().analizar`` sobre el original
(se cachean en ``word_excel_sintetico/ref_ocr/``) y las figuras del layout.

Métricas Word: paginas_ok, pos_med/pos_p90 (pt, por palabra emparejada), tam_err_med (pt),
negrita_f1, img_presentes/img_iou, teds/teds_struct, cer. Con referencia OCR solo posición, CER
e imágenes (no hay tamaño ni negrita fiables). Excel: num_tipadas_pct, celdas_f1.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tablas" / "externos"))

import comun  # noqa: E402


# ------------------------------------------------------------------ referencias
def referencia_de_verdad(verdad: dict) -> dict:
    return {"origen": "verdad", "estilo": True, "paginas": verdad["paginas"],
            "tablas": verdad.get("tablas"), "imagenes": True}


def _dims_original(ruta: Path) -> list[tuple[float, float]]:
    if ruta.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(ruta))
        try:
            return [tuple(pdf[i].get_size()) for i in range(len(pdf))]
        finally:
            pdf.close()
    from PIL import Image
    with Image.open(ruta) as im:
        return [(im.width * 72 / comun.DPI, im.height * 72 / comun.DPI)]


def _palabras_de_linea(linea) -> list[tuple[str, tuple]]:
    if linea.palabras:
        return [(w.texto, w.caja) for w in linea.palabras if w.texto.strip()]
    toks = linea.texto.split()
    if not toks:
        return []
    x0, y0, x1, y1 = linea.caja
    total = sum(len(t) for t in toks) + len(toks) - 1
    out, x = [], x0
    for t in toks:
        w = (x1 - x0) * len(t) / total
        out.append((t, (x, y0, x + w, y1)))
        x += w + (x1 - x0) / total
    return out


def _caja_de_tinta(imagen, caja, cajas_texto) -> list[float] | None:
    """Caja de la tinta (px) de la región ``caja`` del layout SIN las palabras OCR: lo que de verdad es imagen.

    ``None`` si dentro de la región solo hay papel o texto.
    """
    import cv2
    import numpy as np

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    H, W = gris.shape
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    rec = gris[y0:y1, x0:x1]
    papel = float(np.percentile(rec, 90))
    tinta = (rec < papel - 40).astype(np.uint8)
    for (a, b, c, d) in cajas_texto:
        ax, ay, cx, dy = int(a) - x0 - 3, int(b) - y0 - 3, int(c) - x0 + 3, int(d) - y0 + 3
        if cx > 0 and dy > 0 and ax < x1 - x0 and ay < y1 - y0:
            tinta[max(ay, 0):dy, max(ax, 0):cx] = 0
    tinta = cv2.morphologyEx(tinta, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    tinta = _sin_reglas(tinta)
    if int(tinta.sum()) < 0.002 * tinta.size or int(tinta.sum()) < 40:
        return None
    tinta = _mayor_grupo(tinta)
    ys, xs = np.nonzero(tinta)
    if len(xs) < 40:
        return None
    return [float(x0 + xs.min()), float(y0 + ys.min()), float(x0 + xs.max() + 1), float(y0 + ys.max() + 1)]


def _sin_reglas(tinta):
    """Quita de la máscara las reglas rectas (marcos de celda, bordes de tabla): no son imagen."""
    import cv2
    import numpy as np

    lineal = np.zeros_like(tinta)
    for k in ((60, 1), (1, 60)):
        lineal |= cv2.morphologyEx(tinta, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))
    gruesa = cv2.dilate(cv2.morphologyEx(tinta, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8)), np.ones((5, 5), np.uint8))
    lineal[gruesa > 0] = 0                         # un relleno ancho (escudo, cinta) no es una regla
    lineal = cv2.dilate(lineal, np.ones((5, 5), np.uint8))
    sin = np.where(lineal > 0, 0, tinta).astype(np.uint8)
    return cv2.morphologyEx(sin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _mayor_grupo(tinta):
    """Solo los grupos de tinta con masa comparable al mayor (los restos sueltos de letras no agrandan la figura)."""
    import cv2
    import numpy as np

    k = max(15, int(0.02 * max(tinta.shape))) | 1
    unida = cv2.dilate(tinta, np.ones((k, k), np.uint8))
    n, et, stats, _ = cv2.connectedComponentsWithStats(unida, 8)
    if n <= 2:
        return tinta
    masas = [int(((et == i) & (tinta > 0)).sum()) for i in range(1, n)]
    validos = [1 + i for i, m in enumerate(masas) if m >= 0.2 * max(masas)]
    return np.where(np.isin(et, validos), tinta, 0).astype(np.uint8)


_VERSION_TINTA = 2        # 2: la tinta de referencia sin reglas rectas y sin restos sueltos


def referencia_ocr(ruta: Path, ocr, cache: Path | None) -> dict:
    """Cajas OCR (pt) y figuras del original; cachea en JSON.

    ``imagenes`` = región del layout (como la ve el modelo); ``imagenes_tinta`` = esa región
    intersecada con la tinta, sin las palabras OCR (la referencia que usa la métrica de ubicación).
    """
    if cache is not None and cache.is_file():
        ref = json.loads(cache.read_text(encoding="utf-8"))
        if ref.get("version_tinta") == _VERSION_TINTA and all("imagenes_tinta" in pg for pg in ref["paginas"]):
            return ref
        palabras_viejas = [pg["palabras"] for pg in ref["paginas"]]
    else:
        palabras_viejas = None
    dims = _dims_original(ruta)
    doc, imagenes = ocr._doc_e_imagenes(ruta, None, None, con_figuras=True)
    paginas = []
    try:
        for pg in doc.paginas:
            W, H = dims[min(pg.indice, len(dims) - 1)] if pg.indice >= 0 else dims[0]
            sx, sy = W / pg.ancho, H / pg.alto
            palabras = []
            for ln in pg.lineas:
                for t, c in _palabras_de_linea(ln):
                    palabras.append({"t": t, "caja": [c[0] * sx, c[1] * sy, c[2] * sx, c[3] * sy]})
            figs, figs_tinta = [], []
            img = imagenes.get(pg.indice) if hasattr(imagenes, "get") else None
            cajas_texto = [w.caja for ln in pg.lineas for w in (ln.palabras or [])] or [ln.caja for ln in pg.lineas]
            for f in getattr(pg, "figuras", None) or []:
                clase = getattr(f, "clase", "")
                if any(k in clase for k in ("image", "chart", "seal")):
                    c = f.caja
                    figs.append([c[0] * sx, c[1] * sy, c[2] * sx, c[3] * sy])
                    ct = _caja_de_tinta(img, c, cajas_texto) if img is not None else None
                    if ct is not None:
                        figs_tinta.append([ct[0] * sx, ct[1] * sy, ct[2] * sx, ct[3] * sy])
            if palabras_viejas is not None and pg.indice < len(palabras_viejas):
                palabras = palabras_viejas[pg.indice]
            paginas.append({"ancho": W, "alto": H, "palabras": palabras, "imagenes": figs,
                            "imagenes_tinta": figs_tinta})
    finally:
        imagenes.cerrar()
    ref = {"origen": "ocr", "estilo": False, "paginas": paginas, "tablas": None, "imagenes": True,
           "version_tinta": _VERSION_TINTA}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")
    return ref


# ----------------------------------------------------------------------- tablas
def tablas_de_docx(ruta: Path) -> list[dict]:
    """Todas las tablas del docx (también anidadas) como {filas, html}, con spans."""
    from docx import Document
    from docx.oxml.ns import qn
    doc = Document(str(ruta))
    res = []
    for tbl in doc.element.body.iter(qn("w:tbl")):
        filas = []
        origen_col: dict[int, dict] = {}
        for tr in tbl.findall(qn("w:tr")):
            fila, col = [], 0
            for tc in tr.findall(qn("w:tc")):
                pr = tc.find(qn("w:tcPr"))
                cs, vm = 1, None
                if pr is not None:
                    g = pr.find(qn("w:gridSpan"))
                    if g is not None:
                        cs = int(g.get(qn("w:val"), "1"))
                    v = pr.find(qn("w:vMerge"))
                    if v is not None:
                        vm = v.get(qn("w:val"), "continue")
                if vm == "continue" and col in origen_col:
                    origen_col[col]["rowspan"] += 1
                else:
                    texto = " ".join("".join(t.text or "" for t in p.iter(qn("w:t")))
                                     for p in tc.findall(qn("w:p")))
                    celda = {"texto": " ".join(texto.split()), "rowspan": 1, "colspan": cs}
                    fila.append(celda)
                    if vm == "restart":
                        origen_col[col] = celda
                col += cs
            filas.append(fila)
        res.append({"filas": filas, "html": comun.tabla_a_html(filas)})
    return res


def teds_tablas(ref_tablas: list[dict], hip_tablas: list[dict]) -> tuple[float | None, float | None]:
    """TEDS y TEDS-struct medios: cada tabla de referencia con su mejor pareja (voraz)."""
    if not ref_tablas:
        return None, None
    import teds as T
    if not hip_tablas:
        return 0.0, 0.0
    m = [[(T.teds(h["html"], r["html"]), T.teds(h["html"], r["html"], solo_estructura=True))
          for h in hip_tablas] for r in ref_tablas]
    cand = sorted(((m[i][j][0], i, j) for i in range(len(ref_tablas)) for j in range(len(hip_tablas))),
                  reverse=True)
    ui, uj, sc, ss = set(), set(), [0.0] * len(ref_tablas), [0.0] * len(ref_tablas)
    for _, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        sc[i], ss[i] = m[i][j]
    return statistics.fmean(sc), statistics.fmean(ss)


# ------------------------------------------------------------------------ Word
def aplanar(ext: dict) -> tuple[list[dict], list, list]:
    palabras, imagenes, dims = [], [], []
    for ip, pg in enumerate(ext["paginas"]):
        dims.append((pg["ancho"], pg["alto"]))
        for w in pg["palabras"]:
            palabras.append({**w, "p": ip})
        for c in pg.get("imagenes_tinta", pg["imagenes"]):
            imagenes.append((ip, c))
    return palabras, imagenes, dims


def metricas_word(ref: dict, hip_ext: dict, hip_tablas: list[dict] | None = None) -> dict:
    """Compara la referencia con el PDF renderizado del docx (``hip_ext``). Función pura."""
    rp, rim, rdims = aplanar(ref)
    hp, him, hdims = aplanar(hip_ext)
    out: dict = {"origen_ref": ref["origen"], "n_paginas_ref": len(rdims), "n_paginas_hip": len(hdims),
                 "paginas_ok": int(len(rdims) == len(hdims)), "n_palabras_ref": len(rp),
                 "n_palabras_hip": len(hp)}
    pares = comun.emparejar_palabras(rp, hp) if rp and hp else []
    out["palabras_emp"] = round(len(pares) / len(rp), 4) if rp else None
    if pares and hdims:
        errs = comun.error_posicion(rp, hp, pares, rdims, hdims)
        out["pos_med"] = round(statistics.median(errs), 2)
        out["pos_p90"] = round(comun.percentil(errs, 0.9), 2)
        out["pos_errs"] = [round(e, 1) for e in errs]
    else:
        out["pos_med"] = out["pos_p90"] = None
        out["pos_errs"] = []
    if ref.get("estilo") and pares:
        d = [abs(hp[j]["tam"] - rp[i]["tam"]) for i, j in pares]
        out["tam_err_med"] = round(statistics.median(d), 2)
        out["tam_errs"] = [round(x, 2) for x in d]
        out["negrita_f1"] = _r(comun.f1_binario([rp[i]["negrita"] for i, _ in pares],
                                                [hp[j]["negrita"] for _, j in pares]))
        # una palabra de referencia en negrita que no se empareja cuenta como fallo
        usados = {i for i, _ in pares}
        fn_extra = sum(1 for i, w in enumerate(rp) if i not in usados and w["negrita"])
        tp = sum(1 for i, j in pares if rp[i]["negrita"] and hp[j]["negrita"])
        fp = sum(1 for i, j in pares if not rp[i]["negrita"] and hp[j]["negrita"])
        fn = sum(1 for i, j in pares if rp[i]["negrita"] and not hp[j]["negrita"]) + fn_extra
        out["negrita_f1_total"] = _r(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else None
    else:
        out["tam_err_med"] = out["negrita_f1"] = out["negrita_f1_total"] = None
        out["tam_errs"] = []
    # imágenes
    out["img_n_ref"], out["img_n_hip"] = len(rim), len(him)
    if rim:
        ious = []
        for ip in range(len(rdims)):
            r = [c for p_, c in rim if p_ == ip]
            h = [c for p_, c in him if p_ == ip] if ip < len(hdims) else []
            if r:
                ious += comun.emparejar_imagenes(r, h, rdims[ip], hdims[min(ip, len(hdims) - 1)]) if hdims else [0.0] * len(r)
        out["img_presentes"] = round(sum(1 for v in ious if v > 0.1) / len(ious), 3)
        out["img_iou"] = round(statistics.fmean(ious), 3)
        out["img_ious"] = [round(v, 3) for v in ious]
    else:
        out["img_presentes"] = out["img_iou"] = None
        out["img_ious"] = []
    # tablas
    ht = hip_tablas or []
    out["n_tablas_ref"] = len(ref["tablas"]) if ref.get("tablas") is not None else None
    out["n_tablas_hip"] = len(ht)
    if ref.get("tablas"):
        out["teds"], out["teds_struct"] = (_r(v) for v in teds_tablas(ref["tablas"], ht))
    else:
        out["teds"] = out["teds_struct"] = None
    out["cer"] = round(comun.cer(" ".join(w["t"] for w in rp), " ".join(w["t"] for w in hp)), 4)
    return out


def _r(v):
    return None if v is None else round(v, 4)


def medir_docx(ref: dict, docx: Path, pdf_render: Path | None) -> dict:
    if pdf_render is None or not Path(pdf_render).is_file():
        return {"error": "sin_render", "origen_ref": ref["origen"]}
    try:
        return metricas_word(ref, comun.extraer_pdf(pdf_render), tablas_de_docx(docx))
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:200], "origen_ref": ref["origen"]}


# ----------------------------------------------------------------------- Excel
def _celdas_xlsx(ruta: Path) -> list[dict]:
    import openpyxl
    wb = openpyxl.load_workbook(str(ruta), data_only=False)
    hojas = []
    for ws in wb.worksheets:
        celdas = []
        for fila in ws.iter_rows():
            for c in fila:
                if c.value is not None and str(c.value).strip() != "":
                    celdas.append({"r": c.row, "c": c.column, "v": c.value})
        hojas.append({"nombre": ws.title, "celdas": celdas})
    return hojas


def encabezado_plano(t: dict) -> list[tuple[int, int, str]]:
    """Celdas ``(fila, col, texto)`` de una tabla de verdad en la convención de «listo para datos».

    Con encabezado de varias filas (la primera fila trae un rowspan o un colspan) el estándar es UNA fila
    con nombres compuestos únicos «Grupo — Sub» (lo que escribe ``excel.py``) y el cuerpo sube a la fila
    siguiente. Sin encabezado de varias filas la tabla queda tal cual.
    """
    celdas = [c for f in t["filas"] for c in f]
    fila0 = [c for c in celdas if c["fila"] == 0]
    k = max((c["fila"] + c.get("rowspan", 1) for c in fila0), default=1)
    n_c = max((c["col"] + c.get("colspan", 1) for c in celdas), default=0)
    # un rowspan del cuerpo se repite hacia abajo (convención de datos: cada fila lleva su valor)
    cuerpo = lambda c, d: (c["fila"] + d, c["col"], c["texto"])  # noqa: E731
    if k <= 1 or k >= max((c["fila"] + c.get("rowspan", 1) for c in celdas), default=0):
        return [cuerpo(c, d) for c in celdas for d in range(c.get("rowspan", 1))]
    partes: list[list[str]] = [[] for _ in range(n_c)]
    for r in range(k):
        for c in sorted((c for c in celdas if c["fila"] <= r < c["fila"] + c.get("rowspan", 1)),
                        key=lambda c: c["col"]):
            for j in range(c["col"], c["col"] + c.get("colspan", 1)):
                x = " ".join(c["texto"].split())
                if x and (not partes[j] or partes[j][-1].casefold() != x.casefold()):
                    partes[j].append(x)
    out = [(0, j, " — ".join(p) or f"Columna {j + 1}") for j, p in enumerate(partes)]
    out += [(c["fila"] - k + 1 + d, c["col"], c["texto"]) for c in celdas if c["fila"] >= k
            for d in range(c.get("rowspan", 1))]
    return out


def metricas_excel(hojas: list[dict], tablas_ref: list[dict] | None) -> dict:
    hojas = [h for h in hojas if not h["nombre"].endswith(" vista")]    # vista fiel: no es la hoja de datos
    todas = [c for h in hojas for c in h["celdas"]]
    num = sum(1 for c in todas if isinstance(c["v"], (int, float)) and not isinstance(c["v"], bool))
    txt_num = sum(1 for c in todas if isinstance(c["v"], str) and comun.parece_numero(c["v"]))
    out: dict = {"n_hojas": len(hojas), "n_celdas": len(todas), "celdas_num": num, "celdas_texto_numerico": txt_num,
                 "num_tipadas_pct": round(100 * num / (num + txt_num), 1) if num + txt_num else None}
    a1 = [c["v"] for h in hojas for c in h["celdas"] if c["r"] == 1 and c["c"] == 1]
    out["a1_largo"] = int(any(isinstance(v, str) and len(v) > 200 for v in a1))
    out["celdas_f1"] = out["celdas_f1_sinpos"] = None
    if tablas_ref:
        # una sola tabla de referencia por hoja: se mide cada una contra su mejor hoja
        f_pos, f_sin = [], []
        for t in tablas_ref:
            rc = [(a, b, comun.clave_celda(x)) for a, b, x in encabezado_plano(t)
                  if comun.clave_celda(x)]
            if not rc:
                continue
            r0, c0 = min(x[0] for x in rc), min(x[1] for x in rc)
            rel_ref = [(a - r0, b - c0, k) for a, b, k in rc]
            mejor = (0.0, 0.0)
            for h in hojas:
                hc = [(c["r"], c["c"], comun.clave_celda(c["v"])) for c in h["celdas"]
                      if comun.clave_celda(c["v"])]
                if not hc:
                    continue
                hr, hcn = min(x[0] for x in hc), min(x[1] for x in hc)
                rel_h = [(a - hr, b - hcn, k) for a, b, k in hc]
                sin = comun.f1_conjuntos([k for *_, k in rel_ref], [k for *_, k in rel_h]) or 0.0
                pos = comun.f1_conjuntos(rel_ref, rel_h) or 0.0
                if sin > mejor[0] or (sin == mejor[0] and pos > mejor[1]):
                    mejor = (sin, pos)
            f_sin.append(mejor[0])
            f_pos.append(mejor[1])
        if f_pos:
            out["celdas_f1"] = round(statistics.fmean(f_pos), 4)
            out["celdas_f1_sinpos"] = round(statistics.fmean(f_sin), 4)
    return out


def medir_xlsx(xlsx: Path, tablas_ref: list[dict] | None) -> dict:
    try:
        return metricas_excel(_celdas_xlsx(xlsx), tablas_ref)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:200]}


# --------------------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original", type=Path)
    ap.add_argument("salida", type=Path, help=".docx o .xlsx")
    ap.add_argument("--verdad", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    verdad = json.loads(args.verdad.read_text(encoding="utf-8")) if args.verdad else None
    if args.salida.suffix.lower() == ".xlsx":
        res = medir_xlsx(args.salida, verdad["tablas"] if verdad else None)
    else:
        if verdad:
            ref = referencia_de_verdad(verdad)
        else:
            from legereocr import Legere
            cache = comun.DATOS / "ref_ocr" / f"{args.original.stem}_{comun.huella(args.original)}.json"
            with Legere() as ocr:
                ref = referencia_ocr(args.original, ocr, cache)
        pdfs = comun.convertir_a_pdf([args.salida], args.salida.parent / "_render", reutilizar=False)
        res = medir_docx(ref, args.salida, pdfs[args.salida.stem])
        res.pop("pos_errs", None)
    texto = json.dumps(res, indent=1, ensure_ascii=False)
    print(texto)
    if args.json:
        args.json.write_text(texto, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
