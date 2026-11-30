"""Corpus SINTÉTICO de varias páginas con verdad de uniones entre páginas (tablas y párrafos).

Uso:
    .venv\\Scripts\\python.exe -I benchmark\\union\\generar.py [--salida DIR] [--solo caso1,caso2]

python-docx -> LibreOffice (WSL) -> PDF -> PNG limpio y JPG degradado (reusa ``benchmark/word_excel``).
Escribe en ``benchmark/validacion/union_sintetico/`` (gitignorado): docx/, pdf/, img/ (páginas), escaneo/
(un PDF de imágenes por variante, sin capa de texto: entrada del OCR), verdad/<id>.json, manifiesto.json.

La VERDAD sale del PDF de LibreOffice, no de cómo se armó el docx: cada fila de tabla lleva un identificador
único en la columna de descripción («A017») y cada párrafo abre con «PuntoNN:» y cierra con «RefNN.»; se busca en
qué página cae cada marca. Una tabla se parte donde sus identificadores caen en dos páginas consecutivas; un
párrafo, donde su apertura y su cierre caen en dos. Todo es inventado (sin datos reales).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "word_excel"))
import comun  # noqa: E402

DATOS = RAIZ / "benchmark" / "validacion" / "union_sintetico"
ALTO_FILA_CM = 0.75
PALABRAS = ("suministro instalacion revision transporte mantenimiento dotacion montaje calibracion archivo "
            "inspeccion reposicion embalaje bodegaje limpieza soporte capacitacion registro informe").split()
LOREM = ("la entidad contratante declara que el objeto del presente documento se ejecutara conforme a las "
         "condiciones pactadas y a la normativa vigente; las partes acuerdan revisar el avance de manera "
         "periodica, dejar constancia escrita de las observaciones y atender los requerimientos que se "
         "formulen dentro de los plazos establecidos para cada actividad del cronograma").split()
ENCABEZADOS = {3: ["Código", "Descripción", "Valor"], 4: ["Ítem", "Descripción", "Cantidad", "Valor"],
               5: ["Ítem", "Descripción", "Unidad", "Cantidad", "Valor"]}


# ----------------------------------------------------------------------------- docx
def nuevo_doc():
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Arial", Pt(10.5)
    st.paragraph_format.space_after = Pt(0)
    st.paragraph_format.space_before = Pt(0)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.59), Cm(27.94)
    for lado in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, lado, Cm(2.0))
    sec.header.paragraphs[0].text = "ENCABEZADO DEL INFORME SINTETICO"
    pie = sec.footer.paragraphs[0]
    pie.add_run("Pagina ")
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), " PAGE ")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    pie._p.append(fld)
    cuerpo = doc.element.body
    ps = cuerpo.findall(qn("w:p"))
    if ps and not ps[0].xpath(".//w:t"):
        cuerpo.remove(ps[0])
    return doc


def titulo(doc, texto):
    par = doc.add_paragraph()
    r = par.add_run(texto)
    r.bold = True
    return par


def dinero(rng):
    return f"{rng.randint(1, 999)}.{rng.randint(0, 999):03d}"


def filas_tabla(rng, letra, n, ncols, *, numerada, tipo="valores", desde=1):
    """Filas de datos: ``[[celdas]]``. ``tipo``: 'valores' (con números) | 'texto' (sin ningún número)."""
    filas = []
    for i in range(desde, desde + n):
        ident = f"{letra}{i:03d}"
        desc = f"{rng.choice(PALABRAS)} {ident}"
        primera = str(i) if numerada else (f"K{rng.randint(100, 999)}" if tipo == "valores" else rng.choice(
            ["Zona norte", "Zona sur", "Zona este", "Zona oeste", "Sede central"]))
        if tipo == "texto":
            resto = [rng.choice(["Pendiente", "Aprobado", "En curso", "Revisado"]) for _ in range(ncols - 2)]
        else:
            resto = {3: [dinero(rng)], 4: [str(rng.randint(1, 90)), dinero(rng)],
                     5: [rng.choice(["m2", "und", "kg", "ml"]), str(rng.randint(1, 90)), dinero(rng)]}[ncols]
        filas.append([primera, desc] + resto)
    return filas


def tabla(doc, cabecera, filas, *, repetir=False, anchos=None):
    from docx.enum.table import WD_ROW_HEIGHT_RULE
    from docx.oxml import OxmlElement
    from docx.shared import Cm, Pt
    todas = ([cabecera] if cabecera else []) + filas
    nc = len(todas[0])
    explicitos = anchos is not None                      # solo fuerza el ancho de columna si se pidió (no cambia el corpus previo)
    anchos = anchos or [2.2, 7.3] + [(17.5 - 9.5) / (nc - 2)] * (nc - 2)
    t = doc.add_table(rows=len(todas), cols=nc)
    t.style = "Table Grid"
    t.autofit = False
    if explicitos:
        for j, w in enumerate(anchos):
            t.columns[j].width = Cm(w)
    for i, fila in enumerate(todas):
        row = t.rows[i]
        row.height, row.height_rule = Cm(ALTO_FILA_CM), WD_ROW_HEIGHT_RULE.EXACTLY
        if cabecera and i == 0 and repetir:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for j, texto in enumerate(fila):
            celda = t.cell(i, j)
            celda.width = Cm(anchos[j])
            par = celda.paragraphs[0]
            run = par.add_run(texto)
            run.font.size = Pt(9.5)
            run.bold = bool(cabecera and i == 0)
    return t


def parrafo(doc, k, rng, frases, *, justificar, sangria):
    from docx.enum.text import WD_ALIGN_PARAGRAPH as A
    from docx.shared import Cm, Pt
    sentencias = []
    for _ in range(frases):
        n = rng.randint(14, 24)
        ini = rng.randrange(0, len(LOREM) - n)
        sentencias.append(" ".join(LOREM[ini:ini + n]).capitalize() + ".")
    cuerpo = " ".join(sentencias)
    par = doc.add_paragraph(f"Punto{k:02d}: {cuerpo} Ref{k:02d}.")
    par.alignment = A.JUSTIFY if justificar else A.LEFT
    par.paragraph_format.space_after = Pt(6)
    if sangria:
        par.paragraph_format.first_line_indent = Cm(1.0)
    return par


def parrafo_lineas(doc, k, n_lineas, rng, *, cierre_con_punto=True, sangria=False, ancho=84):
    """Párrafo de ``n_lineas`` renglones EXACTOS (saltos de línea) con interlineado fijo de 14 pt (48 por página)."""
    from docx.enum.text import WD_LINE_SPACING
    from docx.shared import Cm, Pt
    par = doc.add_paragraph()
    par.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    par.paragraph_format.line_spacing = Pt(14)
    if sangria:
        par.paragraph_format.first_line_indent = Cm(1.0)
    for i in range(n_lineas):
        palabras = []
        while len(" ".join(palabras)) < ancho:                 # renglón casi lleno, como texto justificado a la izquierda
            palabras.append(rng.choice(LOREM))
        base = " ".join(palabras)
        if i == 0:
            base = f"Punto{k:02d}: " + base
        if i == n_lineas - 1:
            base = base.rstrip() + f" Ref{k:02d}" + ("." if cierre_con_punto else "")
        par.add_run(base)
        if i < n_lineas - 1:
            par.add_run().add_break()
    return par


# ----------------------------------------------------------------------------- casos
def c_partida(rng, doc, v, *, repetir, numerada, tipo="valores"):
    nc = (3, 4, 5)[v % 3]
    if v % 2:
        titulo(doc, "Cuadro 1. Relacion de actividades")
    n = rng.randint(48, 62)
    cab = ENCABEZADOS[nc] if tipo == "valores" else ["Zona", "Descripción", "Estado", "Revisión", "Notas"][:nc]
    tabla(doc, cab, filas_tabla(rng, "A", n, nc, numerada=numerada, tipo=tipo), repetir=repetir)
    return {"tablas": ["A"]}


def c_distintas(rng, doc, v, *, titulo2, reinicia, con_total):
    nc = (3, 4, 5)[v % 3]
    cab = ENCABEZADOS[nc]
    numerada = reinicia or v % 2 == 0
    tabla(doc, cab, filas_tabla(rng, "A", 25, nc, numerada=numerada) +
          ([["", "Total", *[""] * (nc - 3), dinero(rng)]] if con_total else []))
    doc.add_page_break()
    if titulo2:
        titulo(doc, "Cuadro 2. Relacion de precios unitarios")
    tabla(doc, cab, filas_tabla(rng, "B", 18, nc, numerada=numerada))
    return {"tablas": ["A", "B"]}


def c_tabla_texto(rng, doc, v):
    from docx.shared import Pt
    nc = (3, 4, 5)[v % 3]
    tabla(doc, ENCABEZADOS[nc], filas_tabla(rng, "A", 24, nc, numerada=False))
    par = doc.add_paragraph("Fuente: elaboracion propia con datos del periodo. Las cifras se expresan en pesos corrientes.")
    par.paragraph_format.space_before = Pt(6)
    doc.add_page_break()
    tabla(doc, ENCABEZADOS[nc], filas_tabla(rng, "B", 16, nc, numerada=False))
    return {"tablas": ["A", "B"], "pars": []}


def c_tabla_texto_corrido(rng, doc, v):
    nc = (3, 4, 5)[v % 3]
    tabla(doc, ENCABEZADOS[nc], filas_tabla(rng, "A", 27, nc, numerada=True))
    for k in range(1, 5):
        parrafo(doc, k, rng, 7, justificar=True, sangria=bool(v % 2))
    return {"tablas": ["A"]}


def c_parrafo_partido(rng, doc, v):
    for k in range(1, 12):
        parrafo(doc, k, rng, rng.randint(4, 9), justificar=bool(v % 2), sangria=v % 4 in (1, 2))
    return {}


def c_parrafo_fin(rng, doc, v):
    """Primera página de 48 renglones; el último párrafo acaba justo en el fin de página, con punto."""
    for k, n in enumerate([10, 14, 8, 16], 1):
        parrafo_lineas(doc, k, n, rng, sangria=bool(v % 2))
    parrafo_lineas(doc, 5, 9, rng, sangria=bool(v % 2))
    parrafo_lineas(doc, 6, 12, rng, sangria=bool(v % 2))
    return {}


def c_parrafo_corte_exacto(rng, doc, v):
    """El renglón 48 es de mitad de párrafo: el párrafo 3 sigue en la página 2 (renglones exactos)."""
    parrafo_lineas(doc, 1, 20, rng, sangria=bool(v % 2))
    parrafo_lineas(doc, 2, 18, rng, sangria=bool(v % 2))
    parrafo_lineas(doc, 3, 16, rng, sangria=bool(v % 2))
    parrafo_lineas(doc, 4, 10, rng, sangria=bool(v % 2))
    return {}


CASOS = {
    "tabla_partida_con_cabecera": (6, lambda r, d, v: c_partida(r, d, v, repetir=True, numerada=v % 2 == 0)),
    "tabla_partida_sin_cabecera_numerada": (4, lambda r, d, v: c_partida(r, d, v, repetir=False, numerada=True)),
    "tabla_partida_sin_cabecera_valores": (3, lambda r, d, v: c_partida(r, d, v, repetir=False, numerada=False)),
    "tabla_partida_sin_cabecera_texto": (2, lambda r, d, v: c_partida(r, d, v, repetir=False, numerada=False,
                                                                       tipo="texto")),
    "distintas_con_titulo": (4, lambda r, d, v: c_distintas(r, d, v, titulo2=True, reinicia=False, con_total=False)),
    "distintas_sin_titulo_numeracion_reinicia": (3, lambda r, d, v: c_distintas(r, d, v, titulo2=False, reinicia=True,
                                                                                con_total=False)),
    "distintas_con_total": (3, lambda r, d, v: c_distintas(r, d, v, titulo2=False, reinicia=False, con_total=True)),
    "tabla_seguida_de_texto": (3, c_tabla_texto),
    "tabla_y_texto_corrido": (2, c_tabla_texto_corrido),
    "parrafo_partido": (6, c_parrafo_partido),
    "parrafo_acaba_en_fin_de_pagina": (4, c_parrafo_fin),
    "parrafo_corte_exacto": (4, c_parrafo_corte_exacto),
}


# ----------------------------------------------------------------------------- casos ADVERSOS
# Tablas DISTINTAS que llegan hasta el pie (30 filas) y con igual número de columnas: la regla de Paddle las une;
# aquí se mide que una subida de recall no se compre con fusiones falsas.
def _distintas_llenas(rng, doc, v, *, cab_a=None, cab_b=None, tipo_a="valores", tipo_b="valores", anchos_b=None,
                      numerada=False):
    nc = (3, 4, 5)[v % 3]
    tabla(doc, cab_a and cab_a[:nc], filas_tabla(rng, "A", 30 if not cab_a else 29, nc, numerada=numerada, tipo=tipo_a))
    doc.add_page_break()
    tabla(doc, cab_b and cab_b[:nc], filas_tabla(rng, "B", 14, nc, numerada=numerada, tipo=tipo_b),
          anchos=anchos_b and (anchos_b + [(17.5 - sum(anchos_b)) / (nc - 2)] * (nc - 2)))
    return {"tablas": ["A", "B"]}


def c_adv_tipos(rng, doc, v):
    return _distintas_llenas(rng, doc, v, tipo_b="texto")


def c_adv_anchos(rng, doc, v):
    return _distintas_llenas(rng, doc, v, anchos_b=[3.0, 6.5])


def c_adv_cabecera_distinta(rng, doc, v):
    return _distintas_llenas(rng, doc, v, cab_a=ENCABEZADOS[(3, 4, 5)[v % 3]],
                             cab_b=["Zona", "Responsable", "Estado", "Revisión", "Notas"])


def c_adv_parrafo_pie_sin_punto(rng, doc, v):
    """El último párrafo de la página 1 acaba en el último renglón SIN punto (ítem de lista); el siguiente es otro."""
    for k, n in enumerate([10, 14, 8, 12], 1):
        parrafo_lineas(doc, k, n, rng, sangria=bool(v % 2), ancho=80)
    parrafo_lineas(doc, 5, 4, rng, sangria=bool(v % 2), cierre_con_punto=False, ancho=80)
    parrafo_lineas(doc, 6, 9, rng, sangria=bool(v % 2), ancho=80)
    parrafo_lineas(doc, 7, 12, rng, sangria=bool(v % 2), ancho=80)
    return {}


def c_adv_parrafo_ancho(rng, doc, v):
    """Renglones de largo fijo distinto del de los demás casos; el párrafo 3 cruza el salto de página."""
    ancho = (58, 70, 96)[v % 3]
    parrafo_lineas(doc, 1, 20, rng, sangria=bool(v % 2), ancho=ancho)
    parrafo_lineas(doc, 2, 18, rng, sangria=bool(v % 2), ancho=ancho)
    parrafo_lineas(doc, 3, 16, rng, sangria=bool(v % 2), ancho=ancho)
    parrafo_lineas(doc, 4, 10, rng, sangria=bool(v % 2), ancho=ancho)
    return {}


CASOS.update({
    "adv_distintas_sin_cabecera_tipos": (3, c_adv_tipos),
    "adv_distintas_sin_cabecera_anchos": (3, c_adv_anchos),
    "adv_distintas_cabecera_distinta": (3, c_adv_cabecera_distinta),
    "adv_parrafo_pie_sin_punto": (3, c_adv_parrafo_pie_sin_punto),
    "adv_parrafo_ancho_fijo": (3, c_adv_parrafo_ancho),
})


# ----------------------------------------------------------------------------- verdad desde el PDF
def verdad_desde_pdf(ext: dict, meta: dict) -> dict:
    """Páginas (0-based) de cada marca y, por salto de página, si hay tabla o párrafo partido."""
    tabla_paginas: dict[str, set[int]] = {}
    ini: dict[int, int] = {}
    fin: dict[int, int] = {}
    for ip, pg in enumerate(ext["paginas"]):
        for w in pg["palabras"]:
            t = w["t"]
            m = re.fullmatch(r"([AB])\d{3}", t)
            if m:
                tabla_paginas.setdefault(m.group(1), set()).add(ip)
            m = re.fullmatch(r"Punto(\d\d):?", t)
            if m:
                ini[int(m.group(1))] = ip
            m = re.fullmatch(r"Ref(\d\d)\.?", t)
            if m:
                fin[int(m.group(1))] = ip
    n = len(ext["paginas"])
    saltos = []
    for b in range(n - 1):
        saltos.append({
            "salto": b,                                    # entre la página b y la b+1 (0-based)
            "tabla_partida": any(b in ps and (b + 1) in ps for ps in tabla_paginas.values()),
            "parrafo_partido": any(ini.get(k, -1) == b and fin.get(k, -1) == b + 1 for k in ini),
        })
    return {"n_paginas": n, "saltos": saltos, "tabla_paginas": {k: sorted(v) for k, v in tabla_paginas.items()},
            "parrafos": {str(k): [ini.get(k), fin.get(k)] for k in sorted(ini)}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", type=Path, default=DATOS)
    ap.add_argument("--solo", default="")
    ap.add_argument("--prueba", action="store_true",
                    help="conjunto de PRUEBA (ids con sufijo _pr): otras semillas y otra combinación de columnas/sangría; "
                         "no se mira al afinar umbrales")
    ap.add_argument("--v0", type=int, default=0, help="desplazamiento de las variantes (con --prueba, 7)")
    args = ap.parse_args()
    import numpy as np
    import pypdfium2 as pdfium
    from PIL import Image

    sal: Path = args.salida
    for sub in ("docx", "pdf", "img", "escaneo", "verdad"):
        (sal / sub).mkdir(parents=True, exist_ok=True)
    elegidos = [c for c in CASOS if not args.solo or c in args.solo.split(",")]
    ids, metas = [], {}
    for ci, caso in enumerate(elegidos):
        n_var, fn = CASOS[caso]
        for v in range(n_var):
            v += args.v0
            i = f"{caso}_{v + 1}" + ("_pr" if args.prueba else "")
            doc = nuevo_doc()
            semilla = (9000 if args.prueba else 5000) + 100 * ci + v
            metas[i] = {"caso": caso, **(fn(random.Random(semilla), doc, v) or {})}
            doc.save(sal / "docx" / f"{i}.docx")
            ids.append(i)
    pdfs = comun.convertir_a_pdf([sal / "docx" / f"{i}.docx" for i in ids], sal / "pdf", reutilizar=False)
    for _ in range(3):                                   # LibreOffice falla a veces: reintenta solo los que faltan
        faltan = [sal / "docx" / f"{i}.docx" for i in ids if pdfs.get(i) is None]
        if not faltan:
            break
        pdfs.update(comun.convertir_a_pdf(faltan, sal / "pdf", reutilizar=False))
    manifiesto = []
    for n, i in enumerate(ids):
        pdf = pdfs.get(i)
        if pdf is None:
            print(f"FALLO conversion {i}", file=sys.stderr)
            continue
        ext = comun.extraer_pdf(pdf)
        verdad = {"id": i, **metas[i], **verdad_desde_pdf(ext, metas[i])}
        (sal / "verdad" / f"{i}.json").write_text(json.dumps(verdad, ensure_ascii=False), encoding="utf-8")
        pd = pdfium.PdfDocument(str(pdf))
        limpias, degradadas = [], []
        for ip in range(len(pd)):
            im = pd[ip].render(scale=comun.DPI / 72).to_pil().convert("RGB")
            im.save(sal / "img" / f"{i}_p{ip + 1}_limpio.png")
            limpias.append(im)
            jpg = _degradar(np.asarray(im), n * 7 + ip)
            (sal / "img" / f"{i}_p{ip + 1}_deg.jpg").write_bytes(jpg)
            degradadas.append(Image.open(sal / "img" / f"{i}_p{ip + 1}_deg.jpg").convert("RGB"))
        pd.close()
        for var, imgs in (("limpio", limpias), ("deg", degradadas)):
            imgs[0].save(sal / "escaneo" / f"{i}_{var}.pdf", save_all=True, append_images=imgs[1:],
                         resolution=float(comun.DPI))
        manifiesto.append({"id": i, "caso": metas[i]["caso"], "n_paginas": verdad["n_paginas"],
                           "verdad": str(sal / "verdad" / f"{i}.json"),
                           "limpio": str(sal / "escaneo" / f"{i}_limpio.pdf"),
                           "degradado": str(sal / "escaneo" / f"{i}_deg.pdf")})
        print(i, verdad["n_paginas"], "pag", [s for s in verdad["saltos"] if s["tabla_partida"] or s["parrafo_partido"]])
    ruta_man = sal / "manifiesto.json"
    if (args.solo or args.prueba) and ruta_man.exists():                  # con --solo se AÑADE al manifiesto, no lo reemplaza
        previo = [m for m in json.loads(ruta_man.read_text(encoding="utf-8")) if m["id"] not in ids]
        manifiesto = previo + manifiesto
    ruta_man.write_text(json.dumps(manifiesto, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(manifiesto)} documentos en {sal}")
    return 0


def _degradar(img_rgb, semilla: int) -> bytes:
    import cv2
    import numpy as np
    rng = np.random.default_rng(semilla)
    img = cv2.GaussianBlur(img_rgb.astype(np.float32), (0, 0), 0.8)
    img += rng.normal(0, 7, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 0.7 if semilla % 2 == 0 else -0.7, 1.0)
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    return cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()


if __name__ == "__main__":
    raise SystemExit(main())
