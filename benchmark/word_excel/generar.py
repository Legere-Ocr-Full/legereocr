"""Corpus SINTÉTICO con verdad para medir Word/Excel.

Uso:
    .venv\\Scripts\\python.exe -I benchmark\\word_excel\\generar.py [--salida DIR] [--solo id1,id2]

Genera ~12 documentos de una página con python-docx, los convierte a PDF con LibreOffice
(WSL) y escribe en ``benchmark/validacion/word_excel_sintetico/`` (gitignorado):
    docx/<id>.docx          fuente
    pdf/<id>.pdf            PDF de LibreOffice (la VERDAD sale de aquí)
    img/<id>_limpio.png     raster a 200 dpi
    img/<id>_deg.jpg        degradado: ruido + desenfoque + giro ±0.7° + JPEG 70
    verdad/<id>.json        palabras (caja pt, tamaño, negrita), imágenes y tablas
    manifiesto.json
Todo es inventado; el número de contrato es siempre 202600000926.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import comun  # noqa: E402

FUENTES = Path(r"C:\Windows\Fonts")
CONTRATO = "202600000926"
LOREM = ("la entidad contratante declara que el objeto del presente documento se ejecutara conforme a las "
         "condiciones pactadas y a la normativa vigente; las partes acuerdan revisar el avance de manera "
         "periodica, dejar constancia escrita de las observaciones y atender los requerimientos que se "
         "formulen dentro de los plazos establecidos para cada actividad del cronograma").split()


def frase(rng: random.Random, n: int) -> str:
    ini = rng.randrange(0, len(LOREM) - n)
    t = " ".join(LOREM[ini:ini + n])
    return t[0].upper() + t[1:] + "."


def parrafo_largo(rng: random.Random, frases: int, n: int = 22) -> str:
    return " ".join(frase(rng, n) for _ in range(frases))


# ------------------------------------------------------------------------ imágenes
def hacer_logo(ruta: Path, texto: str, ancho: int, alto: int, color: tuple, forma: str = "rect") -> None:
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (ancho, alto), "white")
    d = ImageDraw.Draw(im)
    if forma == "circulo":
        d.ellipse((4, 4, ancho - 5, alto - 5), fill=color)
    else:
        d.rectangle((4, 4, ancho - 5, alto - 5), fill=color)
        d.rectangle((4, alto // 2, ancho - 5, alto - 5), fill=tuple(max(0, c - 70) for c in color))
    f = ImageFont.truetype(str(FUENTES / "arialbd.ttf"), max(14, alto // 4))
    d.text((ancho // 2, alto // 3), texto, fill="white", font=f, anchor="mm")
    d.text((ancho // 2, alto * 3 // 4), "SINTETICO", fill="white",
           font=ImageFont.truetype(str(FUENTES / "arial.ttf"), max(10, alto // 7)), anchor="mm")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    im.save(ruta)


# --------------------------------------------------------------------- python-docx
def nuevo_doc(tam_base: float = 10.5, horizontal: bool = False, margen_cm: float = 2.0):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Cm, Pt
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Arial"
    st.font.size = Pt(tam_base)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.space_before = Pt(0)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.59), Cm(27.94)
    if horizontal:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for lado in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, lado, Cm(margen_cm))
    return doc


def p(doc_o_celda, texto="", *, tam=None, negrita=False, cursiva=False, alin=None, antes=None, despues=None,
      sangria_cm=None, primera_cm=None):
    from docx.enum.text import WD_ALIGN_PARAGRAPH as A
    from docx.shared import Cm, Pt
    par = doc_o_celda.add_paragraph()
    if texto:
        r = par.add_run(texto)
        r.bold = negrita or None
        r.italic = cursiva or None
        if tam:
            r.font.size = Pt(tam)
    if alin:
        par.alignment = {"c": A.CENTER, "d": A.RIGHT, "j": A.JUSTIFY, "i": A.LEFT}[alin]
    pf = par.paragraph_format
    if antes is not None:
        pf.space_before = Pt(antes)
    if despues is not None:
        pf.space_after = Pt(despues)
    if sangria_cm:
        pf.left_indent = Cm(sangria_cm)
    if primera_cm:
        pf.first_line_indent = Cm(primera_cm)
    return par


def run(par, texto, *, tam=None, negrita=False, cursiva=False):
    from docx.shared import Pt
    r = par.add_run(texto)
    r.bold = negrita or None
    r.italic = cursiva or None
    if tam:
        r.font.size = Pt(tam)
    return r


def quitar_parrafo_inicial(doc) -> None:
    cuerpo = doc.element.body
    ps = cuerpo.findall("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p")
    if ps and not ps[0].xpath(".//w:t"):
        cuerpo.remove(ps[0])


def tabla(doc, filas: list[list[str]], anchos_cm: list[float], *, reglas: bool, combinadas=(), negrita_fila0=True,
          der: tuple = (), tam=None, alto_fila_cm=None, negrita_ultima=False, girar: tuple = ()):
    """Crea una tabla y devuelve su descripción de verdad.

    ``combinadas``: (r0, c0, r1, c1). ``der``: columnas alineadas a la derecha.
    ``girar``: celdas (r, c) con texto girado 90 grados.
    """
    from docx.enum.text import WD_ALIGN_PARAGRAPH as A
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    nf, nc = len(filas), len(anchos_cm)
    t = doc.add_table(rows=nf, cols=nc)
    if reglas:
        t.style = "Table Grid"
    t.autofit = False
    for c, w in enumerate(anchos_cm):
        for r in range(nf):
            t.cell(r, c).width = Cm(w)
    cubiertas = set()
    for (r0, c0, r1, c1) in combinadas:
        t.cell(r0, c0).merge(t.cell(r1, c1))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if (r, c) != (r0, c0):
                    cubiertas.add((r, c))
    for r in range(nf):
        for c in range(nc):
            if (r, c) in cubiertas:
                continue
            celda = t.cell(r, c)
            par = celda.paragraphs[0]
            par.paragraph_format.space_after = Pt(1)
            par.paragraph_format.space_before = Pt(1)
            run_ = par.add_run(filas[r][c])
            if tam:
                run_.font.size = Pt(tam)
            if (negrita_fila0 and r == 0) or (negrita_ultima and r == nf - 1):
                run_.bold = True
            if c in der and r > 0:
                par.alignment = A.RIGHT
            if (r, c) in girar:
                tcpr = celda._tc.get_or_add_tcPr()
                td = OxmlElement("w:textDirection")
                td.set(qn("w:val"), "btLr")
                tcpr.append(td)
    if alto_fila_cm:
        for fila in t.rows:
            fila.height = Cm(alto_fila_cm)
    # verdad
    spans = {(r0, c0): (r1 - r0 + 1, c1 - c0 + 1) for (r0, c0, r1, c1) in combinadas}
    grid = []
    for r in range(nf):
        fila = []
        for c in range(nc):
            if (r, c) in cubiertas:
                continue
            rs, cs = spans.get((r, c), (1, 1))
            fila.append({"texto": filas[r][c], "rowspan": rs, "colspan": cs, "fila": r, "col": c})
        grid.append(fila)
    return {"n_filas": nf, "n_columnas": nc, "reglas": reglas, "filas": grid,
            "html": comun.tabla_a_html(grid)}


def sin_bordes_layout(doc, filas: int, anchos_cm: list[float]):
    from docx.shared import Cm
    t = doc.add_table(rows=filas, cols=len(anchos_cm))
    t.autofit = False
    for c, w in enumerate(anchos_cm):
        for r in range(filas):
            t.cell(r, c).width = Cm(w)
    return t


def poner_imagen(celda, ruta: Path, ancho_cm: float, alin: str = "i"):
    from docx.enum.text import WD_ALIGN_PARAGRAPH as A
    from docx.shared import Cm
    par = celda.paragraphs[0]
    par.alignment = {"c": A.CENTER, "d": A.RIGHT, "i": A.LEFT}[alin]
    par.add_run().add_picture(str(ruta), width=Cm(ancho_cm))


def tab_stops(par, posiciones_cm: list[float], lider: bool = False):
    from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
    from docx.shared import Cm
    for x in posiciones_cm:
        par.paragraph_format.tab_stops.add_tab_stop(
            Cm(x), WD_TAB_ALIGNMENT.LEFT, WD_TAB_LEADER.LINES if lider else WD_TAB_LEADER.SPACES)


def columnas(doc, n: int = 2) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    sect = doc.sections[0]._sectPr
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), "567")
    sect.append(cols)


# ----------------------------------------------------------------------- documentos
def d_oficio_logos(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    izq, der = ctx["tmp"] / "logo_izq.png", ctx["tmp"] / "logo_der.png"
    hacer_logo(izq, "ALCALDIA", 360, 220, (30, 90, 170))
    hacer_logo(der, "SELLO", 300, 300, (170, 40, 40), "circulo")
    t = sin_bordes_layout(doc, 1, [3.6, 10.4, 3.4])
    poner_imagen(t.cell(0, 0), izq, 3.2, "i")
    c = t.cell(0, 1)
    c.paragraphs[0].alignment = 1
    run(c.paragraphs[0], "ENTIDAD DE PRUEBA SINTETICA", tam=14, negrita=True)
    p(c, "Oficina de contratacion", tam=11, alin="c")
    poner_imagen(t.cell(0, 2), der, 2.6, "d")
    p(doc, f"Oficio No. {CONTRATO}", negrita=True, antes=14)
    p(doc, "Bogota D.C., 18 de octubre de 2026", antes=2, despues=10)
    p(doc, "Senor", despues=0)
    p(doc, "Representante legal", despues=0)
    p(doc, "Asunto: respuesta a solicitud", negrita=True, despues=10)
    for _ in range(3):
        p(doc, parrafo_largo(rng, 3), alin="j", despues=8)
    p(doc, "Cordialmente,", antes=14, despues=26)
    p(doc, "Nombre Apellido Inventado", negrita=True, despues=0)
    p(doc, "Jefe de oficina", despues=0)
    return []


def d_oficio_sello(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    izq = ctx["tmp"] / "logo_solo.png"
    hacer_logo(izq, "MUNICIPIO", 500, 160, (20, 120, 80))
    t = sin_bordes_layout(doc, 1, [7.0, 10.0])
    poner_imagen(t.cell(0, 0), izq, 6.0, "i")
    p(t.cell(0, 1), "Resolucion de ejemplo", tam=13, negrita=True, alin="d")
    p(t.cell(0, 1), f"Expediente {CONTRATO}", alin="d")
    p(doc, "CONSIDERACIONES", tam=12, negrita=True, alin="c", antes=18, despues=8)
    for _ in range(4):
        p(doc, parrafo_largo(rng, 3), alin="j", despues=6, primera_cm=1.0)
    p(doc, "RESUELVE", tam=12, negrita=True, alin="c", antes=10, despues=6)
    p(doc, parrafo_largo(rng, 2), alin="j")
    return []


def hacer_sello_transparente(ruta: Path, lado: int, color: tuple) -> None:
    """Sello circular de anillos y texto, RGBA: el fondo es transparente (se ve el texto de debajo)."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGBA", (lado, lado), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    tinta = color + (200,)
    for k, g in ((3, 8), (3, lado // 7)):
        d.ellipse((g, g, lado - g, lado - g), outline=tinta, width=k + lado // 60)
    f = ImageFont.truetype(str(FUENTES / "arialbd.ttf"), max(12, lado // 6))
    d.text((lado // 2, lado * 2 // 5), "RECIBIDO", fill=tinta, font=f, anchor="mm")
    d.text((lado // 2, lado * 3 // 5), "SINTETICO", fill=tinta,
           font=ImageFont.truetype(str(FUENTES / "arial.ttf"), max(10, lado // 9)), anchor="mm")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    im.save(ruta)


def hacer_firma_transparente(ruta: Path, ancho: int, alto: int, color: tuple) -> None:
    """Garabato de firma, RGBA con fondo transparente."""
    import math
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (ancho, alto), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pts = [(int(ancho * (0.05 + 0.9 * t / 120)),
            int(alto * (0.5 + 0.38 * math.sin(t / 7.0) * math.cos(t / 23.0)))) for t in range(121)]
    d.line(pts, fill=color + (255,), width=max(3, alto // 22), joint="curve")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    im.save(ruta)


def flotante_sobre_parrafo(par, ruta: Path, ancho_cm: float, x_cm: float, y_cm: float) -> None:
    """Imagen flotante DELANTE del texto, anclada al párrafo (``x_cm`` desde la columna, ``y_cm`` desde el
    párrafo; negativo = hacia arriba). El texto no se mueve ni se parte."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm
    run_ = par.add_run()
    run_.add_picture(str(ruta), width=Cm(ancho_cm))
    inline = run_._r.find(".//" + qn("wp:inline"))
    ancla = OxmlElement("wp:anchor")
    for k, v in (("distT", "0"), ("distB", "0"), ("distL", "0"), ("distR", "0"), ("simplePos", "0"),
                 ("relativeHeight", "251658240"), ("behindDoc", "0"), ("locked", "0"),
                 ("layoutInCell", "1"), ("allowOverlap", "1")):
        ancla.set(k, v)
    sp = OxmlElement("wp:simplePos"); sp.set("x", "0"); sp.set("y", "0")
    ancla.append(sp)
    for eje, rel, valor in (("H", "column", x_cm), ("V", "paragraph", y_cm)):
        pos = OxmlElement(f"wp:position{eje}")
        pos.set("relativeFrom", rel)
        off = OxmlElement("wp:posOffset")
        off.text = str(int(Cm(valor)))
        pos.append(off)
        ancla.append(pos)
    for hijo in list(inline):
        if hijo.tag == qn("wp:extent"):
            ancla.append(hijo)
    ee = OxmlElement("wp:effectExtent")
    for k in ("l", "t", "r", "b"):
        ee.set(k, "0")
    ancla.append(ee)
    ancla.append(OxmlElement("wp:wrapNone"))
    for hijo in list(inline):
        if hijo.tag in (qn("wp:docPr"), qn("wp:cNvGraphicFramePr"), qn("a:graphic")):
            ancla.append(hijo)
    inline.getparent().replace(inline, ancla)


def d_oficio_sello_firma(doc, rng, ctx):
    """Sello de color encima de la firma y del texto del firmante (imágenes flotantes, la verdad sale del PDF)."""
    quitar_parrafo_inicial(doc)
    logo = ctx["tmp"] / "logo_sf.png"
    hacer_logo(logo, "SECRETARIA", 460, 150, (30, 90, 170))
    sello, firma = ctx["tmp"] / "sello_sf.png", ctx["tmp"] / "firma_sf.png"
    hacer_sello_transparente(sello, 330, (190, 30, 30))
    hacer_firma_transparente(firma, 520, 190, (20, 30, 150))
    doc.add_paragraph().add_run().add_picture(str(logo), width=__import__("docx").shared.Cm(5.0))
    p(doc, f"Oficio No. {CONTRATO}", negrita=True, antes=10)
    p(doc, "Bogota D.C., 18 de octubre de 2026", antes=2, despues=10)
    for _ in range(3):
        p(doc, parrafo_largo(rng, 3), alin="j", despues=8)
    p(doc, "Cordialmente,", antes=14, despues=40)
    nombre = p(doc, "Nombre Apellido Inventado", negrita=True, despues=0)
    p(doc, "Jefe de oficina", despues=0)
    p(doc, "Radicado de salida sintetico", despues=0)
    flotante_sobre_parrafo(nombre, firma, 5.2, 0.2, -1.6)
    flotante_sobre_parrafo(nombre, sello, 3.4, 3.6, -1.9)
    ctx["firmas"] = {"firma": True, "sello": True, "rotulos": []}
    return []


def _base_oficio(doc, rng, ctx, nombre_logo):
    quitar_parrafo_inicial(doc)
    logo = ctx["tmp"] / nombre_logo
    hacer_logo(logo, "SECRETARIA", 460, 150, (30, 90, 170))
    doc.add_paragraph().add_run().add_picture(str(logo), width=__import__("docx").shared.Cm(5.0))
    p(doc, f"Oficio No. {CONTRATO}", negrita=True, antes=10)
    for _ in range(3):
        p(doc, parrafo_largo(rng, 3), alin="j", despues=8)
    p(doc, "Cordialmente,", antes=14, despues=40)


def d_oficio_firma_rotulo(doc, rng, ctx):
    """Rotulo «Firma:» con la firma manuscrita (garabato de color) justo al lado/encima: estado `si`."""
    _base_oficio(doc, rng, ctx, "logo_fr.png")
    firma = ctx["tmp"] / "firma_fr.png"
    hacer_firma_transparente(firma, 520, 190, (20, 30, 150))
    rot = p(doc, "Firma:", negrita=True, despues=0)
    p(doc, "Nombre Apellido Inventado", despues=0)
    flotante_sobre_parrafo(rot, firma, 5.0, 1.8, -1.7)
    ctx["firmas"] = {"firma": True, "sello": False, "rotulos": ["si"]}
    return []


def d_oficio_firma_vacia(doc, rng, ctx):
    """Rotulo «Firma:» sin firma: estado `no`."""
    _base_oficio(doc, rng, ctx, "logo_fv.png")
    p(doc, "Firma:", negrita=True, despues=0)
    p(doc, "Nombre Apellido Inventado", despues=0)
    ctx["firmas"] = {"firma": False, "sello": False, "rotulos": ["no"]}
    return []


def d_oficio_solo_sello(doc, rng, ctx):
    """Sello de recibido sobre la zona del rotulo «Firma:», sin firma: hay sello, el estado es `no`."""
    _base_oficio(doc, rng, ctx, "logo_ss.png")
    sello = ctx["tmp"] / "sello_ss.png"
    hacer_sello_transparente(sello, 330, (190, 30, 30))
    rot = p(doc, "Firma:", negrita=True, despues=0)
    p(doc, "Nombre Apellido Inventado", despues=0)
    flotante_sobre_parrafo(rot, sello, 3.4, 6.5, -1.5)
    ctx["firmas"] = {"firma": False, "sello": True, "rotulos": ["no"]}
    return []


def d_acta(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    p(doc, "ACTA DE REUNION", tam=16, negrita=True, alin="c", despues=2)
    p(doc, f"Comite de seguimiento - Contrato {CONTRATO}", tam=12, alin="c", despues=12)
    par = p(doc, "", despues=6)
    run(par, "Fecha: ", negrita=True)
    run(par, "18 de octubre de 2026.   ")
    run(par, "Lugar: ", negrita=True)
    run(par, "sala de juntas.")
    p(doc, "1. Orden del dia", tam=12, negrita=True, antes=8, despues=4)
    for i in range(3):
        p(doc, f"{chr(97 + i)}) {frase(rng, 7)}", sangria_cm=1.0, despues=2)
    p(doc, "2. Desarrollo", tam=12, negrita=True, antes=8, despues=4)
    for _ in range(3):
        p(doc, parrafo_largo(rng, 3), alin="j", despues=6)
    p(doc, "3. Compromisos", tam=12, negrita=True, antes=8, despues=4)
    p(doc, parrafo_largo(rng, 2), alin="j")
    p(doc, "Firman los asistentes", cursiva=True, alin="c", antes=12)
    return []


def d_acta_tamanos(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    p(doc, "INFORME GENERAL", tam=22, negrita=True, alin="c", despues=6)
    p(doc, "Resumen ejecutivo del periodo", tam=14, alin="c", despues=14)
    p(doc, "Antecedentes", tam=12, negrita=True, despues=4)
    p(doc, parrafo_largo(rng, 4), tam=10, alin="j", despues=8)
    p(doc, "Resultados", tam=12, negrita=True, despues=4)
    p(doc, parrafo_largo(rng, 4), tam=10, alin="j", despues=8)
    p(doc, "Notas al pie del informe", tam=8, negrita=True, despues=2)
    p(doc, parrafo_largo(rng, 3, 18), tam=8, alin="j", despues=2)
    p(doc, "Documento inventado para pruebas.", tam=7, cursiva=True, alin="d", antes=6)
    return []


def d_formulario(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    p(doc, "FORMULARIO DE REGISTRO", tam=14, negrita=True, alin="c", despues=12)
    campos = [("Nombre:", "Apellido:"), ("Documento:", "Telefono:"), ("Direccion:", "Ciudad:"),
              ("Cargo:", "Dependencia:")]
    for a, b in campos:
        par = p(doc, "", despues=10)
        tab_stops(par, [8.0, 8.4, 17.0], lider=True)
        par.paragraph_format.tab_stops  # noqa: B018
        run(par, a)
        run(par, "\t\t")
        run(par, b)
        run(par, "\t")
    par = p(doc, "", despues=10)
    tab_stops(par, [17.0], lider=True)
    run(par, "Observaciones:")
    run(par, "\t")
    par = p(doc, "", despues=4, antes=6)
    run(par, "Tipo de tramite:", negrita=True)
    for opc in ("Solicitud", "Queja", "Reclamo", "Sugerencia"):
        par = p(doc, "", despues=3, sangria_cm=1.0)
        run(par, "\u2610  " + opc)
    par = p(doc, "", antes=10, despues=2)
    tab_stops(par, [9.0], lider=False)
    run(par, f"Radicado: {CONTRATO}\tFecha: ____/____/______")
    p(doc, "Firma del solicitante", antes=24, despues=0)
    return []


def d_formulario_tabla(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    p(doc, "FICHA DE DATOS", tam=14, negrita=True, alin="c", despues=10)
    filas = [["Campo", "Valor"], ["Numero de contrato", CONTRATO], ["Objeto", "Suministro de papeleria"],
             ["Valor", "$ 12.500.000"], ["Plazo", "90 dias"], ["Supervisor", "Nombre Inventado"]]
    t = tabla(doc, filas, [6.0, 11.0], reglas=True)
    p(doc, "Marque lo que corresponda:", negrita=True, antes=12, despues=4)
    for o in ("Cumple requisitos", "Aporta garantia", "Requiere anticipo"):
        p(doc, "\u2610  " + o, sangria_cm=0.8, despues=3)
    return [t]


def d_tabla_reglada(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    p(doc, "CUADRO DE ACTIVIDADES", tam=14, negrita=True, alin="c", despues=10)
    filas = [["Item", "Descripcion", "Responsable", "", "Estado"],
             ["", "", "Area", "Persona", ""],
             ["1", "Alistamiento", "Compras", "Persona A", "Listo"],
             ["", "Instalacion", "Compras", "Persona B", "En curso"],
             ["2", "Pruebas", "Calidad", "Persona C", "Pendiente"],
             ["3", "Entrega final", "Gerencia", "Persona D", "Pendiente"]]
    comb = [(0, 0, 1, 0), (0, 1, 1, 1), (0, 2, 0, 3), (0, 4, 1, 4), (2, 0, 3, 0)]
    t = tabla(doc, filas, [1.6, 5.0, 3.6, 3.8, 3.4], reglas=True, combinadas=comb)
    p(doc, parrafo_largo(rng, 2), alin="j", antes=12)
    return [t]


def d_tabla_sin_reglas(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    p(doc, "RELACION DE PAGOS", tam=14, negrita=True, alin="c", despues=10)
    p(doc, f"Contrato {CONTRATO}", despues=8)
    filas = [["Concepto", "Cantidad", "Valor unitario", "Valor total"],
             ["Papel carta", "10", "$ 15.000", "$ 150.000"],
             ["Tinta negra", "4", "$ 89.900", "$ 359.600"],
             ["Carpetas", "120", "$ 1.250", "$ 150.000"],
             ["Servicio de entrega", "1", "$ 574.967", "$ 574.967"],
             ["TOTAL", "", "", "$ 1.234.567"]]
    t = tabla(doc, filas, [6.0, 2.6, 4.0, 4.0], reglas=False, der=(1, 2, 3), negrita_ultima=True)
    p(doc, "Valores en pesos colombianos. IVA incluido.", tam=9, cursiva=True, antes=10)
    return [t]


def d_tabla_mixta(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    p(doc, "ANEXO TECNICO", tam=14, negrita=True, despues=8)
    p(doc, parrafo_largo(rng, 2), alin="j", despues=8)
    filas = [["Codigo", "Producto", "Unidad", "Precio"],
             ["A-01", "Resma de papel", "Und", "$ 15.000"],
             ["A-02", "Boligrafo azul", "Caja", "$ 8.400"],
             ["A-03", "Marcador", "Caja", "$ 22.300"]]
    t1 = tabla(doc, filas, [2.4, 7.0, 3.0, 4.6], reglas=True, der=(3,))
    p(doc, "Condiciones de pago", negrita=True, antes=14, despues=4)
    filas2 = [["Hito", "Porcentaje", "Valor"], ["Anticipo", "30%", "$ 370.370"],
              ["Entrega", "70%", "$ 864.197"], ["Suma", "100%", "$ 1.234.567"]]
    t2 = tabla(doc, filas2, [6.0, 4.0, 5.0], reglas=False, der=(1, 2), negrita_ultima=True)
    return [t1, t2]


def d_dos_columnas(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    columnas(doc, 2)
    p(doc, "BOLETIN INFORMATIVO", tam=14, negrita=True, despues=6)
    for i in range(7):
        p(doc, f"Seccion {i + 1}", negrita=True, tam=11, antes=4, despues=2)
        p(doc, parrafo_largo(rng, 3, 20), alin="j", despues=4, tam=9.5)
    return []


def d_giro_celda(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    p(doc, "MATRIZ DE RESPONSABILIDADES", tam=14, negrita=True, alin="c", despues=10)
    filas = [["Area", "Descripcion", "Valor"],
             ["Norte", "Obra civil", "$ 2.100.000"],
             ["Sur", "Obra civil", "$ 1.350.000"],
             ["Este", "Obra civil", "$ 980.000"]]
    t = tabla(doc, filas, [3.0, 9.0, 5.0], reglas=True, girar=((1, 0), (2, 0), (3, 0)), alto_fila_cm=2.4,
              der=(2,))
    p(doc, parrafo_largo(rng, 2), alin="j", antes=10)
    return [t]


def d_horizontal(doc, rng, ctx):
    quitar_parrafo_inicial(doc)
    p(doc, "CRONOGRAMA ANUAL", tam=14, negrita=True, alin="c", despues=8)
    meses = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct"]
    filas = [["Actividad"] + meses]
    for i, a in enumerate(["Planeacion", "Compras", "Montaje", "Pruebas", "Entrega", "Cierre"]):
        filas.append([a] + [str((i * 7 + j * 3) % 90 + 10) for j in range(len(meses))])
    t = tabla(doc, filas, [4.6] + [2.0] * len(meses), reglas=True, der=tuple(range(1, 11)))
    p(doc, "Cifras de avance en porcentaje, inventadas para la prueba.", tam=9, cursiva=True, antes=8)
    return [t]


DOCS = {
    "oficio_logos": (d_oficio_logos, {}),
    "oficio_sello": (d_oficio_sello, {}),
    "acta": (d_acta, {}),
    "acta_tamanos": (d_acta_tamanos, {}),
    "formulario": (d_formulario, {}),
    "formulario_tabla": (d_formulario_tabla, {}),
    "tabla_reglada": (d_tabla_reglada, {}),
    "tabla_sin_reglas": (d_tabla_sin_reglas, {}),
    "tabla_mixta": (d_tabla_mixta, {}),
    "dos_columnas": (d_dos_columnas, {"tam_base": 9.5}),
    "giro_celda": (d_giro_celda, {}),
    "horizontal": (d_horizontal, {"horizontal": True}),
    "oficio_sello_firma": (d_oficio_sello_firma, {}),
    "oficio_firma_rotulo": (d_oficio_firma_rotulo, {}),
    "oficio_firma_vacia": (d_oficio_firma_vacia, {}),
    "oficio_solo_sello": (d_oficio_solo_sello, {}),
}


# ----------------------------------------------------------------------- degradación
def degradar(img_rgb, semilla: int):
    import cv2
    import numpy as np
    rng = np.random.default_rng(semilla)
    img = img_rgb.astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    img += rng.normal(0, 7, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ang = 0.7 if semilla % 2 == 0 else -0.7
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", type=Path, default=comun.DATOS)
    ap.add_argument("--solo", default="")
    args = ap.parse_args()
    import pypdfium2 as pdfium

    sal: Path = args.salida
    for sub in ("docx", "pdf", "img", "verdad", "tmp"):
        (sal / sub).mkdir(parents=True, exist_ok=True)
    ids = [i for i in DOCS if not args.solo or i in args.solo.split(",")]
    tablas_por_id: dict[str, list] = {}
    firmas_por_id: dict[str, dict] = {}
    for n, i in enumerate(ids):
        fn, opciones = DOCS[i]
        rng = random.Random(1000 + list(DOCS).index(i))
        doc = nuevo_doc(**opciones)
        ctx = {"tmp": sal / "tmp"}
        tablas_por_id[i] = fn(doc, rng, ctx)
        firmas_por_id[i] = ctx.get("firmas") or {"firma": False, "sello": False, "rotulos": []}
        doc.save(sal / "docx" / f"{i}.docx")
    pdfs = comun.convertir_a_pdf([sal / "docx" / f"{i}.docx" for i in ids], sal / "pdf", reutilizar=False)

    manifiesto = []
    for n, i in enumerate(ids):
        pdf = pdfs.get(i)
        if pdf is None:
            print(f"FALLO conversion {i}", file=sys.stderr)
            continue
        ext = comun.extraer_pdf(pdf)
        if len(ext["paginas"]) != 1:
            print(f"AVISO {i}: {len(ext['paginas'])} paginas (se esperaba 1)", file=sys.stderr)
        verdad = {"id": i, "paginas": ext["paginas"], "tablas": tablas_por_id[i], "firmas": firmas_por_id[i]}
        (sal / "verdad" / f"{i}.json").write_text(json.dumps(verdad, ensure_ascii=False), encoding="utf-8")
        doc_pdf = pdfium.PdfDocument(str(pdf))
        imagen = doc_pdf[0].render(scale=comun.DPI / 72).to_pil().convert("RGB")
        doc_pdf.close()
        limpio = sal / "img" / f"{i}_limpio.png"
        imagen.save(limpio)
        import numpy as np
        (sal / "img" / f"{i}_deg.jpg").write_bytes(degradar(np.asarray(imagen), list(DOCS).index(i)))
        manifiesto.append({"id": i, "pdf": str(pdf), "docx_fuente": str(sal / "docx" / f"{i}.docx"),
                           "limpio": str(limpio), "degradado": str(sal / "img" / f"{i}_deg.jpg"),
                           "verdad": str(sal / "verdad" / f"{i}.json"),
                           "n_tablas": len(tablas_por_id[i]),
                           "n_palabras": sum(len(pg["palabras"]) for pg in ext["paginas"]),
                           "n_imagenes": sum(len(pg["imagenes"]) for pg in ext["paginas"])})
        print(i, manifiesto[-1]["n_palabras"], "palabras", manifiesto[-1]["n_imagenes"], "imagenes")
    ruta_man = sal / "manifiesto.json"
    if args.solo and ruta_man.is_file():       # con --solo se funde con el manifiesto existente
        previo = {m["id"]: m for m in json.loads(ruta_man.read_text(encoding="utf-8"))}
        previo.update({m["id"]: m for m in manifiesto})
        manifiesto = [previo[k] for k in DOCS if k in previo]
    ruta_man.write_text(json.dumps(manifiesto, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(manifiesto)} documentos en {sal}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
