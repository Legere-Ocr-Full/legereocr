"""Verificación de la capa nativa (a): PDF con fuentes sin Unicode fiable, de varios generadores, en español.

    python -I -X utf8 benchmark/sindato/ver_nativo_fuentes.py SALIDA

Casos (todos una columna de prosa, sin guiones de fin de renglón; ``verdad.json`` + ``meta.json`` como el otro banco):
 ttf_ok          fpdf2 + TTF Unicode (Type0 Identity-H CON /ToUnicode)            -> nativa
 ttf_sin_tu      lo mismo SIN /ToUnicode                                          -> OCR
 ttf_tu_vacio    /ToUnicode presente pero vacío                                   -> (¿engaña a la guarda?)
 ttf_tu_basura   /ToUnicode con bytes que no son un CMap
 ttf_tu_parcial  /ToUnicode que solo cubre la mitad de las letras
 rl_ttf_ok / rl_ttf_sin_tu   reportlab + TTFont (subconjuntos simples de TrueType), con y sin /ToUnicode
 t3_nombres_tu   Type3 con nombres uniXXXX y /ToUnicode
 t3_nombres      Type3 con nombres uniXXXX SIN /ToUnicode (pdfium sí lo decodifica)
 t3_opacos       Type3 con nombres g1, g2... SIN /ToUnicode (indecodable)
 mixto_vinetas   Helvetica + Type3 sin ToUnicode usado solo en unas viñetas
 mixto_sin_uso   Helvetica + Type3 sin ToUnicode en los recursos pero sin usar
 mixto_form      Helvetica + Type3 sin ToUnicode escondido en un XObject de formulario
 mixto_40        la mitad del texto en una Type0 sin ToUnicode y la otra en Helvetica
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ver_nativo_banco as vb  # noqa: E402

import pikepdf  # noqa: E402

ARIAL = "C:/Windows/Fonts/arial.ttf"


def _pagina(semilla: int, n: int = 40) -> vb.Pagina:
    rng = random.Random(semilla)
    return vb.construir("sin_guiones", rng, N=n)


def _quitar_tu(ruta: Path, modo: str) -> None:
    with pikepdf.open(ruta, allow_overwriting_input=True) as pdf:
        for obj in pdf.objects:
            if isinstance(obj, pikepdf.Dictionary) and obj.get("/Type") == "/Font" and "/ToUnicode" in obj:
                if modo == "quitar":
                    del obj["/ToUnicode"]
                elif modo == "vacio":
                    obj.ToUnicode = pikepdf.Stream(pdf, b"")
                elif modo == "basura":
                    obj.ToUnicode = pikepdf.Stream(pdf, b"esto no es un cmap \x00\x01\x02" * 20)
                elif modo == "parcial":
                    tu = bytes(obj.ToUnicode.read_bytes()).decode("latin-1")
                    lineas = tu.split("\n")
                    out, en_bf, n = [], False, 0
                    for ln in lineas:
                        if ln.endswith("beginbfchar") or ln.endswith("beginbfrange"):
                            en_bf = True
                            out.append(ln)
                            continue
                        if ln.startswith("endbf"):
                            en_bf = False
                        if en_bf:
                            n += 1
                            if n % 2 == 0:
                                continue
                        out.append(ln)
                    obj.ToUnicode = pikepdf.Stream(pdf, "\n".join(out).encode("latin-1"))
        pdf.save(ruta)


def _fpdf_ttf(p: vb.Pagina, ruta: Path) -> None:
    from fpdf import FPDF
    f = FPDF(unit="pt", format=(vb.ANCHO, vb.ALTO))
    f.set_auto_page_break(False)
    f.add_page()
    f.add_font("Arial", "", ARIAL)
    f.set_font("Arial", size=vb.TAM)
    for x, y, t in p.ops:
        f.text(x, y, t)
    f.output(str(ruta))


def _rl_ttf(p: vb.Pagina, ruta: Path) -> None:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    pdfmetrics.registerFont(TTFont("ArialTT", ARIAL))
    c = canvas.Canvas(str(ruta), pagesize=(vb.ANCHO, vb.ALTO))
    c.setFont("ArialTT", vb.TAM)
    for x, y, t in p.ops:
        c.drawString(x, vb.ALTO - y, t)
    c.save()


def _tipo3(pdf: pikepdf.Pdf, caracteres: str, nombres: str, con_tu: bool):
    """Fuente Type3 de rectángulos: nombres 'uni' (decodables) u 'g' (opacos)."""
    unicos = sorted(set(caracteres) - {" "})
    nom = {ch: (f"uni{ord(ch):04X}" if nombres == "uni" else f"g{i + 1}") for i, ch in enumerate(unicos)}
    procs = pikepdf.Dictionary()
    for ch in unicos:
        procs[f"/{nom[ch]}"] = pdf.make_stream(b"600 0 0 0 500 700 d1 50 0 400 650 re f")
    primero, ultimo = 32, 255
    dif = []
    widths = [0] * (ultimo - primero + 1)
    codigo = {}
    for i, ch in enumerate(unicos):
        cod = 33 + i
        codigo[ch] = cod
        dif.append(cod)
        dif.append(pikepdf.Name(f"/{nom[ch]}"))
        widths[cod - primero] = 600
    widths[0] = 300
    # Differences: [cod /n1 /n2 ...] en bloques contiguos
    arr = pikepdf.Array([33] + [pikepdf.Name(f"/{nom[ch]}") for ch in unicos])
    d = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type3,
                           FontBBox=[0, 0, 600, 700], FontMatrix=[0.001, 0, 0, 0.001, 0, 0], CharProcs=procs,
                           Encoding=pikepdf.Dictionary(Type=pikepdf.Name.Encoding, Differences=arr),
                           FirstChar=primero, LastChar=ultimo, Widths=widths)
    if con_tu:
        lineas = ["/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def "
                  "/CMapType 2 def 1 begincodespacerange <00> <FF> endcodespacerange"]
        lineas.append(f"{len(unicos)} beginbfchar")
        for ch in unicos:
            lineas.append(f"<{codigo[ch]:02X}> <{ord(ch):04X}>")
        lineas.append("endbfchar endcmap CMapName currentdict /CMap defineresource pop end end")
        d.ToUnicode = pdf.make_stream("\n".join(lineas).encode("latin-1"))
    return pdf.make_indirect(d), codigo


def _pdf_tipo3(p: vb.Pagina, ruta: Path, nombres: str, con_tu: bool) -> None:
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(vb.ANCHO, vb.ALTO))
    todo = "".join(t for _x, _y, t in p.ops)
    f3, cod = _tipo3(pdf, todo, nombres, con_tu)
    pdf.pages[0].Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(T3=f3))
    out = [b"BT /T3 %.1f Tf" % vb.TAM]
    for x, y, t in p.ops:
        bs = bytes(32 if ch == " " else cod[ch] for ch in t)
        esc = bs.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
        out.append(b"1 0 0 1 %.2f %.2f Tm (%s) Tj" % (x, vb.ALTO - y, esc))
    out.append(b"ET")
    pdf.pages[0].Contents = pdf.make_stream(b"\n".join(out))
    pdf.save(ruta)


def _helv_mixto(p: vb.Pagina, ruta: Path, modo: str) -> None:
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(vb.ANCHO, vb.ALTO))
    h = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                             BaseFont=pikepdf.Name.Helvetica, Encoding=pikepdf.Name.WinAnsiEncoding))
    f3, cod = _tipo3(pdf, "•o", "uni", False)
    fuentes = pikepdf.Dictionary(F1=h)
    recursos = pikepdf.Dictionary(Font=fuentes)
    if modo == "vinetas":
        fuentes["/T3"] = f3
    elif modo == "sin_uso":
        fuentes["/T3"] = f3
    elif modo == "form":
        frm = pdf.make_stream(b"")
        frm.Type, frm.Subtype = pikepdf.Name.XObject, pikepdf.Name.Form
        frm.BBox = [0, 0, 10, 10]
        frm.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(T3=f3))
        recursos["/XObject"] = pikepdf.Dictionary(Fm=frm)
    pdf.pages[0].Resources = recursos
    out = [b"BT /F1 %.1f Tf" % vb.TAM]
    for i, (x, y, t) in enumerate(p.ops):
        out.append(b"1 0 0 1 %.2f %.2f Tm (%s) Tj" % (x, vb.ALTO - y, vb._esc(t)))
    out.append(b"ET")
    if modo == "vinetas":
        out.append(b"BT /T3 10 Tf 1 0 0 1 30 700 Tm (!) Tj 1 0 0 1 30 680 Tm (!) Tj ET")
    pdf.pages[0].Contents = pdf.make_stream(b"\n".join(out))
    pdf.save(ruta)


def _type0_completa(p: vb.Pagina, ruta: Path, con_tu: bool, por_palabra: bool = False) -> None:
    """Type0/CIDFontType2 con la TTF COMPLETA incrustada y CID = GID (lo que escriben Word y otros): sin /ToUnicode,
    pdfium entrega el GID como si fuera Unicode («Condition» sale «&RQGLWLRQ»: letras plausibles, falsas)."""
    from fontTools.ttLib import TTFont
    tt = TTFont(ARIAL)
    cmapn = tt.getBestCmap()
    cmap = {k: tt.getGlyphID(v) for k, v in cmapn.items()}
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(vb.ANCHO, vb.ALTO))
    ff = pdf.make_stream(Path(ARIAL).read_bytes())
    ff.Length1 = len(Path(ARIAL).read_bytes())
    desc = pdf.make_indirect(pikepdf.Dictionary(
        Type=pikepdf.Name.FontDescriptor, FontName=pikepdf.Name("/ABCDEF+ArialMT"),
        Flags=4, FontBBox=[-665, -325, 2000, 1006], ItalicAngle=0, Ascent=905, Descent=-212, CapHeight=716,
        StemV=80, FontFile2=ff))
    cid = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.CIDFontType2,
                             BaseFont=pikepdf.Name("/ABCDEF+ArialMT"),
                             CIDSystemInfo=pikepdf.Dictionary(Registry=pikepdf.String("Adobe"),
                                                              Ordering=pikepdf.String("Identity"), Supplement=0),
                             FontDescriptor=desc, CIDToGIDMap=pikepdf.Name.Identity, DW=556)
    t0 = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type0, BaseFont=pikepdf.Name("/ABCDEF+ArialMT"),
                            Encoding=pikepdf.Name("/Identity-H"), DescendantFonts=pikepdf.Array([pdf.make_indirect(cid)]))
    if con_tu:
        usados = sorted({ch for _x, _y, t in p.ops for ch in t})
        ln = ["/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def /CMapType 2 def",
              "1 begincodespacerange <0000> <FFFF> endcodespacerange", f"{len(usados)} beginbfchar"]
        ln += [f"<{cmap[ord(ch)]:04X}> <{ord(ch):04X}>" for ch in usados]
        ln.append("endbfchar endcmap CMapName currentdict /CMap defineresource pop end end")
        t0.ToUnicode = pdf.make_stream("\n".join(ln).encode())
    pdf.pages[0].Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=pdf.make_indirect(t0)))
    out = [b"BT /F1 %.1f Tf" % vb.TAM]
    for x, y, t in p.ops:
        if por_palabra:                 # sin glifo de espacio: cada palabra se coloca por separado
            cur = x
            for w in t.split(" "):
                hx = "".join(f"{cmap[ord(ch)]:04X}" for ch in w)
                out.append(b"1 0 0 1 %.2f %.2f Tm <%s> Tj" % (cur, vb.ALTO - y, hx.encode()))
                cur += vb.ancho(w + " ")
            continue
        hx = "".join(f"{cmap[ord(ch)]:04X}" for ch in t)
        out.append(b"1 0 0 1 %.2f %.2f Tm <%s> Tj" % (x, vb.ALTO - y, hx.encode()))
    out.append(b"ET")
    pdf.pages[0].Contents = pdf.make_stream(b"\n".join(out))
    pdf.save(ruta)


def _mixto40(p: vb.Pagina, ruta: Path) -> None:
    """La mitad de los renglones en TTF Unicode sin ToUnicode (Type0 Identity), la otra mitad en Helvetica."""
    from fpdf import FPDF
    f = FPDF(unit="pt", format=(vb.ANCHO, vb.ALTO))
    f.set_auto_page_break(False)
    f.add_page()
    f.add_font("Arial", "", ARIAL)
    for i, (x, y, t) in enumerate(p.ops):
        if i % 5 < 2:
            f.set_font("Arial", size=vb.TAM)
        else:
            f.set_font("Helvetica", size=vb.TAM)
        f.text(x, y, t)
    f.output(str(ruta))
    _quitar_tu(ruta, "quitar")


def main() -> None:
    sal = Path(sys.argv[1])
    sal.mkdir(parents=True, exist_ok=True)
    verdad, meta = {}, {}
    for k in range(3):
        p = _pagina(40500 + k)
        casos = {
            "ttf_ok": lambda r: _fpdf_ttf(p, r),
            "ttf_sin_tu": lambda r: (_fpdf_ttf(p, r), _quitar_tu(r, "quitar")),
            "ttf_tu_vacio": lambda r: (_fpdf_ttf(p, r), _quitar_tu(r, "vacio")),
            "ttf_tu_basura": lambda r: (_fpdf_ttf(p, r), _quitar_tu(r, "basura")),
            "ttf_tu_parcial": lambda r: (_fpdf_ttf(p, r), _quitar_tu(r, "parcial")),
            "rl_ttf_ok": lambda r: _rl_ttf(p, r),
            "rl_ttf_sin_tu": lambda r: (_rl_ttf(p, r), _quitar_tu(r, "quitar")),
            "t3_nombres_tu": lambda r: _pdf_tipo3(p, r, "uni", True),
            "t3_nombres": lambda r: _pdf_tipo3(p, r, "uni", False),
            "t3_opacos": lambda r: _pdf_tipo3(p, r, "g", False),
            "mixto_vinetas": lambda r: _helv_mixto(p, r, "vinetas"),
            "mixto_sin_uso": lambda r: _helv_mixto(p, r, "sin_uso"),
            "mixto_form": lambda r: _helv_mixto(p, r, "form"),
            "mixto_40": lambda r: _mixto40(p, r),
            "gid_completa_tu": lambda r: _type0_completa(p, r, True),
            "gid_completa": lambda r: _type0_completa(p, r, False),
            "gid_palabras_tu": lambda r: _type0_completa(p, r, True, True),
            "gid_palabras": lambda r: _type0_completa(p, r, False, True),
            "gid_pal_tu_vacio": lambda r: (_type0_completa(p, r, True, True), _quitar_tu(r, "vacio")),
            "gid_pal_tu_basura": lambda r: (_type0_completa(p, r, True, True), _quitar_tu(r, "basura")),
            "gid_pal_tu_parcial": lambda r: (_type0_completa(p, r, True, True), _quitar_tu(r, "parcial")),
        }
        for nombre, fn in casos.items():
            ruta = sal / f"{nombre}_s{k}.pdf"
            fn(ruta)
            verdad[ruta.name] = [" ".join(p.verdad)]
            meta[ruta.name] = dict(tipo=nombre)
    (sal / "verdad.json").write_text(json.dumps(verdad, ensure_ascii=False), encoding="utf8")
    (sal / "meta.json").write_text(json.dumps(meta), encoding="utf8")
    print(len(verdad), "PDF en", sal)


if __name__ == "__main__":
    main()
