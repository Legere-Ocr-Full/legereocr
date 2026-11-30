"""(Fase 2d) Autopsia de los desbordes del Word en LibreOffice.

Modo ``gen``: re-corre el OCR de los documentos que desbordan, escribe el Word de cada brazo y guarda cuantos renglones
tenia cada parrafo en el ORIGINAL (gancho en ``maqueta._parrafo_de_lineas``): ``<trabajo>/caps.json``.
Modo ``medir``: para cada parrafo del docx compara (a) el ancho que predice la maqueta (``_ancho_arial``), (b) el ancho
real con la fuente que LibreOffice usa (Liberation/DejaVu, con ``LEGERE_FUE5_FUENTES``), (c) el ancho disponible y (d) lo
que se renderizo en el PDF (renglones y ancho).
Variables (SIN valor por defecto con ruta interna): LEGERE_FUE5_TRABAJO, LEGERE_FUE5_PDFS (carpeta con banco/ y tickets/ de PDF
de LibreOffice), LEGERE_FUE5_FUENTES (ttf de Liberation y DejaVu), LEGERE_FUE2_BANCO, LEGERE_FUE2_TICKETS, LEGERE_FUE2_COMPLETO."""
import json, os, re, sys, time
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("LEGERE_PAQUETE") or str(RAIZ))
T = Path(os.environ["LEGERE_FUE5_TRABAJO"])
BRAZOS = {"hoy": {}, "i20": {"pal": 1.0, "pal_ink": 1.0, "pal_up": 0.2}}
for _a in os.environ.get("LEGERE_FUE5_BRAZOS", "").split(";"):     # "nombre=clave:valor,clave:valor"
    if _a.strip():
        _n, _, _kv = _a.partition("=")
        BRAZOS[_n.strip()] = {x.split(":")[0]: float(x.split(":")[1]) for x in _kv.split(",") if x}
norm = lambda s: re.sub(r"[\W_]+", "", s).lower()


def gen(claves):
    from legereocr import Legere, api
    from legereocr.salidas import word as W, maqueta as M, fuentes_id as FI
    caps = []
    orig_pl, orig_pt = M._parrafo_de_lineas, M._parrafo_tabulado

    def pl(lineas, ext, rt, ctx):
        p = orig_pl(lineas, ext, rt, ctx)
        caps.append({"n": len(lineas), "t": norm(" ".join(f.texto for f in lineas)), "tipo": "l"})
        return p

    def pt(frags, ext, ctx):
        p = orig_pt(frags, ext, ctx)
        caps.append({"n": 1, "t": norm(" ".join(f.texto for f in frags)), "tipo": "t"})
        return p
    orig_aj = M._ajustar_renglones

    def aj(renglones, n, disponible, primera):
        r = orig_aj(renglones, n, disponible, primera)
        c = M._lineas_simuladas(renglones, disponible, primera)
        obj = [M._palabras_de(x) for x in renglones]
        ok = len(c) == len(obj) and c[:-1] == obj[:-1]
        caps.append({"n": n, "sim": len(c), "ok": bool(ok), "tipo": "aj", "t": ""})
        return r
    M._parrafo_de_lineas, M._parrafo_tabulado, M._ajustar_renglones = pl, pt, aj
    lg = Legere()
    salida = json.loads((T / os.environ.get("LEGERE_FUE5_CAPS", "caps.json")).read_text()) if (T / os.environ.get("LEGERE_FUE5_CAPS", "caps.json")).exists() else {}
    for clave in claves:
        banco, k = clave.split("/")
        if clave in salida:
            continue
        if banco == "banco":
            m = json.load(open(Path(os.environ["LEGERE_FUE2_BANCO"]) / "manifiesto.json", encoding="utf-8"))
            ruta = [Path(x["imagen"]) for x in m if x["id"] == k][0]
        else:
            d = Path(os.environ["LEGERE_FUE2_TICKETS"])
            ruta = [p for p in d.glob(k + ".*")][0]
        doc, imagenes = lg._doc_e_imagenes(ruta, None, None, con_figuras=True, imagen_nativas=True, siempre_imagen=True)
        with imagenes:
            api._anotar_documento(doc, ruta, None, reescribe=True)
            os.environ["LEGERE_FUENTES_DIR"] = os.environ["LEGERE_FUE2_COMPLETO"]
            os.environ["LEGERE_FUENTES"] = "0"
            por_brazo = {}
            for b, aj in BRAZOS.items():
                caps.clear()
                FI.FORZADA = None
                FI.AJUSTES.clear(); FI.AJUSTES.update(aj)
                FI.TRAZA = []
                (T / banco).mkdir(parents=True, exist_ok=True)
                t0 = time.perf_counter()
                W.documento_a_word(doc, T / banco / f"{k}.{b}.docx", imagenes or None,
                                   modelos_dir=lg._modelos_dir, perfil=lg._perfil)
                por_brazo[b] = list(caps)
                por_brazo["t_" + b] = round(time.perf_counter() - t0, 3)
        salida[clave] = por_brazo
        (T / os.environ.get("LEGERE_FUE5_CAPS", "caps.json")).write_text(json.dumps(salida), "utf-8")
        print(clave, {b: v for b, v in por_brazo.items() if b.startswith("t_")}, flush=True)


NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
Wn = "{%s}" % NS["w"]


def parrafos_docx(ruta):
    import zipfile
    import xml.etree.ElementTree as ET
    raiz = ET.fromstring(zipfile.ZipFile(ruta).read("word/document.xml"))
    sp = raiz.find(".//w:sectPr", NS)
    pg = sp.find("w:pgSz", NS)
    mg = sp.find("w:pgMar", NS)
    g = lambda e, a: float(e.get(Wn + a, 0))
    pagina = {"ancho": g(pg, "w") / 20, "alto": g(pg, "h") / 20, "izq": g(mg, "left") / 20, "der": g(mg, "right") / 20,
              "sup": g(mg, "top") / 20, "inf": g(mg, "bottom") / 20}
    out = []
    for p in raiz.find("w:body", NS).findall("w:p", NS):
        ppr = p.find("w:pPr", NS)
        ind = ppr.find("w:ind", NS) if ppr is not None else None
        sp_ = ppr.find("w:spacing", NS) if ppr is not None else None
        runs = []
        brs = 0
        for r in p.findall("w:r", NS):
            rpr = r.find("w:rPr", NS)
            f = rpr.find("w:rFonts", NS) if rpr is not None else None
            sz = rpr.find("w:sz", NS) if rpr is not None else None
            w = rpr.find("w:w", NS) if rpr is not None else None
            txt = "".join(t.text or "" for t in r.findall("w:t", NS))
            if r.find("w:tab", NS) is not None:
                txt += "\t"
            if r.find("w:br", NS) is not None:
                brs += 1
            runs.append({"t": txt, "f": f.get(Wn + "ascii") if f is not None else None,
                         "b": rpr is not None and rpr.find("w:b", NS) is not None,
                         "i": rpr is not None and rpr.find("w:i", NS) is not None,
                         "pt": (int(sz.get(Wn + "val")) / 2) if sz is not None else 10.0,
                         "w": (int(w.get(Wn + "val")) / 100) if w is not None else 1.0})
        jc = ppr.find("w:jc", NS) if ppr is not None else None
        out.append({"runs": runs, "brs": brs,
                    "izq": g(ind, "left") / 20 if ind is not None else 0, "der": g(ind, "right") / 20 if ind is not None else 0,
                    "col": g(ind, "hanging") / 20 if ind is not None else 0,
                    "jc": jc.get(Wn + "val") if jc is not None else None,
                    "tabs": ppr is not None and ppr.find("w:tabs", NS) is not None,
                    "linea": g(sp_, "line") / 20 if sp_ is not None else 0,
                    "antes": g(sp_, "before") / 20 if sp_ is not None else 0})
    return pagina, out


def lineas_pdf(ruta):
    import pypdfium2 as pdfium
    d = pdfium.PdfDocument(str(ruta))
    pags = []
    for pg in d:
        W, H = pg.get_size()
        tp = pg.get_textpage()
        filas = {}
        for i in range(tp.count_rects()):
            l, b, r, t = tp.get_rect(i)
            tx = tp.get_text_bounded(l, b, r, t)
            if not tx.strip():
                continue
            filas.setdefault(round(t / 2), []).append((l, r, tx, t))
        res = []
        for y in sorted(filas, reverse=True):
            seg = sorted(filas[y])
            res.append({"tx": " ".join(s[2] for s in seg), "l": seg[0][0], "r": max(s[1] for s in seg), "y": seg[0][3]})
        pags.append({"W": W, "H": H, "lineas": res})
    d.close()
    return pags


class Metrica:
    def __init__(self, carpeta):
        from PIL import ImageFont
        from fontTools.ttLib import TTFont
        self.F = {}
        self.cm = {}
        for n in os.listdir(carpeta):
            if n.endswith(".ttf"):
                self.F[n[:-4]] = ImageFont.truetype(str(Path(carpeta) / n), 1000)
                self.cm[n[:-4]] = set(TTFont(str(Path(carpeta) / n)).getBestCmap())

    def cara(self, fam, b, i):
        base = {"Times New Roman": "LiberationSerif", "Arial": "LiberationSans", "Courier New": "LiberationMono"}.get(fam or "", "LiberationSans")
        suf = ("BoldItalic" if b and i else "Bold" if b else "Italic" if i else "Regular")
        return f"{base}-{suf}"

    def ancho_em(self, txt, fam, b, i):
        c = self.cara(fam, b, i)
        tot = 0.0
        dv = "DejaVuSans-Bold" if b else "DejaVuSans"
        fall = 0
        for ch in txt:
            if ch == "\t":
                continue
            if ord(ch) in self.cm[c]:
                tot += self.F[c].getlength(ch) / 1000.0
            else:
                tot += self.F[dv].getlength(ch) / 1000.0
                fall += 1
        return tot, fall


def medir(claves, brazos):
    from legereocr.salidas import maqueta as M
    met = Metrica(os.environ["LEGERE_FUE5_FUENTES"])
    caps = json.loads((T / os.environ.get("LEGERE_FUE5_CAPS", "caps.json")).read_text())
    pdfs = Path(os.environ["LEGERE_FUE5_PDFS"])
    filas = []
    for clave in claves:
        banco, k = clave.split("/")
        for b in brazos:
            pdf = pdfs / banco / f"{k}.{b}.pdf"
            dx = T / banco / f"{k}.{b}.docx"
            if not pdf.exists() or not dx.exists() or clave not in caps:
                continue
            pagina, ps = parrafos_docx(dx)
            pdfp = lineas_pdf(pdf)
            todas = [(n, ln) for n, pg in enumerate(pdfp) for ln in pg["lineas"]]
            S = "".join(norm(ln["tx"]) for _, ln in todas)
            mapa = []
            for idx, (_, ln) in enumerate(todas):
                mapa += [idx] * len(norm(ln["tx"]))
            cap = {c["t"]: c for c in caps[clave][b]}
            cur = 0
            util = pagina["ancho"] - pagina["izq"] - pagina["der"]
            for ip, p in enumerate(ps):
                txt = "".join(r["t"] for r in p["runs"])
                tn = norm(txt)
                if len(tn) < 3:
                    continue
                pos = S.find(tn, cur)
                prefijo = False
                if pos < 0:
                    pos = S.find(tn[:max(6, len(tn) // 2)], cur)
                    prefijo = True
                if pos < 0:
                    filas.append({"clave": clave, "brazo": b, "ip": ip, "estado": "sin_hallar", "texto": txt[:40]})
                    continue
                cur = pos + len(tn)
                a, z = mapa[pos], mapa[min(pos + len(tn), len(S)) - 1]
                lns = [todas[x][1] for x in range(a, z + 1)]
                esperado = (cap.get(tn) or {}).get("n")
                disp = util - p["izq"] - p["der"]
                maq = real = 0.0
                fall = 0
                for r in p["runs"]:
                    serif = (r["f"] or "") == "Times New Roman"
                    mono = (r["f"] or "") == "Courier New"
                    maq += M._ancho_arial(r["t"].replace("\t", ""), r["b"], mono, serif, r["i"]) * r["pt"] * r["w"]
                    e, f = met.ancho_em(r["t"], r["f"], r["b"], r["i"])
                    real += e * r["pt"] * r["w"]
                    fall += f
                filas.append({"clave": clave, "brazo": b, "ip": ip, "estado": "ok", "texto": txt[:40], "esperado": esperado,
                              "renglones": len(lns), "maq": round(maq, 1), "real": round(real, 1), "disp": round(disp, 1),
                              "pdf_max": round(max(ln["r"] - ln["l"] for ln in lns), 1), "fall": fall, "brs": p["brs"],
                              "fuente": p["runs"][0]["f"], "pt": p["runs"][0]["pt"], "w": p["runs"][0]["w"], "jc": p["jc"],
                              "tabs": p["tabs"], "prefijo": prefijo, "pags": sorted({todas[x][0] for x in range(a, z + 1)}), "npag": len(pdfp)})
    (T / f"autopsia_{'_'.join(brazos)}.json").write_text(json.dumps(filas, indent=0), "utf-8")
    print("filas", len(filas))


if __name__ == "__main__":
    modo = sys.argv[1]
    if modo == "gen":
        gen(sys.argv[2:])
    else:
        medir(sys.argv[2].split(","), sys.argv[3].split(","))
