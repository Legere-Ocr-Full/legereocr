"""(Fase 2b; brazos en LEGERE_FUE3_SOLO) Mide los Word de ``word_ab3.py``: paginas (desbordes), cajas de texto que pisan una imagen y error de ancho de renglon
frente al original, en el render de LibreOffice. Uso: ``python -I -X utf8 word_medir.py <banco> [<banco>...]``.
Variables: ``LEGERE_FUE2_TRABAJO`` y ``LEGERE_WSL``. Escribe ``<trabajo>/medidas.json`` y imprime el resumen."""
import json, os, re, sys, statistics as st
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "banco_salidas"))
import pypdfium2 as pdfium
from render import a_pdf_libreoffice_lote

T = Path(os.environ["LEGERE_FUE2_TRABAJO"])
BRAZOS = tuple(os.environ.get("LEGERE_FUE3_SOLO", "hoy,ident").split(","))
norm = lambda s: re.sub(r"\s+", " ", s).strip()


def medir_pdf(ruta, lineas_orig):
    d = pdfium.PdfDocument(str(ruta))
    pis = 0
    anchos = {}
    for n, pg in enumerate(d):
        W, H = pg.get_size()
        imgs = [o.get_bounds() for o in pg.get_objects() if o.type == 3]
        tp = pg.get_textpage()
        rects = [tp.get_rect(i) for i in range(tp.count_rects())]
        textos = [norm(tp.get_text_bounded(*r)) for r in rects]
        for (l, b, r, t), tx in zip(rects, textos):
            area = max(1e-6, (r - l) * (t - b))
            for (il, ib, ir, it) in imgs:
                w = max(0, min(r, ir) - max(l, il)); h = max(0, min(t, it) - max(b, ib))
                if w * h > 0.3 * area and (ir - il) * (it - ib) < 0.85 * W * H:
                    pis += 1
                    break
        if n < len(lineas_orig):
            por_texto = {}
            for (l, b, r, t), tx in zip(rects, textos):
                por_texto.setdefault(tx, (r - l) / W)
            for tx, rel in lineas_orig[n]:
                if norm(tx) in por_texto:
                    anchos[(n, norm(tx))] = (por_texto[norm(tx)], rel)
    npag = len(d)
    d.close()
    return npag, pis, anchos


med = json.loads((T / "medidas.json").read_text()) if (T / "medidas.json").exists() else {}
for banco in sys.argv[1:]:
    res = json.load(open(T / banco / "res.json"))
    items = [(f"{k}.{b}", T / banco / f"{k}.{b}.docx") for k, v in res.items() if "error" not in v for b in BRAZOS if (T / banco / f"{k}.{b}.docx").exists()]
    pdfs = a_pdf_libreoffice_lote(items, T / "pdf" / banco)
    for k, v in res.items():
        if "error" in v:
            continue
        fila = med.get(f"{banco}/{k}", {})
        fila["orig"] = v["paginas"]
        for b in BRAZOS:
            if b in fila and fila[b]:
                continue
            p = pdfs.get(f"{k}.{b}")
            if p is None:
                fila[b] = None
                continue
            npag, pis, an = medir_pdf(p, v["lineas"])
            fila[b] = {"paginas": npag, "pisa": pis, "anchos": [[a, o] for a, o in an.values()], "claves": [f"{x[0]}|{x[1]}" for x in an]}
        med[f"{banco}/{k}"] = fila
    (T / "medidas.json").write_text(json.dumps(med), "utf-8")
# resumen
for banco in sys.argv[1:]:
    ks = [k for k in med if k.startswith(banco + "/") and all(med[k].get(b) for b in BRAZOS)]
    print(f"== {banco}: {len(ks)} documentos")
    for b in BRAZOS:
        des = [k for k in ks if med[k][b]["paginas"] > med[k]["orig"]]
        print(f"  {b:9s} desbordan {len(des)}  pisan {sum(med[k][b]['pisa'] for k in ks)}")
    # error de ancho en las lineas halladas en los tres brazos
    comunes = {}
    for k in ks:
        sets = [dict(zip(med[k][b]["claves"], med[k][b]["anchos"])) for b in BRAZOS]
        for c in set.intersection(*[set(x) for x in sets]):
            comunes.setdefault(k, []).append([abs(s[c][0] - s[c][1]) / s[c][1] for s in sets])
    allv = [v for vs in comunes.values() for v in vs]
    if allv:
        for i, b in enumerate(BRAZOS):
            e = [v[i] for v in allv]
            print(f"  {b:9s} ancho: |err| medio {100*st.mean(e):.2f} %, > 2 %: {100*sum(x>0.02 for x in e)/len(e):.1f} %  (n={len(e)})")
