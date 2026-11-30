"""Render a PDF (LibreOffice) de los Word que cambian de anclaje, antes y despues: paginas y objetos imagen por pagina.

Uso: ``python -I -X utf8 anclaflotante_pdf.py``. Variables: ``LEGERE_ANCLA_TRABAJO`` (carpeta ``ab`` de anclaflotante_ab.py),
``LEGERE_WSL`` (wsl.exe). Escribe ``<trabajo>/../pdf/<banco>/<id>.{off,on}.pdf`` y ``<trabajo>/pdf.json``."""
import json, os, sys
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "banco_salidas"))
import pypdfium2 as pdfium
from render import a_pdf_libreoffice_lote

T = Path(os.environ["LEGERE_ANCLA_TRABAJO"])
P = T.parent / "pdf"
out = {}
for banco in ("banco", "tickets", "gt", "wr210"):
    res_f = T / banco / "res.json"
    if not res_f.exists():
        continue
    res = json.load(open(res_f))
    items = []
    for k, v in res.items():
        if "error" in v or v.get("xml_igual"):
            continue
        for m in ("off", "on"):
            items.append((f"{k}.{m}", T / banco / f"{k}.{m}.docx"))
    pdfs = a_pdf_libreoffice_lote(items, P / banco)
    for k, v in res.items():
        if "error" in v or v.get("xml_igual"):
            continue
        fila = {"paginas_original": v["paginas"], "flot_por_pagina": v["flot_por_pagina"]}
        for m in ("off", "on"):
            pdf = pdfs.get(f"{k}.{m}")
            if pdf is None:
                fila[m] = None
                continue
            d = pdfium.PdfDocument(str(pdf))
            por = []
            for pg in d:
                por.append(sum(1 for o in pg.get_objects() if o.type == 3))   # FPDF_PAGEOBJ_IMAGE
            fila[m] = {"paginas": len(por), "imagenes": por}
            d.close()
        out[f"{banco}/{k}"] = fila
(T / "pdf.json").write_text(json.dumps(out, indent=0), "utf-8")
print("hecho", len(out))
