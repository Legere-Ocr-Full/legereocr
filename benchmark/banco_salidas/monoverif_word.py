"""Efecto en el Word de las paginas con mono falsa: docx con LEGERE_MONO_PASO=0 y 1 desde la cache de OCR, render en LibreOffice
(WSL) y paginas + renglones de texto del PDF. Uso: python monoverif_word.py <cache> <trabajo> <salida.json> id1 id2 ...
Variables: LEGERE_MODELOS, LEGERE_WSL (opcional)."""
import json, os, pickle, sys
from pathlib import Path
import numpy as np
RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, os.environ.get("LEGERE_PAQUETE") or str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "banco_salidas"))
import cv2, pypdfium2 as pdfium
from legereocr import Legere
from legereocr.salidas import word as W
from render import a_pdf_libreoffice_lote
CA, T, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); T.mkdir(parents=True, exist_ok=True)
lg = Legere(); items = []
for k in sys.argv[4:]:
    d = pickle.load(open(CA / (k + ".pkl"), "rb"))
    ims = {i: cv2.imdecode(np.fromfile(str(CA / f), "uint8"), 1) for i, f in d["ims"].items()}
    for v in ("0", "1"):
        os.environ["LEGERE_MONO_PASO"] = v
        dest = T / f"{k}.{v}.docx"
        W.documento_a_word(d["doc"], dest, ims, modelos_dir=lg._modelos_dir, perfil=lg._perfil)
        items.append((f"{k}.{v}", dest))
pdfs = a_pdf_libreoffice_lote(items, T / "pdf")
res = {}
for c, p in pdfs.items():
    if p is None:
        res[c] = None; continue
    d = pdfium.PdfDocument(str(p)); n = len(d)
    lin = 0
    for pg in d:
        t = pg.get_textpage().get_text_range()
        lin += len([x for x in t.splitlines() if x.strip()])
    res[c] = {"paginas": n, "renglones": lin}
json.dump(res, open(out, "w"))
for k in sorted({c.rsplit(".", 1)[0] for c in res}):
    print(k, res.get(k + ".0"), res.get(k + ".1"))
