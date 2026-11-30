import os, sys, json, random
from pathlib import Path
var = sys.argv[1]
if var == "tf": os.environ["LEGERE_TABLAS_ESTRUCTURA"] = "tableformer"
os.environ.setdefault("LEGERE_ARENA", "0")
sys.path.insert(0, os.environ["WT"])
from PIL import Image, ImageDraw, ImageFont
FUENTES = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
F = ImageFont.truetype(str(FUENTES / "arial.ttf"), 28); FB = ImageFont.truetype(str(FUENTES / "arialbd.ttf"), 28)
rnd = random.Random(3); LEX = "alfa bravo carta delta eco faro golfo hotel india julio".split()
out = Path(os.environ["TMP_TF"]); out.mkdir(exist_ok=True); pdf = out / "union.pdf"
if not pdf.exists():
    pags = []
    n = 0
    for p in range(3):
        im = Image.new("RGB", (1654, 2339), "white"); d = ImageDraw.Draw(im)
        y = 100
        for r in range(40):
            for c in range(4):
                x = 120 + c * 350
                d.rectangle([x, y, x + 350, y + 50], outline="black", width=2)
                t = ["CODIGO", "CONCEPTO", "VALOR", "TOTAL"][c] if (p == 0 and r == 0) else (f"{n:03d}" if c == 0 else rnd.choice(LEX) if c == 1 else str(rnd.randint(100, 99999)))
                d.text((x + 8, y + 8), t, font=F, fill="black")
            y += 50; n += 1 if not (p == 0 and r == 0) else 0
        pags.append(im)
    pags[0].save(pdf, save_all=True, append_images=pags[1:], resolution=200)
from legereocr.api import Legere
ocr = Legere(perfil="maximo", modelos_dir=os.environ["LEGERE_MODELOS"])
doc = ocr.analizar(pdf, tablas=True)
for p in doc.paginas:
    print(var, "pag", p.indice, [(t.n_filas, t.n_columnas, bool(t.dudosa), (t.verificacion or {}).get("estructura")) for t in (p.tablas or [])], p.diagnostico.get("tablas_error"))
try:
    ocr.excel(pdf, out / f"u_{var}.xlsx"); print(var, "excel ok", (out / f"u_{var}.xlsx").stat().st_size)
except Exception as e: print(var, "excel", type(e).__name__, str(e)[:120])
try:
    ocr.word(pdf, out / f"u_{var}.docx"); print(var, "word ok", (out / f"u_{var}.docx").stat().st_size)
except Exception as e: print(var, "word", type(e).__name__, str(e)[:120])
