"""Render a PNG de las salidas de la competencia, para mirarlas (mismo metodo que el banco de salidas).

pdf: pdfium. docx/xlsx: LibreOffice en WSL -> PDF -> pdfium. md: markdown-it-py -> Chrome headless. html: Chrome.
Entrada ``SALIDAS_COMP``; salida ``SALIDAS_VIS`` (``<motor>/<pagina>/<tipo>.png``). ``LEGERE_CHROME`` = ejecutable.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

CSS = ("body{font-family:Arial,Helvetica,sans-serif;font-size:14px;line-height:1.35;margin:24px;max-width:940px;color:#111;"
       "background:#fff}table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #999;padding:3px 6px;vertical-align:top}"
       "pre{background:#f4f4f4;padding:6px;white-space:pre-wrap}img{max-width:100%}")


def chrome_png(url: str, png: Path, ancho=1000, alto=1400) -> bool:
    exe = os.environ.get("LEGERE_CHROME") or sys.exit("Falta LEGERE_CHROME")
    perfil = tempfile.mkdtemp(prefix="chrome_perfil_")
    try:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", f"--user-data-dir={perfil}",
                        f"--window-size={ancho},{alto}", f"--screenshot={png}", url], capture_output=True, timeout=90)
    except subprocess.TimeoutExpired:
        return False
    finally:
        shutil.rmtree(perfil, ignore_errors=True)
    return png.is_file()


def pdf_png(pdf: Path, png: Path, ancho=1000) -> bool:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    try:
        pag = doc[0]
        pag.render(scale=ancho / pag.get_size()[0]).to_pil().convert("RGB").save(png)
        return True
    finally:
        doc.close()


def office_pdf(src: Path, out_pdf: Path) -> bool:
    with tempfile.TemporaryDirectory(prefix="lo_") as t:
        tmp = Path(t)
        shutil.copyfile(src, tmp / ("x" + src.suffix))
        w = comun.a_wsl(tmp)
        comun.wsl(f"cd '{w}' && timeout 240 /usr/bin/soffice --headless --norestore -env:UserInstallation=file:///tmp/lo_prof_comp "
                  f"--convert-to pdf --outdir '{w}' x{src.suffix} >/dev/null 2>&1", timeout=300)
        if (tmp / "x.pdf").is_file():
            shutil.copyfile(tmp / "x.pdf", out_pdf)
            return True
    return False


def main() -> None:
    from markdown_it import MarkdownIt
    vis = Path(os.environ.get("SALIDAS_VIS") or sys.exit("Falta SALIDAS_VIS"))
    filtro = sys.argv[1:]
    for f in sorted(comun.raiz_salida().glob("*/*/*")):
        if f.suffix not in (".pdf", ".docx", ".xlsx", ".md", ".html") or (filtro and f.parent.parent.name not in filtro):
            continue
        d = vis / f.parent.parent.name / f.parent.name
        d.mkdir(parents=True, exist_ok=True)
        png = d / f"{f.stem}.png"
        if png.exists():
            continue
        ok = False
        try:
            if f.suffix == ".pdf":
                ok = pdf_png(f, png)
            elif f.suffix in (".docx", ".xlsx"):
                tmp_pdf = d / f"{f.stem}_{f.suffix[1:]}.pdf"
                if office_pdf(f, tmp_pdf):
                    ok = pdf_png(tmp_pdf, png)
                    tmp_pdf.unlink(missing_ok=True)
            elif f.suffix == ".md":
                cuerpo = MarkdownIt("commonmark", {"html": False}).enable("table").render(f.read_text("utf-8", errors="replace"))
                h = d / f"{f.stem}_md.html"
                h.write_text(f"<!doctype html><meta charset='utf-8'><style>{CSS}</style><body>{cuerpo}</body>", "utf-8")
                ok = chrome_png(h.as_uri(), png)
                h.unlink(missing_ok=True)
            elif f.suffix == ".html":
                ok = chrome_png(f.as_uri(), png)
        except Exception as e:
            print("fallo", f.parent.parent.name, f.parent.name, f.name, type(e).__name__, str(e)[:80])
        print("ok" if ok else "SIN", f.parent.parent.name, f.parent.name, f.name, flush=True)


if __name__ == "__main__":
    main()
