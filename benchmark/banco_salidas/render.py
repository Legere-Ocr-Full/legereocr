"""Render común de las salidas a PNG y a palabras con caja, para medirlas todas con la misma regla.

  PDF            pdfium (imagen al tamaño de la imagen original; palabras de las cajas de carácter del PDF)
  Word / Excel   LibreOffice en WSL (``soffice`` -> PDF) y luego como PDF
  Markdown       markdown-it-py -> HTML con CSS neutro -> Chrome headless (PNG)
  SVG            Chrome headless (PNG; las palabras salen del DOM con ``getExtentOfChar``)

Variables de entorno (sin ruta por defecto): ``LEGERE_CHROME`` (ejecutable de Chrome/Edge),
``LEGERE_WSL`` y ``LEGERE_WSL_DISTRO`` (por defecto ``wsl`` y ``Ubuntu``).
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CSS_NEUTRO = ("body{font-family:Arial,Helvetica,sans-serif;font-size:14px;line-height:1.35;margin:24px;"
              "max-width:%dpx;color:#111;background:#fff}table{border-collapse:collapse;margin:8px 0}"
              "td,th{border:1px solid #999;padding:3px 6px;vertical-align:top}h1,h2,h3{margin:12px 0 6px}"
              "pre{background:#f4f4f4;padding:6px;white-space:pre-wrap}img{max-width:100%%}")


def _chrome() -> str:
    c = os.environ.get("LEGERE_CHROME")
    if not c:
        sys.exit("Falta LEGERE_CHROME (ejecutable de Chrome o Edge para el render de SVG y Markdown).")
    return c


# ------------------------------------------------------------------ PDF
def render_pdf(pdf: Path, ancho_objetivo: int | None = None, escala: float | None = None) -> list[np.ndarray]:
    """Páginas del PDF como BGR. ``ancho_objetivo`` fija el ancho en px de CADA página (la escala sale de ahí)."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    try:
        salida = []
        for i in range(len(doc)):
            pag = doc[i]
            w, _h = pag.get_size()
            esc = (ancho_objetivo / w) if ancho_objetivo else (escala or 1.0)
            bm = pag.render(scale=esc, rev_byteorder=False)
            arr = np.asarray(bm.to_numpy())
            salida.append(arr[:, :, :3].copy() if arr.shape[2] >= 3 else arr)
        return salida
    finally:
        doc.close()


# ------------------------------------------------------------------ LibreOffice
def _wsl_ruta(p: Path) -> str:
    p = Path(p).resolve()
    return "/mnt/" + p.drive[0].lower() + "/" + "/".join(p.parts[1:])


def a_pdf_libreoffice_lote(items: list[tuple[str, Path]], destino: Path, tam: int = 10, timeout: int = 900,
                           reintentar: bool = True) -> dict[str, Path | None]:
    """docx/xlsx -> PDF con ``soffice`` en WSL, por lotes de ``tam`` archivos (un solo arranque por lote).

    ``items``: [(clave, ruta)]; devuelve {clave: pdf | None}; los PDF quedan en ``destino/<clave>.pdf``.
    Un archivo que cuelga a LibreOffice se lleva por delante a todo su lote (visto con docx de PP-StructureV3): los que
    quedan sin PDF se reintentan UNO A UNO con un plazo corto, así solo se pierde el que de verdad no convierte."""
    wsl = os.environ.get("LEGERE_WSL", "wsl")
    distro = os.environ.get("LEGERE_WSL_DISTRO", "Ubuntu")
    destino.mkdir(parents=True, exist_ok=True)
    salida: dict[str, Path | None] = {}
    for ini in range(0, len(items), tam):
        lote = items[ini:ini + tam]
        tmp = Path(tempfile.mkdtemp(prefix="lo_", dir=str(destino)))
        try:
            nombres = {}
            for k, (clave, ruta) in enumerate(lote):
                nombre = f"f{k:03d}{Path(ruta).suffix.lower()}"
                shutil.copyfile(ruta, tmp / nombre)
                nombres[clave] = nombre
            lista = " ".join(f"'{n}'" for n in nombres.values())
            script = (f"cd '{_wsl_ruta(tmp)}' && timeout {timeout} /usr/bin/soffice --headless --norestore "
                      f"-env:UserInstallation=file:///tmp/lo_prof_banco --convert-to pdf --outdir '{_wsl_ruta(tmp)}' "
                      f"{lista} >/dev/null 2>&1")
            try:
                subprocess.run([wsl, "-d", distro, "--", "bash", "-c", script], capture_output=True, timeout=timeout + 60)
            except subprocess.TimeoutExpired:
                pass
            for clave, nombre in nombres.items():
                pdf = tmp / (Path(nombre).stem + ".pdf")
                if pdf.is_file():
                    shutil.move(str(pdf), str(destino / f"{clave}.pdf"))
                    salida[clave] = destino / f"{clave}.pdf"
                else:
                    salida[clave] = None
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if reintentar:
        rutas = dict(items)
        for clave in [c for c, pdf in salida.items() if pdf is None]:
            salida.update(a_pdf_libreoffice_lote([(clave, rutas[clave])], destino, tam=1, timeout=240, reintentar=False))
    return salida


# ------------------------------------------------------------------ Chrome
def _chrome_captura(url: str, png: Path, ancho: int, alto: int, timeout: int = 90) -> bool:
    png.parent.mkdir(parents=True, exist_ok=True)
    perfil = tempfile.mkdtemp(prefix="chrome_perfil_")
    try:
        subprocess.run([_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                        f"--user-data-dir={perfil}", f"--window-size={ancho},{alto}", f"--screenshot={png}", url],
                       capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    finally:
        shutil.rmtree(perfil, ignore_errors=True)
    return png.is_file()


def _chrome_dom(url: str, timeout: int = 90) -> str:
    perfil = tempfile.mkdtemp(prefix="chrome_perfil_")
    try:
        r = subprocess.run([_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={perfil}",
                            "--virtual-time-budget=4000", "--dump-dom", url], capture_output=True, timeout=timeout)
        return r.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return ""
    finally:
        shutil.rmtree(perfil, ignore_errors=True)


def _url(p: Path) -> str:
    return Path(p).resolve().as_uri()


def md_a_html(md: str, ancho: int) -> str:
    from markdown_it import MarkdownIt
    cuerpo = MarkdownIt("commonmark", {"html": True}).enable("table").render(md)
    return f"<!doctype html><meta charset='utf-8'><style>{CSS_NEUTRO % ancho}</style><body>{cuerpo}</body>"


def render_markdown(md_ruta: Path, png: Path, ancho: int, alto: int) -> tuple[Path | None, str]:
    """Markdown -> HTML (guardado junto al PNG) -> PNG con Chrome. Devuelve (png, html)."""
    htm = md_a_html(md_ruta.read_text("utf-8", errors="replace"), ancho - 60)
    ruta_html = png.with_suffix(".html")
    ruta_html.parent.mkdir(parents=True, exist_ok=True)
    ruta_html.write_text(htm, "utf-8")
    ok = _chrome_captura(_url(ruta_html), png, ancho, alto)
    return (png if ok else None), htm


_JS_PALABRAS = r"""
<script>
window.addEventListener('load', function(){
  var out=[]; var svg=document.querySelector('svg');
  var r=svg.getBoundingClientRect();
  var vb=svg.viewBox.baseVal; var sx=(vb&&vb.width)?vb.width/r.width:1, sy=(vb&&vb.height)?vb.height/r.height:1;
  var ts=svg.querySelectorAll('text');
  for(var i=0;i<ts.length;i++){
    var t=ts[i]; var s=t.textContent; var n=t.getNumberOfChars(); var cur='',box=null;
    var cs=getComputedStyle(t);
    function cierra(){ if(cur){ out.push({t:cur,c:box,fs:parseFloat(cs.fontSize)*(r.width/((vb&&vb.width)?vb.width:r.width))}); } cur='';box=null; }
    for(var k=0;k<n && k<s.length;k++){
      var ch=s[k];
      if(/\s/.test(ch)){ cierra(); continue; }
      var e=t.getExtentOfChar(k); var m=t.getScreenCTM();
      var p0=svg.createSVGPoint(); p0.x=e.x; p0.y=e.y; var p1=svg.createSVGPoint(); p1.x=e.x+e.width; p1.y=e.y+e.height;
      var a=p0.matrixTransform(m), b=p1.matrixTransform(m);
      var c=[Math.min(a.x,b.x)-r.left,Math.min(a.y,b.y)-r.top,Math.max(a.x,b.x)-r.left,Math.max(a.y,b.y)-r.top];
      cur+=ch; box = box? [Math.min(box[0],c[0]),Math.min(box[1],c[1]),Math.max(box[2],c[2]),Math.max(box[3],c[3])] : c;
    }
    cierra();
  }
  var pre=document.createElement('pre'); pre.id='salida_palabras'; pre.textContent=JSON.stringify({w:r.width,h:r.height,palabras:out});
  document.body.appendChild(pre);
});
</script>
"""


def render_svg(svg: Path, png: Path, ancho: int, alto: int) -> Path | None:
    """SVG -> PNG al tamaño de la página original."""
    ruta_html = png.with_suffix(".svg.html")
    ruta_html.parent.mkdir(parents=True, exist_ok=True)
    ruta_html.write_text("<!doctype html><meta charset='utf-8'><style>html,body{margin:0;background:#fff}"
                         f"svg{{display:block;width:{ancho}px;height:{alto}px}}</style><body>"
                         f"<img src='{_url(svg)}' style='display:block;width:{ancho}px;height:{alto}px'></body>", "utf-8")
    return png if _chrome_captura(_url(ruta_html), png, ancho, alto) else None


def palabras_svg(svg: Path, ancho: int, alto: int) -> list[dict]:
    """Palabras visibles de un SVG (elementos ``<text>``) con su caja en px del render a (ancho, alto)."""
    cuerpo = svg.read_text("utf-8", errors="replace")
    cuerpo = re.sub(r"^<\?xml[^>]*\?>", "", cuerpo.strip())
    cuerpo = re.sub(r"<svg\b([^>]*)>", lambda m: "<svg" + re.sub(r'\s(width|height)="[^"]*"', "", m.group(1)) +
                    f' width="{ancho}" height="{alto}">', cuerpo, count=1)
    ruta_html = svg.with_suffix(".dom.html")
    ruta_html.write_text("<!doctype html><meta charset='utf-8'><style>html,body{margin:0}svg{display:block}</style><body>"
                         + cuerpo + _JS_PALABRAS + "</body>", "utf-8")
    try:
        dom = _chrome_dom(_url(ruta_html))
    finally:
        ruta_html.unlink(missing_ok=True)
    m = re.search(r'<pre id="salida_palabras">(.*?)</pre>', dom, re.S)
    if not m:
        return []
    datos = json.loads(html.unescape(m.group(1)))
    return [{"t": p["t"], "c": p["c"], "fs": p.get("fs")} for p in datos["palabras"] if p["c"]]
