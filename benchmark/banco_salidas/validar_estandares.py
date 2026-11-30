"""Valida las salidas de ``estandares.py`` contra sus estándares, con validadores externos reales.

  PDF/A-2B   veraPDF (CLI) sobre ``pdfa.pdf`` y ``pdfa_mrc.pdf`` (y, solo para informar, ``fiel.pdf`` y ``transcrito.pdf``)
  PDF        ``pikepdf.Pdf.check_pdf_syntax()`` (la misma comprobación de ``qpdf --check``) sobre todos los PDF
  ALTO v4    XSD oficial de la Biblioteca del Congreso (alto-4-4.xsd + xlink.xsd)
  hOCR       ``hocr-check`` (hocr-tools) + comprobaciones propias (XML bien formado, bbox dentro de la página,
             propiedades obligatorias, escape de ``<`` ``&`` ``"``)
  Word/Excel zip íntegro, cada parte XML bien formada, ``python-docx`` / ``openpyxl`` abren

Se corre con un python que tenga ``pikepdf lxml python-docx openpyxl hocr-tools``. Variables (sin valor por defecto):
``VERAPDF_JAVA`` (java.exe), ``VERAPDF_CP`` (carpeta ``bin`` de veraPDF), ``ALTO_XSD_DIR`` (con alto-4-4.xsd y xlink.xsd),
``HOCR_CHECK`` (ejecutable hocr-check). Los que falten se omiten y se informa «no medido».

Uso: python -X utf8 validar_estandares.py --salida DIR --json resultado.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

PDF_A = ("pdfa.pdf", "pdfa_mrc.pdf")
PDF_INFO = ("fiel.pdf", "transcrito.pdf")


def verapdf(archivos: list[Path], flavour: str = "2b") -> dict[str, dict]:
    java, cp = os.environ.get("VERAPDF_JAVA"), os.environ.get("VERAPDF_CP")
    if not java or not cp or not archivos:
        return {}
    from lxml import etree
    res: dict[str, dict] = {}
    for i in range(0, len(archivos), 40):
        lote = archivos[i:i + 40]
        p = subprocess.run([java, "-cp", str(Path(cp) / "*"), "org.verapdf.apps.GreenfieldCliWrapper", "--flavour",
                            flavour, "--format", "xml", *map(str, lote)], capture_output=True, timeout=1800)
        raiz = etree.fromstring(p.stdout)
        for job in raiz.iter("job"):
            nombre = job.find("item/name").text
            vr = job.find("validationReport")
            reglas, excepcion = [], None
            if vr is None:
                excepcion = (job.findtext("taskException/exceptionMessage") or "sin informe")[:200]
                conforme = False
            else:
                conforme = vr.get("isCompliant") == "true"
                for r in vr.iter("rule"):
                    if r.get("status") == "failed":
                        reglas.append({"clausula": r.get("clause"), "prueba": r.get("testNumber"),
                                       "fallos": int(r.get("failedChecks", "0")),
                                       "descripcion": (r.findtext("description") or "")[:160]})
            res[str(Path(nombre))] = {"conforme": conforme, "reglas": reglas, "excepcion": excepcion}
    return res


def pdf_check(ruta: Path) -> list[str]:
    import pikepdf
    try:
        with pikepdf.open(ruta) as pdf:
            return [str(m) for m in pdf.check_pdf_syntax()]
    except Exception as exc:  # noqa: BLE001
        return [f"no abre: {type(exc).__name__}: {str(exc)[:150]}"]


_XSD: dict = {}


def alto_xsd(texto: str) -> list[str]:
    d = os.environ.get("ALTO_XSD_DIR")
    if not d:
        return ["no medido: falta ALTO_XSD_DIR"]
    from lxml import etree
    if "e" not in _XSD:
        # el XSD importa xlink.xsd por URL (la LoC limita las descargas): se apunta al archivo local oficial
        txt = (Path(d) / "alto-4-4.xsd").read_text("utf-8").replace(
            "http://www.loc.gov/standards/xlink/xlink.xsd", (Path(d) / "xlink.xsd").resolve().as_uri())
        _XSD["e"] = etree.XMLSchema(etree.fromstring(txt.encode("utf-8")))
    esq = _XSD["e"]
    try:
        doc = etree.fromstring(texto.encode("utf-8"))
    except etree.XMLSyntaxError as exc:
        return [f"XML mal formado: {exc}"[:200]]
    esq.validate(doc)
    return [f"l.{e.line}: {e.message}"[:220] for e in esq.error_log][:10]


_CLASES = ("ocr_carea", "ocr_par", "ocr_line", "ocrx_word", "ocr_photo", "ocr_table", "ocr_separator")


def hocr_propio(texto: str) -> list[str]:
    from lxml import etree
    fallos = []
    try:
        raiz = etree.fromstring(texto.encode("utf-8"))
    except etree.XMLSyntaxError as exc:
        return [f"XML mal formado (escape de < & comillas): {exc}"[:200]]
    paginas = raiz.xpath("//*[contains(concat(' ',@class,' '),' ocr_page ')]")
    if not paginas:
        fallos.append("sin ocr_page")
    bb = re.compile(r"bbox (-?\d+) (-?\d+) (-?\d+) (-?\d+)")
    for pg in paginas:
        m = bb.search(pg.get("title", ""))
        if not m:
            fallos.append("ocr_page sin bbox")
            continue
        x0, y0, x1, y1 = map(int, m.groups())
        for el in pg.iter():
            cl = (el.get("class") or "").split()
            if not any(c in _CLASES for c in cl):
                continue
            m2 = bb.search(el.get("title", ""))
            if not m2:
                fallos.append(f"{cl[0]} sin bbox")
                continue
            a, b, c, d = map(int, m2.groups())
            if a < x0 or b < y0 or c > x1 or d > y1 or c < a or d < b:
                fallos.append(f"{cl[0]} bbox fuera de la página o invertida: {a},{b},{c},{d}")
    return fallos[:10]


def hocr_check(ruta: Path, sin_solapes: bool = True) -> list[str]:
    """``hocr-check``; con ``sin_solapes`` (``-o``) solo las comprobaciones estructurales de la especificación."""
    exe = os.environ.get("HOCR_CHECK")
    if not exe:
        return ["no medido: falta HOCR_CHECK"]
    cmd = [exe] if exe.lower().endswith(".exe") else [sys.executable, "-X", "utf8", exe]  # hocr-check es un script de Python
    p = subprocess.run([*cmd, *(["-o"] if sin_solapes else []), str(ruta)], capture_output=True, text=True, timeout=300)
    # salida TAP: «ok N - ...» es acierto; lo demás («not ok», trazas) es fallo
    salida = [ln[:200] for ln in (p.stdout + p.stderr).strip().splitlines() if ln.strip() and not ln.startswith("ok ")]
    return salida if (p.returncode != 0 or salida) else []


def hocr_solapes(texto: str, umbral: float = 0.2) -> dict[str, int]:
    """Pares de cajas (línea, párrafo, área) de la MISMA página que se solapan más del ``umbral`` de la mayor.

    Es la heurística ``mostly_nonoverlapping`` de hocr-check, pero por página: hocr-check busca con ``//`` y en un
    documento de varias páginas compara cajas de páginas distintas entre sí.
    """
    from lxml import etree
    raiz = etree.fromstring(texto.encode("utf-8"))
    bb = re.compile(r"bbox (-?\d+) (-?\d+) (-?\d+) (-?\d+)")

    def area(u):
        return max(0, u[2] - u[0]) * max(0, u[3] - u[1])

    cuenta = {"ocr_line": 0, "ocr_par": 0, "ocr_carea": 0}
    for pg in raiz.xpath("//*[@class='ocr_page']"):
        for cls in cuenta:
            cajas = [tuple(map(int, m.groups())) for el in pg.xpath(f".//*[@class='{cls}']")
                     if (m := bb.search(el.get("title", "")))]
            for i, u in enumerate(cajas):
                for v in cajas[i + 1:]:
                    inter = (max(u[0], v[0]), max(u[1], v[1]), min(u[2], v[2]), min(u[3], v[3]))
                    if area(inter) / max(area(u), area(v), 1) > umbral:
                        cuenta[cls] += 1
    return cuenta


def zip_ooxml(ruta: Path, abrir) -> list[str]:
    from lxml import etree
    fallos = []
    try:
        with zipfile.ZipFile(ruta) as z:
            mal = z.testzip()
            if mal:
                fallos.append(f"zip corrupto: {mal}")
            for n in z.namelist():
                if n.endswith((".xml", ".rels", ".vml")):
                    try:
                        etree.fromstring(z.read(n))
                    except etree.XMLSyntaxError as exc:
                        fallos.append(f"{n}: {exc}"[:150])
    except zipfile.BadZipFile as exc:
        return [f"no es zip: {exc}"]
    try:
        abrir(ruta)
    except Exception as exc:  # noqa: BLE001
        fallos.append(f"no abre: {type(exc).__name__}: {str(exc)[:150]}")
    return fallos[:10]


def _abrir_docx(r):
    import docx
    d = docx.Document(str(r))
    list(d.paragraphs)
    list(d.tables)


def _abrir_xlsx(r):
    import openpyxl
    wb = openpyxl.load_workbook(str(r))
    for ws in wb.worksheets:
        _ = ws.max_row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    carpetas = sorted(p for p in a.salida.iterdir() if p.is_dir())
    res: dict = {"verapdf_pdfa": {}, "verapdf_info": {}, "qpdf": {}, "alto": {}, "hocr": {}, "word": {}, "excel": {}}
    for tipo in PDF_A + PDF_INFO:
        arch = [c / tipo for c in carpetas if (c / tipo).is_file()]
        for r, v in verapdf(arch).items():
            destino = res["verapdf_pdfa"] if tipo in PDF_A else res["verapdf_info"]
            destino.setdefault(tipo, {})[Path(r).parent.name] = v
        for f in arch:
            res["qpdf"].setdefault(tipo, {})[f.parent.name] = pdf_check(f)
    for c in carpetas:
        if (c / "alto.xml").is_file():
            res["alto"][c.name] = alto_xsd((c / "alto.xml").read_text("utf-8"))
        if (c / "hocr.html").is_file():
            t = (c / "hocr.html").read_text("utf-8")
            res["hocr"][c.name] = {"hocr_check": hocr_check(c / "hocr.html"), "propio": hocr_propio(t),
                                   "hocr_check_con_solapes": hocr_check(c / "hocr.html", False),
                                   "solapes_por_pagina": hocr_solapes(t)}
        if (c / "word.docx").is_file():
            res["word"][c.name] = zip_ooxml(c / "word.docx", _abrir_docx)
        if (c / "excel.xlsx").is_file():
            res["excel"][c.name] = zip_ooxml(c / "excel.xlsx", _abrir_xlsx)
    a.json.write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    print("escrito", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
