"""A.6: banco de PDF nacidos digitales con verdad, generado con el navegador (HTML a PDF) y retocado con pikepdf.

    python -I -X utf8 benchmark/sindato/nativo_banco.py generar --salida CARPETA [--paginas 10] [--semilla 7]

Necesita ``LEGERE_NAVEGADOR`` (ruta al ejecutable de Edge/Chrome; sin valor por defecto). Texto sintético (vocabulario
inglés de este archivo); no se usa ningún documento real. Escribe ``<caso>.pdf`` y ``verdad.json``
(``{caso: {"orden": bool, "paginas": [texto, ...]}}``; ``orden`` False = el orden de lectura entre bloques es ambiguo).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PALABRAS = """
the of and to in is that for it as was with be by on not he this are or his from at which but have an had they you were
their one all we can her has there been if more when will would who so no she other its may these two new some could time
these first than only into over such after most also made many before must through back years where much your way well
down should because each just those people how too little state good very make world still own see men work long get here
between both life being under never day same another know while last might us great old year off come since against go came
right used take three office official final find field file fine fish fifty flow flower fly flat floor flight effect effort
affect afford difficult different efficient sufficient traffic staff stuff offer coffee affirm confirm profile profit benefit
definite fiction finance certificate specific scientific significant classified notified modified justified identified
administration international government development information organization communication environmental transportation
understanding professional engineering architecture manufacturing responsibility opportunity relationship performance
infrastructure investigation consideration implementation distribution competition independent management measurement
description conversation experience population education production collection protection direction instruction
construction regulation foundation generation operation situation condition position decision division provision
temperature structure literature agriculture furniture adventure measure pressure treasure leisure pleasure
mountain river village market garden window kitchen morning evening winter summer letter paper machine engine bridge road
station library hospital museum theatre factory harbour forest valley island coast desert season weather picture
""".split()

CASOS = {
    # nombre: (css de cuerpo, columnas, palabras por pagina, guiones suaves, orden estricto)
    "simple": ("font-family:'Times New Roman',serif;font-size:11pt", 1, 330, False, True),
    "sans": ("font-family:Arial,sans-serif;font-size:10pt", 1, 380, False, True),
    "ligaduras": ("font-family:'Palatino Linotype',Georgia,serif;font-size:11pt;font-variant-ligatures:common-ligatures;"
                  "text-rendering:optimizeLegibility", 1, 300, False, True),
    "col2": ("font-family:'Times New Roman',serif;font-size:10pt", 2, 400, False, True),
    "col3": ("font-family:'Times New Roman',serif;font-size:9pt", 3, 450, False, True),
    "guiones": ("font-family:'Times New Roman',serif;font-size:11pt", 2, 330, True, True),
    "girada": ("font-family:'Times New Roman',serif;font-size:11pt", 1, 330, False, True),
    "lateral": ("font-family:Georgia,serif;font-size:11pt", 1, 300, False, False),
    "sin_tounicode": ("font-family:'Times New Roman',serif;font-size:11pt", 1, 330, False, True),
    "mixto": ("font-family:'Times New Roman',serif;font-size:11pt", 1, 330, False, True),
}
_VOCALES = "aeiouy"


def con_guiones_suaves(palabra: str) -> str:
    """Inserta U+00AD tras vocal+consonante en palabras largas (mínimo 3 letras a cada lado)."""
    if len(palabra) < 8:
        return palabra
    partes, ultimo = [], 0
    for i in range(3, len(palabra) - 3):
        if palabra[i - 1] in _VOCALES and palabra[i] not in _VOCALES and i - ultimo >= 3:
            partes.append(palabra[ultimo:i])
            ultimo = i
    partes.append(palabra[ultimo:])
    return "­".join(partes)


def parrafos(rng: random.Random, n_palabras: int) -> list[str]:
    salida, restante = [], n_palabras
    while restante > 0:
        k = min(restante, rng.randint(50, 110))
        frases, usadas = [], 0
        while usadas < k:
            m = min(k - usadas, rng.randint(7, 18))
            if m < 3 and frases:
                frases[-1] = frases[-1][:-1] + " " + " ".join(rng.choice(PALABRAS) for _ in range(m)) + "."
            else:
                p = [rng.choice(PALABRAS) for _ in range(m)]
                frases.append(p[0].capitalize() + " " + " ".join(p[1:]) + ".")
            usadas += m
        salida.append(" ".join(frases))
        restante -= k
    return salida


def html_pagina(paras: list[str], columnas: int, suaves: bool, lateral: str | None) -> str:
    cuerpo = []
    for p in paras:
        t = " ".join(con_guiones_suaves(w) for w in p.split(" ")) if suaves else p
        cuerpo.append(f"<p>{t}</p>")
    cols = f"column-count:{columnas};column-gap:9mm;" if columnas > 1 else ""
    lat = (f"<div style='position:absolute;right:4mm;top:30mm;writing-mode:vertical-rl;transform:rotate(180deg);"
           f"font-size:9pt'>{lateral}</div>") if lateral else ""
    return f"<section class='pag'><div style='{cols}'>{''.join(cuerpo)}</div>{lat}</section>"


def construir_html(estilo: str, paginas: list[str]) -> str:
    return (f"<!doctype html><html lang='en'><meta charset='utf-8'><style>@page{{size:A4;margin:18mm}}"
            f"body{{{estilo};margin:0}}p{{text-align:justify;margin:0 0 6pt;line-height:1.35}}"
            f".pag{{page-break-after:always;position:relative;height:255mm;overflow:hidden}}</style><body>"
            + "".join(paginas) + "</body></html>")


def navegador_a_pdf(html: str, destino: Path) -> None:
    exe = os.environ.get("LEGERE_NAVEGADOR")
    if not exe:
        raise SystemExit("falta LEGERE_NAVEGADOR (ruta al ejecutable de Edge o Chrome)")
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "doc.html"
        f.write_text(html, encoding="utf8")
        perfil = Path(tmp) / "perfil"
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={perfil}",
                        f"--print-to-pdf={destino}", f.as_uri()], check=True, timeout=180,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def quitar_tounicode(pdf_ruta: Path) -> int:
    import pikepdf
    n = 0
    with pikepdf.open(pdf_ruta, allow_overwriting_input=True) as pdf:
        for obj in pdf.objects:
            if isinstance(obj, pikepdf.Dictionary) and obj.get("/Type") == "/Font" and "/ToUnicode" in obj:
                del obj["/ToUnicode"]
                n += 1
        pdf.save(pdf_ruta)
    return n


def girar(pdf_ruta: Path, grados: int) -> None:
    import pikepdf
    with pikepdf.open(pdf_ruta, allow_overwriting_input=True) as pdf:
        for p in pdf.pages:
            p.Rotate = grados
        pdf.save(pdf_ruta)


def escanear_impares(pdf_ruta: Path, dpi: int = 150) -> list[int]:
    """Sustituye las páginas impares (1, 3, ...) por su imagen (página escaneada, sin capa de texto)."""
    import pikepdf
    import pypdfium2 as pdfium
    from PIL import Image
    doc = pdfium.PdfDocument(str(pdf_ruta))
    n = len(doc)
    impares = [i for i in range(n) if i % 2 == 1]
    with tempfile.TemporaryDirectory() as tmp:
        imgs = {}
        for i in impares:
            im = doc[i].render(scale=dpi / 72).to_pil().convert("L")
            ruta = Path(tmp) / f"p{i}.pdf"
            im.save(ruta, "PDF", resolution=dpi)
            imgs[i] = ruta
        doc.close()
        with pikepdf.open(pdf_ruta) as base, pikepdf.new() as out:
            for i in range(n):
                if i in imgs:
                    with pikepdf.open(imgs[i]) as one:
                        out.pages.append(one.pages[0])
                else:
                    out.pages.append(base.pages[i])
            out.save(pdf_ruta.with_suffix(".tmp.pdf"))
    pdf_ruta.with_suffix(".tmp.pdf").replace(pdf_ruta)
    return impares


def generar(salida: Path, n_paginas: int, semilla: int) -> dict:
    import pypdfium2 as pdfium
    salida.mkdir(parents=True, exist_ok=True)
    verdad = {}
    for caso, (estilo, cols, palabras, suaves, orden) in CASOS.items():
        rng = random.Random(f"{semilla}-{caso}")
        paginas_html, textos = [], []
        for _ in range(n_paginas):
            ps = parrafos(rng, palabras)
            lateral = None
            if caso == "lateral":
                lateral = " ".join(rng.choice(PALABRAS) for _ in range(6)).capitalize() + "."
            paginas_html.append(html_pagina(ps, cols, suaves, lateral))
            textos.append("\n\n".join(ps) + (("\n\n" + lateral) if lateral else ""))
        ruta = salida / f"{caso}.pdf"
        navegador_a_pdf(construir_html(estilo, paginas_html), ruta)
        doc = pdfium.PdfDocument(str(ruta))
        n = len(doc)
        doc.close()
        if n != n_paginas:
            print(f"AVISO {caso}: {n} páginas en vez de {n_paginas} (se descarta)", file=sys.stderr)
            continue
        if caso == "sin_tounicode":
            print(caso, "fuentes sin ToUnicode:", quitar_tounicode(ruta))
        elif caso == "girada":
            girar(ruta, 90)
        elif caso == "mixto":
            print(caso, "páginas escaneadas:", escanear_impares(ruta))
        verdad[caso] = {"orden": orden, "paginas": textos}
        print(caso, "ok", n)
    (salida / "verdad.json").write_text(json.dumps(verdad, ensure_ascii=False), encoding="utf8")
    return verdad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["generar"])
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--paginas", type=int, default=10)
    ap.add_argument("--semilla", type=int, default=7)
    a = ap.parse_args()
    generar(a.salida, a.paginas, a.semilla)


if __name__ == "__main__":
    main()
