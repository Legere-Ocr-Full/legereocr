r"""Mide los marcadores del PDF buscable con verdad SINTETICA (PIL + OCR real).

    benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -I benchmark\pdf_indice\medir.py [--docs 12]

Cada documento es un escaneo sintetico (PNG -> PDF de imagen) con titulos de 1 a 3 niveles, alturas y
numeracion conocidas. Se corre ``Legere.pdf_buscable`` y se compara ``/Outlines`` contra la verdad:
precision y recall de marcadores (texto normalizado), nivel correcto y pagina correcta entre los
emparejados. Mide ademas el tamano y el tiempo que anade el indice (con y sin ``indice=``) y que el PDF abra
en pdfium y pikepdf. Sin datos reales.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FUENTES = Path(r"C:\Windows\Fonts")
PALABRAS = ("contrato objeto entidad plazo valor pago garantia obligaciones supervision informe resultado "
            "analisis metodo alcance definiciones proceso control registro revision entrega seguimiento").split()
TITULOS = ("Introduccion", "Alcance", "Definiciones", "Metodologia", "Resultados", "Analisis", "Conclusiones",
           "Recomendaciones", "Cronograma", "Presupuesto", "Riesgos", "Anexos", "Antecedentes", "Objetivos")


def norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t.lower())
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in t if unicodedata.category(c) != "Mn"))


# cuerpo = 30 px. ``marcado``: titulos claramente mayores (2.2x/1.6x/1.3x). ``word``: los estilos por defecto
# de un procesador de texto (16/13/12 pt sobre 11 pt: 1.45x/1.18x/1.09x), que son los mas dificiles.
PERFILES = {"marcado": {1: 66, 2: 48, 3: 38}, "word": {1: 44, 2: 36, 3: 33}}


def generar_doc(rng: random.Random, n_paginas: int, numerado: bool, perfil: str = "marcado"):
    """-> (imagenes PIL, verdad [(nivel, texto, pagina)])."""
    from PIL import Image, ImageDraw, ImageFont
    cuerpo = ImageFont.truetype(str(FUENTES / "arial.ttf"), 30)
    tam = PERFILES[perfil]
    fuentes = {n: ImageFont.truetype(str(FUENTES / "arialbd.ttf"), t) for n, t in tam.items()}
    nombres = rng.sample(TITULOS, len(TITULOS))
    verdad, paginas = [], []
    cap = sub = 0
    for pg in range(n_paginas):
        im = Image.new("RGB", (1654, 2339), "white")
        d = ImageDraw.Draw(im)
        y = 180
        for _ in range(rng.randint(2, 3)):
            if y > 1700:
                break
            nivel = 1 if (cap == 0 or rng.random() < 0.35) else (2 if rng.random() < 0.7 else 3)
            if nivel == 1:
                cap, sub = cap + 1, 0
                num = f"{cap}. "
            elif nivel == 2:
                sub += 1
                num = f"{cap}.{sub} "
            else:
                sub = max(sub, 1)
                num = f"{cap}.{sub}.1 "
            texto = (num if numerado else "") + nombres[(len(verdad)) % len(nombres)]
            d.text((140, y), texto, font=fuentes[nivel], fill="black")
            verdad.append((nivel, texto, pg))
            y += tam[nivel] + 70
            for _ in range(rng.randint(5, 7)):
                d.text((140, y), " ".join(rng.choice(PALABRAS) for _ in range(rng.randint(8, 11))),
                       font=cuerpo, fill="black")
                y += 46
            y += 70
        paginas.append(im)
    return paginas, verdad


def leer_marcadores(ruta: Path):
    import pikepdf
    salida = []
    with pikepdf.open(ruta) as pdf, pdf.open_outline() as esq:
        def rec(items, nivel):
            for it in items:
                pag = pdf.pages.index(pikepdf.Page(it.destination[0])) if it.destination else None
                salida.append((nivel, str(it.title), pag))
                rec(it.children, nivel + 1)
        rec(esq.root, 1)
    return salida


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=12)
    ap.add_argument("--semilla", type=int, default=11)
    ap.add_argument("--perfil", choices=sorted(PERFILES), default="marcado")
    ap.add_argument("--salida", type=Path, default=None)
    args = ap.parse_args()
    import pypdfium2 as pdfium
    from legereocr import Legere
    from legereocr.salidas import indice_pdf

    rng = random.Random(args.semilla)
    tp = fp = fn = nivel_ok = pag_ok = 0
    t_con = t_sin = t_indice = 0.0
    b_con = b_sin = 0
    abre = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with Legere() as lg:
            for k in range(args.docs):
                numerado = k % 3 != 2          # un tercio sin numeracion: el nivel solo depende del tamano
                paginas, verdad = generar_doc(rng, rng.randint(3, 5), numerado, args.perfil)
                src = tmp / f"d{k}.pdf"
                paginas[0].save(src, save_all=True, append_images=paginas[1:], resolution=200)
                o1, o2 = tmp / f"d{k}_con.pdf", tmp / f"d{k}_sin.pdf"
                t0 = time.perf_counter()
                doc = lg.pdf_buscable(src, o1, indice=True)
                t_con += time.perf_counter() - t0
                t0 = time.perf_counter()
                lg.pdf_buscable(src, o2, indice=False)
                t_sin += time.perf_counter() - t0
                b_con += o1.stat().st_size
                b_sin += o2.stat().st_size
                import pikepdf
                with pikepdf.open(o1) as pdf:
                    t0 = time.perf_counter()
                    indice_pdf.titulos_del_documento(doc.paginas)
                    t_indice += time.perf_counter() - t0
                p = pdfium.PdfDocument(str(o1))
                abre += 1 if len(list(p.get_toc())) > 0 else 0
                p.close()
                lei = leer_marcadores(o1)
                usadas = set()
                for niv, txt, pag in verdad:
                    j = next((i for i, (n2, t2, p2) in enumerate(lei)
                              if i not in usadas and norm(t2) == norm(txt)), None)
                    if j is None:
                        j = next((i for i, (n2, t2, p2) in enumerate(lei) if i not in usadas
                                  and len(norm(txt)) > 4 and norm(txt) in norm(t2)), None)
                    if j is None:
                        fn += 1
                        continue
                    usadas.add(j)
                    tp += 1
                    nivel_ok += lei[j][0] == niv
                    pag_ok += lei[j][2] == pag
                fp += len(lei) - len(usadas)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    res = {"perfil": args.perfil, "docs": args.docs, "marcadores_verdad": tp + fn, "precision": round(prec, 3), "recall": round(rec, 3),
           "nivel_correcto": round(nivel_ok / max(1, tp), 3), "pagina_correcta": round(pag_ok / max(1, tp), 3),
           "abre_en_pdfium_con_toc": f"{abre}/{args.docs}",
           "bytes_extra_por_doc": round((b_con - b_sin) / args.docs),
           "ms_indice_por_doc": round(1000 * t_indice / args.docs, 2),
           "s_total_con": round(t_con, 2), "s_total_sin": round(t_sin, 2)}
    print(json.dumps(res, indent=1))
    if args.salida:
        args.salida.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
