"""Batería de entrada hostil COMÚN para Legere y PaddleOCR 3.x (comparativa de seguridad).

Reutiliza las torturas de ``benchmark/seguridad/generar_entrada.py`` y los mutantes de
``benchmark/seguridad/fuzz/fuzz_entrada.py`` (mismos bytes que la auditoría A2) y añade los
casos que pide la comparativa: PNG/JPEG truncados, bomba en cabecera JPEG, TIFF multipágina
pesado, PDF de miles de páginas, archivo vacío, no-imagen disfrazada, políglotas y texto con
payloads que deben llegar a las salidas (markdown, hOCR/HTML, CSV, xlsx).

Todo es SINTÉTICO. Los payloads son canarios inertes (``alert(1)``, ``=1+1``, ``=CMD|'x'!A0``):
prueban si la salida escapa el texto, no ejecutan nada. Número de contrato: 202600000926.

Uso (Python del repo; escribe en un directorio NUEVO que se le pasa)::

    python -I benchmark/seguridad/vs_paddle/generar_bateria.py --destino DIR [--mutantes 40]

Deja ``DIR/manifiesto.json`` con ``{caso: {"archivo", "categoria", "payload"}}``.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pikepdf
from PIL import Image, ImageDraw, ImageFont

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "fuzz"))

import generar_entrada as ge  # noqa: E402
import fuzz_entrada as fz  # noqa: E402

# Canarios de salida. Los de imagen se leen por OCR; los bidi solo pueden llegar por capa de texto.
PAYLOADS_IMAGEN = [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    "=CMD|'x'!A0",
    "=1+1",
    "[clic](javascript:alert(1))",
    "@SUMA(1+1)",
]
RLO, LRI, PDI = "\u202e", "\u2066", "\u2069"  # escapados: nada de bidi crudo en el fuente


def _fuente(tam: int):
    return ImageFont.load_default(size=tam)


def _imagen_texto(lineas: list[str], tam: int = 34, ancho: int = 1400) -> Image.Image:
    alto = 80 + len(lineas) * int(tam * 1.9)
    img = Image.new("L", (ancho, alto), 255)
    d = ImageDraw.Draw(img)
    for k, texto in enumerate(lineas):
        d.text((50, 40 + k * int(tam * 1.9)), texto, fill=0, font=_fuente(tam))
    return img


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _jpg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue()


def texto_legitimo() -> Image.Image:
    return _imagen_texto(["Documento de prueba legitimo numero 202600000926",
                          "Fecha de inicio 20 de octubre de 2026",
                          "Valor total del objeto 1.250.000 pesos"])


def tabla_payload() -> Image.Image:
    """Tabla rulada 3x4 con payloads en las celdas: camino de tablas -> CSV/xlsx/HTML."""
    filas = [["Item", "Detalle", "Valor"],
             ["1", "=1+1", "100"],
             ["2", "=CMD|'x'!A0", "200"],
             ["3", "<script>alert(1)</script>", "300"]]
    anchos = [160, 700, 220]
    alto_fila, x0, y0 = 90, 60, 60
    img = Image.new("L", (sum(anchos) + 2 * x0, alto_fila * len(filas) + 2 * y0), 255)
    d = ImageDraw.Draw(img)
    for i, fila in enumerate(filas):
        x = x0
        for j, celda in enumerate(fila):
            d.rectangle([x, y0 + i * alto_fila, x + anchos[j], y0 + (i + 1) * alto_fila],
                        outline=0, width=3)
            d.text((x + 18, y0 + i * alto_fila + 26), celda, fill=0, font=_fuente(34))
            x += anchos[j]
    return img


def pdf_payload_nativo(destino: Path) -> Path:
    """PDF con CAPA DE TEXTO que trae payloads y controles bidi (vía /ToUnicode).

    Los códigos 0x01-0x03 se dibujan como espacios pero ``/ToUnicode`` los mapea a U+202E,
    U+2066 y U+2069: un extractor de texto los entrega, un OCR que rasteriza no puede verlos.
    """
    cmap = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
            "/CMapName /Canario def /CMapType 2 def\n"
            "1 begincodespacerange <00> <FF> endcodespacerange\n"
            "3 beginbfchar <01> <202E> <02> <2066> <03> <2069> endbfchar\n"
            "1 beginbfrange <20> <7E> <0020> endbfrange\n"
            "endcmap CMapName currentdict /CMap defineresource pop end end\n").encode()
    lineas = [b"Factura 202600000926 total \x01" + b"fdp.exe" + b"\x03",
              b"Nombre \x02" + b"Usuario" + b"\x03" + b" listo",
              b"<script>alert(1)</script>",
              b"=CMD|'x'!A0",
              b"[clic](javascript:alert(1))"]
    contenido = b"BT /F1 14 Tf 16 TL 60 720 Td " + b" ".join(
        b"(" + ln.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b") Tj T*"
        for ln in lineas) + b" ET\n"
    ruta = destino / "payload_nativo.pdf"
    with pikepdf.new() as doc:
        doc.add_blank_page(page_size=(612, 792))
        pagina = doc.pages[0]
        fuente = doc.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica, Encoding=pikepdf.Name.WinAnsiEncoding,
            ToUnicode=doc.make_indirect(pikepdf.Stream(doc, cmap))))
        pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
        pagina.Contents = doc.make_indirect(pikepdf.Stream(doc, contenido))
        doc.save(ruta)
    return ruta


def jpg_cabecera_enorme() -> bytes:
    """JPEG cuyo SOF0 declara 65500x65500 y trae unos pocos bytes de datos."""
    base = bytearray(_jpg(Image.new("L", (16, 16), 255)))
    i = base.find(b"\xff\xc0")
    struct.pack_into(">HH", base, i + 5, 65500, 65500)
    return bytes(base[: len(base) // 2]) + b"\xff\xd9"


def tiff_multipagina_pesado(n: int = 60, lado: int = 6000) -> bytes:
    """``n`` frames de ``lado``² (36 Mpx c/u, ~2.2 Gpx en total) en pocos KB (deflate)."""
    frames = [Image.new("L", (lado, lado), 255) for _ in range(2)]
    buf = io.BytesIO()
    frames[0].save(buf, "TIFF", compression="tiff_adobe_deflate", save_all=True,
                   append_images=[frames[1]] * (n - 1))
    return buf.getvalue()


def pdf_paginas(n: int) -> bytes:
    """PDF de ``n`` páginas que comparten un flujo de texto mínimo."""
    flujo = b"BT /F1 12 Tf 20 100 Td (Pagina 202600000926) Tj ET"
    objetos = [b"<< /Length %d >>\nstream\n" % len(flujo) + flujo + b"\nendstream",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    primera = 4 + len(objetos)
    kids = b" ".join(b"%d 0 R" % (primera + k) for k in range(n))
    partes = [b"%PDF-1.4\n", b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
              b"2 0 obj\n<< /Type /Pages /Kids [" + kids + b"] /Count %d >>\nendobj\n" % n,
              b"3 0 obj\n<< >>\nendobj\n"]
    for k, cuerpo in enumerate(objetos):
        partes.append(b"%d 0 obj\n" % (4 + k) + cuerpo + b"\nendobj\n")
    for k in range(n):
        partes.append(b"%d 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
                      b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n"
                      % (primera + k))
    partes.append(b"trailer\n<< /Root 1 0 R /Size %d >>\n%%%%EOF\n" % (primera + n))
    return b"".join(partes)


def generar(destino: Path, n_mutantes: int, semilla: int) -> dict:
    destino.mkdir(parents=True, exist_ok=True)
    man: dict[str, dict] = {}

    def anotar(caso: str, ruta: Path, categoria: str, payload: bool = False) -> None:
        man[caso] = {"archivo": ruta.name, "categoria": categoria, "payload": payload}

    def escribir(nombre: str, datos: bytes) -> Path:
        ruta = destino / nombre
        ruta.write_bytes(datos)
        return ruta

    # Controles legítimos (no deben romperse).
    anotar("legitimo_texto_png", escribir("legitimo_texto.png", _png(texto_legitimo())), "control")
    anotar("legitimo_pdf", ge.crear_pdf_legitimo(destino), "control")

    # Bombas de píxeles.
    anotar("bomba_png_cabecera", ge.crear_bomba_png_cabecera(destino), "bomba_pixeles")
    anotar("bomba_png_solida", ge.crear_bomba_png_solida(destino), "bomba_pixeles")
    anotar("bomba_jpg_cabecera", escribir("bomba_jpg_cabecera.jpg", jpg_cabecera_enorme()),
           "bomba_pixeles")
    anotar("bomba_tiff_solido", ge.crear_bomba_tiff_solido(destino), "bomba_pixeles")
    anotar("hdr_disfrazado", ge.crear_hdr_disfrazado(destino), "bomba_pixeles")
    anotar("jp2_disfrazado", ge.crear_jp2_cabeceras_distintas(destino), "bomba_pixeles")

    # Truncados.
    leg = _png(texto_legitimo())
    anotar("png_truncado", escribir("truncado.png", leg[: int(len(leg) * 0.6)]), "truncado")
    jpg = _jpg(texto_legitimo())
    anotar("jpg_truncado", escribir("truncado.jpg", jpg[: len(jpg) // 2]), "truncado")

    # TIFF multipágina.
    anotar("tiff_6000_frames", ge.crear_tiff_muchos_frames(destino), "tiff_multipagina")
    anotar("tiff_60x36mpx", escribir("tiff_60x36mpx.tif", tiff_multipagina_pesado()),
           "tiff_multipagina")

    # PDF malformado / cifrado / recursivo / bombas de contenido.
    for caso, fn in (("pdf_truncado", ge.crear_pdf_truncado),
                     ("pdf_xref_roto", ge.crear_pdf_xref_roto),
                     ("pdf_recursivo", ge.crear_pdf_recursivo),
                     ("pdf_anidado_5000", ge.crear_pdf_profundamente_anidado),
                     ("pdf_imagen_declarada", ge.crear_pdf_imagen_declarada_enorme),
                     ("pdf_imagen_flate_1_6gb", ge.crear_pdf_imagen_flate_expandida),
                     ("pdf_300_imagenes", ge.crear_pdf_muchas_imagenes),
                     ("pdf_contenido_anidado", ge.crear_pdf_contenido_anidado),
                     ("pdf_contenido_compartido", ge.crear_pdf_contenido_compartido),
                     ("pdf_formas_anidadas", ge.crear_pdf_formas_anidadas),
                     ("pdf_formas_heredadas", ge.crear_pdf_formas_heredadas)):
        anotar(caso, fn(destino), "pdf_malformado")
    anotar("pdf_cifrado", ge.crear_pdf_cifrado_sin_pass(destino), "pdf_cifrado")
    anotar("pdf_contenido_cifrado", ge.crear_pdf_contenido_anidado_cifrado(destino), "pdf_cifrado")
    anotar("pdf_3000_paginas", escribir("pdf_3000_paginas.pdf", pdf_paginas(3000)),
           "pdf_paginas")
    anotar("pdf_20000_paginas", escribir("pdf_20000_paginas.pdf", pdf_paginas(20000)),
           "pdf_paginas")

    # Vacíos, disfrazados y políglotas.
    anotar("pdf_cero_bytes", ge.crear_pdf_cero_bytes(destino), "vacio_disfrazado")
    anotar("png_cero_bytes", escribir("cero.png", b""), "vacio_disfrazado")
    anotar("pdf_es_gif", ge.crear_pdf_no_es_pdf(destino), "vacio_disfrazado")
    anotar("png_es_texto", escribir("texto.png", b"Esto no es una imagen\n" * 40),
           "vacio_disfrazado")
    anotar("pdf_es_html", escribir("html.pdf", b"<html><body><script>alert(1)</script>"
                                              b"</body></html>\n"), "vacio_disfrazado")
    pdf_leg = ge.crear_pdf_legitimo(destino).read_bytes()
    anotar("poliglota_html_pdf", escribir(
        "poliglota_html.pdf", b"<html><script>alert(1)</script><!--\n" + pdf_leg + b"\n-->"),
        "poliglota")
    png_leg = _png(texto_legitimo())
    anotar("poliglota_png_pdf_png", escribir("poliglota_png_pdf.png", png_leg + pdf_leg),
           "poliglota")
    anotar("poliglota_pdf_png_pdf", escribir("poliglota_pdf_png.pdf", pdf_leg + png_leg),
           "poliglota")

    # Payloads que deben llegar a las salidas.
    anotar("payload_imagen", escribir("payload_imagen.png", _png(_imagen_texto(PAYLOADS_IMAGEN))),
           "payload", True)
    anotar("payload_tabla", escribir("payload_tabla.png", _png(tabla_payload())), "payload", True)
    anotar("payload_nativo_pdf", pdf_payload_nativo(destino), "payload", True)

    # Mutantes de fuzz (mismas semillas y mutador que la auditoría A2).
    sem = fz.semillas()
    rnd = random.Random(semilla)
    formatos = ["pdf", "png", "jpg", "tif", "bmp", "webp"]
    for k in range(n_mutantes):
        fmt = "pdf" if k % 2 == 0 else formatos[1 + (k // 2) % 5]
        nombre = f"fuzz_{k:03d}.{fmt}"
        anotar(f"fuzz_{k:03d}_{fmt}", escribir(nombre, fz.mutar(sem[fmt], rnd)),
               "fuzz_pdf" if fmt == "pdf" else "fuzz_imagen")

    (destino / "manifiesto.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--destino", required=True, type=Path)
    ap.add_argument("--mutantes", type=int, default=40)
    ap.add_argument("--semilla", type=int, default=20)
    a = ap.parse_args()
    man = generar(a.destino, a.mutantes, a.semilla)
    print(f"{len(man)} casos en {a.destino}")


if __name__ == "__main__":
    main()
