r"""Medición de la capa relacional CON OCR en el bucle (auditoría R02).

``generar.py`` mide la geometría sintética sin OCR; aquí cada página es una
imagen SINTÉTICA renderizada con PIL que pasa por ``Legere.analizar`` (det +
rec reales, orden de lectura, bloques, campos) y se compara con los pares
etiqueta/valor que se dibujaron. Cubre las variantes con que fallan los
formularios escaneados: rótulos con y sin ``:``, rótulos largos, mayúsculas,
dos pares por fila, valor debajo, rejilla de tabla ruldada (que NO debe dar
campos), tabla con fila de título y TOTAL, página degradada y rotada.

Match de un campo: rótulo normalizado (minúsculas, sin ``:``/espacios) y valor
normalizado (solo alfanuméricos en minúscula) idénticos. Todo campo predicho
que no esté en el GT es falso positivo (incluidas las celdas de tabla).

Uso:
    .venv\Scripts\python.exe benchmark\relaciones\ocr_en_bucle.py [--perfil equilibrado] [--salida r.json]

Datos 100 % sintéticos; la fuente es la del sistema (Arial en Windows).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from legereocr import Legere  # noqa: E402

SEMILLA = 42
ANCHO, ALTO = 1654, 2339
TINTA = (20, 20, 20)
ROTULOS = ["Nombre del solicitante", "Numero de documento", "Ciudad de residencia",
           "Telefono de contacto", "Fecha de radicacion", "Referencia interna",
           "Tipo de tramite", "Dependencia", "Responsable", "Estado actual"]
CORTOS = ["Nombre", "Cedula", "Ciudad", "Telefono", "Fecha", "Estado", "Codigo", "Folio"]
VALORES = ["Carlos Ejemplo Prueba", "1.000.000.000", "Villa Ejemplo", "3000000000",
           "15/03/2026", "ACME-2026-0457", "Servicios generales", "202600000926",
           "Oficina Ejemplar", "En revision"]


def _fuente(tam: int) -> ImageFont.FreeTypeFont:
    for ruta in (r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(ruta).exists():
            return ImageFont.truetype(ruta, tam)
    raise SystemExit("sin fuente TrueType disponible")


def _norm_valor(texto: str) -> str:
    return "".join(c for c in texto.casefold() if c.isalnum())


def _norm_rotulo(texto: str) -> str:
    return "".join(c for c in texto.casefold().rstrip(":") if c.isalnum())


def _tabla(d: ImageDraw.ImageDraw, y: int, con_titulo: bool, con_total: bool) -> int:
    fuente = _fuente(28)
    filas = ([("TABLA DE ITEMS", None, None)] if con_titulo else [])
    filas += [("Item uno", "2", "100"), ("Item dos", "3", "250"), ("Item tres", "1", "75")]
    if con_total:
        filas.append(("TOTAL", None, "425"))
    for r, (a, b, c) in enumerate(filas):
        y0, y1 = y + r * 60, y + (r + 1) * 60
        if con_titulo and r == 0:
            d.rectangle((150, y0, 950, y1), outline=(0, 0, 0), width=2)
            d.text((165, y0 + 12), a, fill=TINTA, font=fuente)
            continue
        for k, txt in enumerate((a, b, c)):
            d.rectangle((150 + k * 267, y0, 150 + (k + 1) * 267, y1), outline=(0, 0, 0), width=2)
            if txt:
                d.text((165 + k * 267, y0 + 12), txt, fill=TINTA, font=fuente)
    return y + len(filas) * 60


def pagina(variante: str, rng: random.Random) -> tuple[Image.Image, list[tuple[str, str]]]:
    """Imagen de la variante y los pares GT (rótulo, valor) dibujados."""
    img = Image.new("RGB", (ANCHO, ALTO), "white")
    d = ImageDraw.Draw(img)
    d.text((560, 70), "SOLICITUD DE SERVICIO", fill=TINTA, font=_fuente(40))
    d.rectangle((1300, 60, 1450, 160), fill=(30, 90, 200))      # logo en color
    base = variante.split("+")[0]
    largos = base in ("largos", "largos_sin", "mayus")
    rotulos = rng.sample(ROTULOS if largos else CORTOS, 4)
    valores = rng.sample(VALORES, 4)
    con_dos_puntos = base not in ("sin_dos_puntos", "largos_sin")
    pares: list[tuple[str, str]] = []
    y = 240
    fuente = _fuente(30)
    for rotulo, valor in zip(rotulos, valores):
        if base == "mayus":
            rotulo = rotulo.upper()
        texto = rotulo + (":" if con_dos_puntos else "")
        if base == "debajo":
            d.text((150, y), texto, fill=TINTA, font=fuente)
            d.text((150, y + 44), valor, fill=TINTA, font=fuente)
            y += 120
        elif base == "inline":
            d.text((150, y), f"{texto} {valor}", fill=TINTA, font=fuente)
            y += 64
        else:
            d.text((150, y), texto, fill=TINTA, font=fuente)
            d.text((600, y), valor, fill=TINTA, font=fuente)
            y += 64
        pares.append((rotulo, valor))
    y += 40
    for linea in ("Por medio del presente documento el solicitante declara que la",
                  "informacion suministrada es veraz y autoriza su verificacion."):
        d.text((150, y), linea, fill=TINTA, font=_fuente(28))
        y += 50
    y += 40
    if "tabla" in variante:
        y = _tabla(d, y, con_titulo="titulo" in variante, con_total="total" in variante)
    d.line((150, y + 60, 520, y + 20), fill=(0, 0, 0), width=3)  # firma
    if "degradada" in variante:
        img = img.filter(ImageFilter.GaussianBlur(1.2)).rotate(1.5, fillcolor="white", expand=True)
        ruido = np.random.default_rng(SEMILLA).normal(0, 12, (img.height, img.width, 3))
        img = Image.fromarray(np.clip(np.asarray(img) + ruido, 0, 255).astype("uint8"))
    return img, pares


VARIANTES = ["cortos", "sin_dos_puntos", "largos", "largos_sin", "mayus", "debajo", "inline",
             "cortos+tabla", "largos_sin+tabla_titulo_total", "largos+degradada",
             "sin_dos_puntos+tabla_titulo_total+degradada"]


def medir(perfil: str) -> dict:
    rng = random.Random(SEMILLA)
    vp = fp = fn = 0
    detalle = []
    with Legere(perfil=perfil) as lg, tempfile.TemporaryDirectory() as tmp:
        for variante in VARIANTES:
            img, gt = pagina(variante, rng)
            ruta = Path(tmp) / "pagina.png"
            img.save(ruta)
            pag = lg.analizar(str(ruta)).paginas[0]
            pred = {(_norm_rotulo(c.etiqueta), _norm_valor(c.valor)) for c in pag.campos}
            ref = {(_norm_rotulo(e), _norm_valor(v)) for e, v in gt}
            a, b, c = len(pred & ref), len(pred - ref), len(ref - pred)
            vp, fp, fn = vp + a, fp + b, fn + c
            detalle.append({"variante": variante, "vp": a, "fp": b, "fn": c,
                            "bloques": [bl.tipo for bl in pag.bloques]})
    precision = vp / (vp + fp) if vp + fp else 1.0
    recall = vp / (vp + fn) if vp + fn else 1.0
    return {"perfil": perfil, "vp": vp, "fp": fp, "fn": fn,
            "precision": round(precision, 3), "recall": round(recall, 3), "detalle": detalle}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--salida")
    args = ap.parse_args()
    r = medir(args.perfil)
    for d in r["detalle"]:
        print(f"{d['variante']:48s} vp={d['vp']} fp={d['fp']} fn={d['fn']}  {d['bloques']}")
    print(f"TOTAL perfil={r['perfil']}: vp={r['vp']} fp={r['fp']} fn={r['fn']} "
          f"P={r['precision']} R={r['recall']}")
    if args.salida:
        Path(args.salida).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
