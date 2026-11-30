"""Formularios sintéticos con título de tabla y bloque etiqueta/valor (brechas C05 y T06).

Cada PDF (imagen, 1 página): título, ``n_pares`` pares etiqueta/valor, párrafo, tabla rulada con fila de
título combinada («PRESUPUESTO» u otro) y fila TOTAL. Contrato sintético SIEMPRE 202600000926.

Uso: ``python benchmark/tablas/generar_formularios.py CARPETA [N]`` (N = 10 por defecto).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TITULOS = ["PRESUPUESTO", "CUADRO DE COSTOS", "RESUMEN DE COMPRAS", "INVENTARIO", "LISTA DE PRECIOS",
           "CRONOGRAMA DE PAGOS", "ITEMS CONTRATADOS", "DETALLE DE GASTOS", "OFERTA ECONOMICA", "BALANCE"]
ETIQUETAS = ["Contrato", "Fecha", "Objeto", "Ciudad", "Estado", "Area"]
ARTICULOS = ["Resmas", "Toner", "Carpetas", "Lapices", "Sillas", "Mesas", "Tintas", "Cables"]


def _fuente(tam: int):
    for nombre in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def generar_uno(ruta: Path, indice: int, n_pares: int = 5) -> None:
    azar = random.Random(indice)
    img = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(img)
    grande, normal = _fuente(40), _fuente(28)
    d.text((100, 90), "FORMULARIO DE SOLICITUD", font=grande, fill="black")
    y = 190
    valores = ["202600000926", f"{azar.randint(1, 28):02d}/10/2026", "Compra de papeleria", "Bogota",
               "Vigente", "Compras"]
    for i in range(n_pares):
        d.text((100, y), f"{ETIQUETAS[i]}:", font=normal, fill="black")
        d.text((330, y), valores[i], font=normal, fill="black")
        y += 48
    y += 20
    d.text((100, y), "Se solicita la adquisicion de los siguientes articulos para la oficina.",
           font=normal, fill="black")
    y += 90
    x0, x1 = 100, 1140
    cols = [x0, 280, 700, 920, x1]
    filas = [["Item", "Articulo", "Cantidad", "Valor"]]
    for k in range(4):
        filas.append([str(k + 1), azar.choice(ARTICULOS), str(azar.randint(2, 90)),
                      f"{azar.randint(10, 900) * 1000:,}".replace(",", ".")])
    filas.append(["", "TOTAL", "", f"{azar.randint(1000, 4000) * 1000:,}".replace(",", ".")])
    alto = 60
    d.rectangle((x0, y, x1, y + alto), outline="black", width=3)
    ancho_t = d.textlength(TITULOS[indice % len(TITULOS)], font=normal)
    d.text(((x0 + x1 - ancho_t) / 2, y + 14), TITULOS[indice % len(TITULOS)], font=normal, fill="black")
    y += alto
    for fila in filas:
        d.line((x0, y, x1, y), fill="black", width=3)
        for c, texto in enumerate(fila):
            d.text((cols[c] + 12, y + 14), texto, font=normal, fill="black")
        y += alto
    d.line((x0, y, x1, y), fill="black", width=3)
    for cx in cols:
        d.line((cx, y - alto * len(filas), cx, y), fill="black", width=3)
    d.line((x0, y - alto * len(filas) - alto, x0, y - alto * len(filas)), fill="black", width=3)
    d.line((x1, y - alto * len(filas) - alto, x1, y - alto * len(filas)), fill="black", width=3)
    img.save(ruta, "PDF", resolution=150)


def main() -> None:
    carpeta = Path(sys.argv[1])
    carpeta.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    for i in range(n):
        generar_uno(carpeta / f"form_{i:02d}.pdf", i, n_pares=(5, 4, 5, 0, 3)[i % 5])
    print(f"ok {n}")


if __name__ == "__main__":
    main()
