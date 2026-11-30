"""Generador sintético de páginas con tabla y ground truth exacto (semilla fija).

12 tablas (semilla 42), TODAS con valores conocidos al píxel: 2 réplicas × 3
tamaños (chica/mediana/grande) × 2 estilos (con_borde/sin_borde); una réplica
grande de cada estilo lleva además una celda de encabezado FUSIONADA
(``colspan=2``) — el caso difícil se mide aparte, no se esconde en la media.

El contenido es genérico (léxico neutro + números): el benchmark no asume
dominio. Salidas en ``benchmark/tablas/datos/``:

* ``tabla_NN.png`` — página A4 a ~200 dpi con título, párrafo, la tabla y pie.
* ``verdad.json`` — por tabla: estilo, tamaño, fusionada, n_filas/n_columnas,
  encabezados y celdas ``[fila, col, texto, colspan]`` (posición LÓGICA).

Uso: ``.venv\\Scripts\\python.exe benchmark\\tablas\\generar.py``
"""

from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SEMILLA = 42
CARPETA = Path(__file__).resolve().parent / "datos"
ANCHO, ALTO = 1654, 2339          # A4 a ~200 dpi
MARGEN_X = 160

_LEXICO = ["alfa", "bravo", "carta", "delta", "eco", "faro", "golfo", "hotel",
           "india", "julio", "kilo", "lima", "metro", "norte", "oscar", "papa",
           "quebec", "rio", "sierra", "tango", "union", "victor", "yanqui", "zeta"]
_ENCABEZADOS = ["CODIGO", "CONCEPTO", "UNIDAD", "CANTIDAD", "VALOR", "TOTAL",
                "FECHA", "ESTADO", "REF", "GRUPO"]

# (nombre, filas de datos, columnas)
_TAMANOS = {"chica": (3, 3), "mediana": (6, 4), "grande": (10, 5)}


def _fuentes():
    try:
        return (ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 30),
                ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 38))
    except OSError:                            # CI sin fuentes de Windows
        base = ImageFont.load_default(size=30)
        return base, base


def _valor(azar: random.Random, columna: int) -> str:
    """Valor sintético: palabras, enteros o montos según la columna."""
    tipo = columna % 3
    if tipo == 0:
        return str(azar.randint(1, 9999))
    if tipo == 1:
        n = azar.randint(1, 2)
        return " ".join(azar.choice(_LEXICO) for _ in range(n))
    return f"{azar.randint(1, 999)}.{azar.randint(100, 999)}"


def _generar_tabla(indice: int, azar: random.Random, tamano: str,
                   con_borde: bool, fusionada: bool) -> dict:
    filas_datos, n_cols = _TAMANOS[tamano]
    fuente, negrita = _fuentes()
    img = Image.new("RGB", (ANCHO, ALTO), "white")
    dibujo = ImageDraw.Draw(img)

    dibujo.text((MARGEN_X + 350, 110), f"DOCUMENTO DE PRUEBA {indice:02d}",
                fill="black", font=negrita)
    parrafo = ("Las cifras siguientes corresponden a valores sinteticos "
               "generados con semilla fija para la medicion del modulo de "
               "tablas; el detalle se relaciona a continuacion del texto.")
    for i, linea in enumerate(textwrap.wrap(parrafo, width=74)):
        dibujo.text((MARGEN_X, 270 + i * 50), linea, fill="black", font=fuente)

    # Geometría de la tabla: anchos de columna aleatorios pero acotados.
    y_tabla = 520 + azar.randint(0, 120)
    alto_fila = 64
    disponibles = ANCHO - 2 * MARGEN_X
    pesos = [azar.uniform(0.8, 2.2) for _ in range(n_cols)]
    suma = sum(pesos)
    anchos_col = [int(disponibles * p / suma) for p in pesos]
    xs = [MARGEN_X]
    for a in anchos_col:
        xs.append(xs[-1] + a)
    n_filas = filas_datos + 1                       # + encabezado
    ys = [y_tabla + i * alto_fila for i in range(n_filas + 1)]

    encabezados = azar.sample(_ENCABEZADOS, n_cols)
    celdas: list[dict] = []                          # verdad lógica
    # Encabezado (fila 0); con fusión, las columnas 1-2 comparten encabezado.
    col = 0
    while col < n_cols:
        if fusionada and col == 1:
            celdas.append({"fila": 0, "col": 1, "texto": encabezados[1],
                           "colspan": 2})
            col += 2
            continue
        celdas.append({"fila": 0, "col": col, "texto": encabezados[col],
                       "colspan": 1})
        col += 1
    for f in range(1, n_filas):
        for c in range(n_cols):
            celdas.append({"fila": f, "col": c, "texto": _valor(azar, c),
                           "colspan": 1})

    # Dibujo: bordes (o solo el contraste de encabezado en las sin borde).
    if con_borde:
        for x in xs:
            dibujo.line([(x, ys[0]), (x, ys[-1])], fill="black", width=3)
        for y in ys:
            dibujo.line([(xs[0], y), (xs[-1], y)], fill="black", width=3)
        if fusionada:                       # borrar el separador interno fusionado
            dibujo.line([(xs[2], ys[0] + 2), (xs[2], ys[1] - 2)],
                        fill="white", width=5)
    else:
        # Solo una regla bajo el encabezado (estilo informe sin rejilla).
        dibujo.line([(xs[0], ys[1]), (xs[-1], ys[1])], fill="black", width=3)

    for celda in celdas:
        x = xs[celda["col"]] + 14
        if celda["colspan"] > 1 and fusionada and celda["fila"] == 0:
            # centrado aproximado del encabezado fusionado
            x = (xs[celda["col"]] + xs[celda["col"] + celda["colspan"]]) // 2 - 60
        y = ys[celda["fila"]] + 14
        letra = negrita if celda["fila"] == 0 else fuente
        dibujo.text((x, y), celda["texto"], fill="black",
                    font=fuente if celda["fila"] else letra)

    dibujo.text((MARGEN_X, ys[-1] + 80),
                "Texto de cierre posterior a la tabla del documento.",
                fill="black", font=fuente)

    nombre = f"tabla_{indice:02d}.png"
    img.save(CARPETA / nombre)
    return {
        "archivo": nombre,
        "estilo": "con_borde" if con_borde else "sin_borde",
        "tamano": tamano,
        "fusionada": fusionada,
        "n_filas": n_filas,
        "n_columnas": n_cols,
        "encabezados": encabezados,
        "celdas": celdas,
        "region_aprox": [xs[0], ys[0], xs[-1], ys[-1]],
    }


def generar() -> Path:
    CARPETA.mkdir(parents=True, exist_ok=True)
    azar = random.Random(SEMILLA)
    verdad = []
    indice = 1
    for con_borde in (True, False):
        for tamano in ("chica", "mediana", "grande"):
            for replica in range(2):
                # La 2.ª réplica grande de cada estilo lleva la celda fusionada.
                fusionada = tamano == "grande" and replica == 1
                verdad.append(_generar_tabla(indice, azar, tamano,
                                             con_borde, fusionada))
                indice += 1
    salida = CARPETA / "verdad.json"
    salida.write_text(json.dumps({"semilla": SEMILLA, "tablas": verdad},
                                 ensure_ascii=False, indent=1) + "\n",
                      encoding="utf-8", newline="\n")
    print(f"{indice - 1} tablas generadas en {CARPETA}")
    return salida


if __name__ == "__main__":
    generar()
