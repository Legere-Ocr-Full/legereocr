"""Banco SINTETICO de tablas ESCANEADAS con reglas finas (semilla fija) y verdad exacta.

Cada pagina lleva una tabla con reglas grises finas / negras gruesas / discontinuas, celdas combinadas (colspan y rowspan),
celdas con subrayados ("firma ____"), casillas de marcar, lineas de puntos y texto de dos renglones, y se degrada como un
escaner (150/200/300 dpi, desenfoque, ruido, JPEG, giro leve, papel gris). Contenido neutro y sintetico.

Salida en DIR (variable ``LEGERE_REGLAS_DATOS``, fuera del repo): ``reglas_NN.jpg`` + ``verdad.json`` con, por tabla,
n_filas, n_columnas, estilo y celdas ``{fila, col, texto, colspan, rowspan}``.

Uso: LEGERE_REGLAS_DATOS=DIR python benchmark/tablas/generar_reglas.py [--n 48]
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SEMILLA = 2310
ANCHO, ALTO = 1654, 2339
MARGEN_X = 150
_LEXICO = ["alfa", "bravo", "carta", "delta", "eco", "faro", "golfo", "hotel", "india", "julio", "kilo", "lima",
           "metro", "norte", "oscar", "papa", "quebec", "rio", "sierra", "tango", "union", "victor", "zeta"]
_ENC = ["CODIGO", "ITEM", "UNIDAD", "CANTIDAD", "VALOR", "TOTAL", "FECHA", "ESTADO", "GRUPO", "NOMBRE"]


def _fuentes():
    try:
        return (ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 28), ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 30))
    except OSError:
        base = ImageFont.load_default(size=28)
        return base, base


def _segmentos_h(d, x0, x1, y, color, ancho, discont):
    if not discont:
        d.line([(x0, y), (x1, y)], fill=color, width=ancho)
        return
    x = x0
    while x < x1:
        d.line([(x, y), (min(x + 14, x1), y)], fill=color, width=ancho)
        x += 20


def _segmentos_v(d, x, y0, y1, color, ancho, discont):
    if not discont:
        d.line([(x, y0), (x, y1)], fill=color, width=ancho)
        return
    y = y0
    while y < y1:
        d.line([(x, y), (x, min(y + 14, y1))], fill=color, width=ancho)
        y += 20


def _tabla(i: int, az: random.Random) -> tuple[Image.Image, dict]:
    fuente, negrita = _fuentes()
    img = Image.new("RGB", (ANCHO, ALTO), "white")
    d = ImageDraw.Draw(img)
    d.text((MARGEN_X + 300, 110), f"INFORME SINTETICO {i:02d}", fill="black", font=negrita)
    d.text((MARGEN_X, 220), "Relacion de valores generados con semilla fija para la medicion.", fill="black", font=fuente)
    estilo = az.choices(["gris_fina", "negra", "discontinua", "gris_clara"], weights=[4, 1, 2, 2])[0]
    gris = {"gris_fina": az.randint(150, 185), "negra": 20, "discontinua": az.randint(140, 175),
            "gris_clara": az.randint(185, 205)}[estilo]
    ancho_r = 3 if estilo == "negra" else az.choice([1, 1, 2])
    color = (gris, gris, gris)
    n_cols = az.randint(3, 6)
    n_dat = az.randint(4, 12)
    n_filas = n_dat + 1
    pesos = [az.uniform(0.8, 2.2) for _ in range(n_cols)]
    disp = ANCHO - 2 * MARGEN_X
    xs = [MARGEN_X]
    for p in pesos:
        xs.append(xs[-1] + int(disp * p / sum(pesos)))
    y0 = 360 + az.randint(0, 100)
    alto_fila = [72 if az.random() < 0.25 else 56 for _ in range(n_filas)]
    ys = [y0]
    for h in alto_fila:
        ys.append(ys[-1] + h)

    # verdad logica y mapa de celdas combinadas
    dueño = [[None] * n_cols for _ in range(n_filas)]       # (fila, col) ancla
    celdas = []
    enc = az.sample(_ENC, n_cols)
    colspan_enc = az.random() < 0.35 and n_cols >= 3
    rowspan_col0 = az.random() < 0.25 and n_dat >= 4
    for c in range(n_cols):
        if colspan_enc and c == 1:
            celdas.append({"fila": 0, "col": 1, "texto": enc[1], "colspan": 2, "rowspan": 1})
            dueño[0][1] = dueño[0][2] = (0, 1)
        elif colspan_enc and c == 2:
            continue
        else:
            celdas.append({"fila": 0, "col": c, "texto": enc[c], "colspan": 1, "rowspan": 1})
            dueño[0][c] = (0, c)
    tipo_col = [az.choice(["num", "palabra", "monto", "desc", "firma", "casilla", "puntos"]) for _ in range(n_cols)]
    tipo_col[0] = az.choice(["num", "palabra"])
    f = 1
    while f < n_filas:
        for c in range(n_cols):
            if dueño[f][c] is not None:
                continue
            if c == 0 and rowspan_col0 and f in (1, 1 + n_dat // 2) and f + 1 < n_filas:
                celdas.append({"fila": f, "col": 0, "texto": az.choice(_LEXICO).upper(), "colspan": 1, "rowspan": 2})
                dueño[f][0] = dueño[f + 1][0] = (f, 0)
                continue
            t = tipo_col[c]
            if t == "num":
                tx = str(az.randint(1, 9999))
            elif t == "palabra":
                tx = " ".join(az.choice(_LEXICO) for _ in range(az.randint(1, 2)))
            elif t == "monto":
                tx = f"{az.randint(1, 999)}.{az.randint(100, 999)}"
            elif t == "desc":
                tx = " ".join(az.choice(_LEXICO) for _ in range(az.randint(2, 7)))
            elif t == "firma":
                tx = "Firma"
            elif t == "casilla":
                tx = az.choice(_LEXICO)
            else:
                tx = az.choice(_LEXICO)
            celdas.append({"fila": f, "col": c, "texto": tx, "colspan": 1, "rowspan": 1})
            dueño[f][c] = (f, c)
        f += 1

    # sombreado (cebra + cabecera oscura), como en muchos escaneos de revistas e informes
    sombra = az.random() < 0.4
    if sombra:
        tono = az.randint(205, 225)
        for fi in range(n_filas):
            if fi == 0:
                d.rectangle([xs[0], ys[0], xs[-1], ys[1]], fill=(75, 75, 75))
            elif fi % 2 == 0:
                d.rectangle([xs[0], ys[fi], xs[-1], ys[fi + 1]], fill=(tono, tono, tono))
    # reglas: exterior siempre; interior salvo entre dos mitades de la misma celda combinada
    discont = estilo == "discontinua"
    for fi in range(n_filas + 1):
        for ci in range(n_cols):
            if 0 < fi < n_filas and dueño[fi - 1][ci] == dueño[fi][ci]:
                continue
            _segmentos_h(d, xs[ci], xs[ci + 1], ys[fi], color, ancho_r, discont)
    for ci in range(n_cols + 1):
        for fi in range(n_filas):
            if 0 < ci < n_cols and dueño[fi][ci - 1] == dueño[fi][ci]:
                continue
            _segmentos_v(d, xs[ci], ys[fi], ys[fi + 1], color, ancho_r, discont)

    # contenido
    for c in celdas:
        ci, fi = c["col"], c["fila"]
        xa, xb = xs[ci], xs[ci + c["colspan"]]
        ya, yb = ys[fi], ys[fi + c["rowspan"]]
        letra = negrita if fi == 0 else fuente
        tipo = tipo_col[ci] if fi else "x"
        tx = c["texto"]
        maxw = xb - xa - 28 - (34 if (tipo == "casilla" and fi) else 0)
        maxl = 2 if (fi and (yb - ya) >= 70) else 1
        lineas, actual = [], ""
        for pal in tx.split():
            prueba = (actual + " " + pal).strip()
            if d.textlength(prueba, font=letra) <= maxw:
                actual = prueba
            elif actual and len(lineas) + 1 < maxl:
                lineas.append(actual)
                actual = pal if d.textlength(pal, font=letra) <= maxw else ""
            else:
                break
        if actual:
            lineas.append(actual)
        if not lineas:
            lineas = [tx.split()[0][:4]]
        c["texto"] = " ".join(lineas)
        xt = xa + 12
        if fi == 0 and c["colspan"] > 1:
            xt = (xa + xb) // 2 - 50
        if tipo == "casilla" and fi:
            d.rectangle([xa + 12, ya + 14, xa + 34, ya + 36], outline=(60, 60, 60), width=2)
            xt = xa + 46
        yt = ya + 10 if len(lineas) == 1 else ya + 6
        for k, ln in enumerate(lineas):
            d.text((xt, yt + k * 34), ln, fill="white" if (sombra and fi == 0) else "black", font=letra)
        if fi and tipo == "firma" and len(lineas) == 1 and d.textlength(lineas[0], font=letra) < (xb - xa) - 80:
            d.line([(min(xa + 90, xb - 60), yb - 18), (xb - 14, yb - 18)], fill=(40, 40, 40), width=2)      # subrayado
        if fi and tipo == "puntos":
            ancho_tx = d.textlength(tx, font=letra)
            n_p = int((xb - 14 - xt - ancho_tx - 8) // d.textlength(".", font=fuente))
            d.text((xt + ancho_tx + 8, yb - 28), "." * max(0, min(20, n_p)), fill="black", font=fuente)
    d.text((MARGEN_X, ys[-1] + 70), "Texto de cierre posterior a la tabla del documento.", fill="black", font=fuente)
    verdad = {"estilo": estilo, "gris": gris, "ancho_regla": ancho_r, "n_filas": n_filas, "n_columnas": n_cols, "sombra": sombra,
              "celdas": celdas, "region_aprox": [xs[0], ys[0], xs[-1], ys[-1]]}
    return img, verdad


def _escanear(img: Image.Image, az: random.Random, rng: np.random.RandomState) -> tuple[np.ndarray, dict]:
    a = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    dpi = az.choice([150, 200, 200, 300])
    esc = dpi / 200.0
    if esc != 1.0:
        a = cv2.resize(a, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA if esc < 1 else cv2.INTER_CUBIC)
    giro = az.uniform(-0.8, 0.8)
    h, w = a.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), giro, 1.0)
    a = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    sigma = az.uniform(0.5, 1.1)
    a = cv2.GaussianBlur(a, (0, 0), sigma)
    papel = az.randint(228, 248)
    a = (a.astype(np.float32) * (papel / 255.0) + rng.normal(0, 3.5, a.shape)).clip(0, 255).astype(np.uint8)
    q = az.randint(50, 85)
    ok, enc = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])
    return enc, {"dpi": dpi, "giro": round(giro, 2), "blur": round(sigma, 2), "jpeg": q, "papel": papel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--semilla", type=int, default=SEMILLA)
    a = ap.parse_args()
    carpeta = Path(os.environ["LEGERE_REGLAS_DATOS"])
    carpeta.mkdir(parents=True, exist_ok=True)
    az = random.Random(a.semilla)
    rng = np.random.RandomState(a.semilla)
    lista = []
    for i in range(1, a.n + 1):
        img, verdad = _tabla(i, az)
        enc, scan = _escanear(img, az, rng)
        nombre = f"reglas_{i:02d}.jpg"
        (carpeta / nombre).write_bytes(enc.tobytes())
        verdad.update(archivo=nombre, escaneo=scan)
        lista.append(verdad)
    (carpeta / "verdad.json").write_text(json.dumps({"semilla": a.semilla, "tablas": lista}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(len(lista), "paginas en", carpeta.name)


if __name__ == "__main__":
    main()
