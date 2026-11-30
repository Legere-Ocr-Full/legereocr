"""Banco AJENO de casillas (semillas 60000+, 20-oct-2026): generador nuevo, distinto del de `sintetico.py` (con el que
se afino `casillas.py`) y de los de verificacion. Todo sintetico (PIL + fuentes del sistema), sin datos reales.

Casillas de formulario (cuadro, circulo, corchetes «[ ]», parentesis «( )», subrayado, celda de tabla), marcas
(X trazo/glifo, visto trazo/glifo, relleno, garabato, circulo alrededor, tachon, punto, raya), tamanos 8-30 px, pegadas
al texto, escaneo degradado (blur, ruido, JPEG, luz despareja, tinta tenue), inclinacion. Paginas SIN casillas con
distractores (letras O, vinetas, listas «(a)», «[1]», celdas, lineas para firmar).

  ajeno.py gen     --salida DIR [--por 8]            PNG + verdad.json
  ajeno.py grabar  --datos DIR --pkl PKL             corre el OCR UNA vez y guarda (imagen corregida, lineas)
  ajeno.py evaluar --pkl PKL [--salida J]            puntua `detectar_casillas` (de la raiz donde se invoque)
  ajeno.py comparar A.json B.json                    delta pareado por casilla con IC95

Cada casilla de verdad: caja, estado (vacia|marcada|tachada), kind, marca, lado, pegada, familia.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = 3                                                    # supermuestreo
FUENTES = ["arial.ttf", "times.ttf", "verdana.ttf", "tahoma.ttf", "cambria.ttc", "trebuc.ttf", "cour.ttf",
           "calibri.ttf", "georgia.ttf", "segoeui.ttf", "Candara.ttf", "corbel.ttf", "consola.ttf", "pala.ttf"]
ETQ = ["Si", "No", "Aprobado", "Rechazado", "Persona natural", "Persona juridica", "Pendiente", "Entregado", "Urgente",
       "Normal", "Aplica", "No aplica", "Recibido", "Conforme", "Inconforme", "Otro", "Masculino", "Femenino",
       "Propietario", "Arrendatario", "Cumple", "No cumple", "Vigente", "Vencido"]
PREG = ["Acepta los terminos", "Es residente en el pais", "Tiene hijos a cargo", "Requiere factura electronica",
        "Autoriza el tratamiento de datos", "Cuenta con seguro vigente", "Presenta anexos", "Declara renta",
        "Posee vehiculo", "Solicita copia", "Firma el acta", "Adjunta soportes"]
PROSA = ["el contratista se obliga a entregar", "la entidad podra requerir", "segun lo dispuesto en el articulo",
         "para efectos de la presente solicitud", "dentro del plazo establecido por", "con el fin de verificar",
         "las partes manifiestan que conocen", "se anexa la documentacion requerida"]
KINDS = ["cuadro", "circulo", "corchetes", "parentesis", "subrayado"]
MARCAS = ["vacia", "x_trazo", "x_glifo", "visto_trazo", "visto_glifo", "relleno", "garabato", "circulo_alrededor",
          "tachon", "punto", "raya"]
PESO_MARCA = [0.42, 0.12, 0.06, 0.08, 0.05, 0.07, 0.05, 0.04, 0.04, 0.03, 0.04]


def _f(n, t):
    """Fuente de ``t`` px FINALES (el lienzo esta supermuestreado: el tamano real es t * S)."""
    return ImageFont.truetype(f"C:/Windows/Fonts/{n}", max(6, int(round(t * S))))


def _sym(t):
    return ImageFont.truetype("C:/Windows/Fonts/seguisym.ttf", max(6, int(round(t * S))))


class Lienzo:
    """Dibuja en coordenadas de px FINALES sobre un lienzo supermuestreado."""

    def __init__(self, w, h, papel):
        self.img = Image.new("L", (w * S, h * S), papel)
        self.d = ImageDraw.Draw(self.img)

    def rect(self, x0, y0, x1, y1, tinta, w, r=0.0, relleno=False):
        c = [x0 * S, y0 * S, x1 * S, y1 * S]
        if relleno:
            self.d.rectangle(c, fill=tinta)
        elif r > 0:
            self.d.rounded_rectangle(c, radius=r * S, outline=tinta, width=max(1, int(round(w * S))))
        else:
            self.d.rectangle(c, outline=tinta, width=max(1, int(round(w * S))))

    def elipse(self, x0, y0, x1, y1, tinta, w, relleno=False):
        c = [x0 * S, y0 * S, x1 * S, y1 * S]
        if relleno:
            self.d.ellipse(c, fill=tinta)
        else:
            self.d.ellipse(c, outline=tinta, width=max(1, int(round(w * S))))

    def linea(self, pts, tinta, w):
        self.d.line([(x * S, y * S) for x, y in pts], fill=tinta, width=max(1, int(round(w * S))), joint="curve")

    def texto(self, x, y, s, fuente, tinta, anchor="lm"):
        self.d.text((x * S, y * S), s, font=fuente, fill=tinta, anchor=anchor)

    def largo(self, s, fuente):
        return self.d.textlength(s, font=fuente) / S

    def tinta_bbox(self, x, y, s, fuente, anchor):
        b = self.d.textbbox((x * S, y * S), s, font=fuente, anchor=anchor)
        return [v / S for v in b]

    def final(self):
        w, h = self.img.size
        return np.array(self.img.resize((w // S, h // S), Image.LANCZOS))


def _marca(L, rng, marca, x, y, a, tinta, gr):
    """Dibuja la marca en el cuadro interior [x, y, x+a, y+a]; devuelve el estado de verdad."""
    j = lambda v=1.0: rng.uniform(-v, v) * max(0.4, a * 0.05)    # noqa: E731
    pad = a * rng.uniform(0.1, 0.3)
    p0, p1, q0, q1 = x + pad, x + a - pad, y + pad, y + a - pad
    gm = max(1.0, gr * rng.uniform(0.8, 1.8))
    ov = a * rng.uniform(0.0, 0.25) if rng.random() < 0.4 else 0.0     # la marca se pasa del borde
    if marca == "vacia":
        return "vacia"
    if marca == "x_trazo":
        L.linea([(p0 - ov + j(), q0 - ov + j()), (p1 + ov + j(), q1 + ov + j())], tinta, gm)
        if rng.random() < 0.85:
            L.linea([(p1 + ov + j(), q0 - ov + j()), (p0 - ov + j(), q1 + ov + j())], tinta, gm)
        return "marcada"
    if marca in ("x_glifo", "visto_glifo"):
        ch = rng.choice("xX") if marca == "x_glifo" else rng.choice(["\u2713", "\u2714", "\u221a"])
        fn = _sym(a * rng.uniform(0.85, 1.25)) if marca == "visto_glifo" else _f(rng.choice(FUENTES), a * rng.uniform(0.9, 1.3))
        L.texto(x + a / 2, y + a / 2, ch, fn, tinta, "mm")
        return "marcada"
    if marca == "visto_trazo":
        m = (p0 + (p1 - p0) * 0.38, q1 + ov * 0.5)
        L.linea([(p0 - ov * 0.3, q0 + (q1 - q0) * 0.55 + j()), (m[0] + j(), m[1] + j()),
                 (p1 + ov + a * 0.1, q0 - ov - a * 0.1 + j())], tinta, gm)
        return "marcada"
    if marca == "relleno":
        if rng.random() < 0.5:
            L.rect(p0 - gr * 0.5, q0 - gr * 0.5, p1 + gr * 0.5, q1 + gr * 0.5, tinta, gr, relleno=True)
        else:
            L.elipse(p0, q0, p1, q1, tinta, gr, relleno=True)
        return "marcada"
    if marca == "garabato":
        n = rng.randint(4, 8)
        pts = [(x + a * (0.1 + 0.8 * (i % 2)) + j(3), y + a * (0.1 + 0.8 * i / n) + j(3)) for i in range(n + 1)]
        L.linea(pts, tinta, gm)
        return "marcada"
    if marca == "circulo_alrededor":
        e = a * rng.uniform(0.18, 0.4)
        L.elipse(x - e, y - e, x + a + e, y + a + e, tinta, gm)
        return "marcada"
    if marca == "tachon":
        for k in range(rng.randint(3, 4)):
            yy = q0 + (q1 - q0) * k / 3
            L.linea([(p0 - a * .25, yy + j()), (p1 + a * .25, yy + j())], tinta, gm)
        return "tachada"
    if marca == "punto":
        r = a * rng.uniform(0.12, 0.22)
        L.elipse(x + a / 2 - r, y + a / 2 - r, x + a / 2 + r, y + a / 2 + r, tinta, gr, relleno=True)
        return "marcada"
    if marca == "raya":
        L.linea([(p0 - ov, q1 + ov), (p1 + ov, q0 - ov)], tinta, gm)
        return "marcada"
    return "vacia"


def casilla(L, rng, x, ymid, lado, kind, marca, tinta, gr, fuente_br):
    """Dibuja una casilla con su borde izquierdo en ``x`` y centro vertical ``ymid``. Devuelve (verdad, ancho)."""
    y = ymid - lado / 2
    if marca == "circulo_alrededor" and kind in ("subrayado",):
        marca = "x_trazo"
    if kind == "cuadro":
        L.rect(x, y, x + lado, y + lado, tinta, gr, r=lado * 0.15 if rng.random() < 0.25 else 0.0)
        est = _marca(L, rng, marca, x, y, lado, tinta, gr)
        caja, ancho = [x, y, x + lado, y + lado], lado
    elif kind == "circulo":
        L.elipse(x, y, x + lado, y + lado, tinta, gr)
        est = _marca(L, rng, marca, x, y, lado, tinta, gr)
        caja, ancho = [x, y, x + lado, y + lado], lado
    elif kind in ("corchetes", "parentesis"):
        ab, ce = ("[", "]") if kind == "corchetes" else ("(", ")")
        fn = _f(fuente_br, lado * 1.25)
        sep = lado * rng.uniform(0.7, 1.1)
        b1 = L.tinta_bbox(x, ymid, ab, fn, "lm")
        L.texto(x, ymid, ab, fn, tinta, "lm")
        xi = x + (b1[2] - b1[0]) + sep * 0.0
        inner = lado * 0.8
        xc = b1[2] + sep
        b2 = L.tinta_bbox(xc, ymid, ce, fn, "lm")
        L.texto(xc, ymid, ce, fn, tinta, "lm")
        est = _marca(L, rng, marca, b1[2] + (sep - inner) / 2 if sep > inner else b1[2], ymid - inner / 2, min(inner, sep),
                     tinta, gr) if marca != "circulo_alrededor" else _marca(L, rng, "x_trazo", b1[2], ymid - inner / 2,
                                                                          min(inner, sep), tinta, gr)
        caja = [b1[0], min(b1[1], b2[1]), b2[2], max(b1[3], b2[3])]
        ancho = b2[2] - x
    else:                                                # subrayado: raya con la marca encima
        w = lado * 1.6
        L.linea([(x, ymid + lado / 2), (x + w, ymid + lado / 2)], tinta, gr)
        mm = marca if marca not in ("tachon", "circulo_alrededor", "relleno") else "x_trazo"
        est = _marca(L, rng, mm, x + (w - lado) / 2, y - lado * 0.1, lado, tinta, gr)
        caja, ancho = [x, y, x + w, y + lado], w
    return caja, est, ancho


def _lado(rng, ftam):
    """Lado de la casilla en px: ligado al cuerpo del texto (una casilla de formulario rara vez es mucho menor
    que la x del texto vecino), dentro de 8-30 px."""
    return float(min(30.0, max(8.0, ftam * rng.uniform(0.55, 1.35))))


def _tinta(rng, tenue):
    return rng.randint(0, 50) if not tenue else rng.randint(120, 170)


def _fila(L, rng, y, familia, pag, vd, tenue, kind_pag, fuente, ftam, ymax):
    """Una fila de la pagina; agrega casillas a ``vd``. Devuelve el alto usado."""
    lado = _lado(rng, ftam)
    gr = max(0.8, rng.choice([1, 1, 1.5, 2, 2.5]) * (0.7 if tenue else 1) * (lado / 20 + 0.5))
    gr = min(gr, lado * 0.14)
    tinta = _tinta(rng, tenue)
    tt = rng.randint(0, 45)
    fn = _f(fuente, ftam)
    fuente_br = rng.choice(["cour.ttf", "consola.ttf", "arial.ttf", "times.ttf"])
    x = pag["margen"] + rng.uniform(0, 60)
    ymid = y + max(lado, ftam) * 0.75

    def kind():
        return kind_pag if rng.random() < 0.75 else rng.choices(KINDS, [.4, .15, .15, .1, .08])[0]

    def una(xx, pegada_gap, kn=None):
        kn = kn or kind()
        marca = rng.choices(MARCAS, PESO_MARCA)[0]
        yc = ymid + rng.uniform(-1.5, 1.5)
        caja, est, anc = casilla(L, rng, xx, yc, lado, kn, marca, tinta, gr, fuente_br)
        vd.append({"caja": [round(float(v), 2) for v in caja], "estado": est, "kind": kn, "marca": marca,
                   "lado": round(float(lado), 1), "pegada": int(pegada_gap < 5), "familia": familia,
                   "forma": "redonda" if kn == "circulo" else "cuadrada"})
        return anc

    if familia == "formulario":
        et = rng.choice(PREG) + ":"
        L.texto(x, ymid, et, fn, tt)
        x += L.largo(et, fn) + rng.uniform(30, 90)
        for _ in range(rng.randint(1, 3)):
            g = rng.uniform(8, 22)
            if rng.random() < 0.5:
                anc = una(x, g)
                t = rng.choice(ETQ)
                L.texto(x + anc + g, ymid, t, fn, tt)
                x += anc + g + L.largo(t, fn) + rng.uniform(40, 90)
            else:
                t = rng.choice(ETQ)
                L.texto(x, ymid, t, fn, tt)
                x += L.largo(t, fn) + g
                anc = una(x, g)
                x += anc + rng.uniform(40, 90)
    elif familia == "lista":
        g = rng.uniform(2, 9)
        anc = una(x, g)
        L.texto(x + anc + g, ymid, rng.choice(PREG) + " " + rng.choice(PROSA), fn, tt)
    elif familia == "pegada":
        t = rng.choice(ETQ)
        g1, g2 = rng.uniform(0.8, 3.5), rng.uniform(0.8, 3.5)
        L.texto(x, ymid, t, fn, tt)
        x += L.largo(t, fn) + g1
        for _ in range(rng.randint(1, 3)):
            anc = una(x, min(g1, g2))
            x += anc + g2
            t = rng.choice(ETQ)
            L.texto(x, ymid, t, fn, tt)
            x += L.largo(t, fn) + g1
    elif familia == "inline":
        for _ in range(rng.randint(1, 3)):
            t = rng.choice(PROSA) + " " + rng.choice(ETQ)
            L.texto(x, ymid, t, fn, tt)
            x += L.largo(t, fn) + rng.uniform(6, 14)
            anc = una(x, 10)
            x += anc + rng.uniform(6, 14)
            if x > pag["w"] - 300:
                break
        L.texto(x, ymid, rng.choice(PROSA), fn, tt)
    return max(lado, ftam) * rng.uniform(1.5, 2.3) + 6


def _pagina_filas(L, rng, familia, tenue, w, h, esc, vd):
    pag = {"margen": int(rng.uniform(60, 160)), "w": w}
    fuente = rng.choice(FUENTES)
    ftam = rng.uniform(16, 32) * esc ** 0.5
    kind_pag = rng.choices(KINDS, [.5, .2, .12, .1, .08])[0]
    L.texto(pag["margen"], 70, "FORMULARIO " + str(rng.randint(100, 999)), _f(fuente, ftam * 1.3), 0)
    y = 130
    while y < h - 140:
        y += _fila(L, rng, y, familia, pag, vd, tenue, kind_pag, fuente, ftam, h)


def _tabla(L, rng, tenue, w, h, esc, vd, celdas):
    fuente = rng.choice(FUENTES)
    ftam = rng.uniform(16, 26)
    tinta_t = rng.randint(0, 40)
    filas = rng.randint(8, 16)
    cw = [int(w * 0.46), int(w * 0.18), int(w * 0.18)]
    x0, y0 = int(rng.uniform(60, 120)), 140
    rh = int(min((h - 260) / filas, rng.uniform(52, 100)))
    fn = _f(fuente, ftam)
    gl = rng.choice([1, 1.5, 2])
    xs = [x0]
    for c in cw:
        xs.append(xs[-1] + c)
    for r in range(filas + 1):
        L.linea([(x0, y0 + r * rh), (xs[-1], y0 + r * rh)], 70, gl)
    for xx in xs:
        L.linea([(xx, y0), (xx, y0 + filas * rh)], 70, gl)
    kind = rng.choices(KINDS[:4], [.6, .15, .15, .1])[0]
    fuente_br = rng.choice(["cour.ttf", "consola.ttf", "arial.ttf"])
    for r in range(filas):
        L.texto(xs[0] + 12, y0 + r * rh + rh / 2, f"Requisito {r + 1} " + rng.choice(ETQ), fn, tinta_t)
        for c in (1, 2):
            if not celdas and rng.random() > 0.8:
                continue
            tinta = _tinta(rng, tenue)
            gr = max(0.8, rng.choice([1, 1.5, 2]) * (0.7 if tenue else 1))
            marca = rng.choices(MARCAS, PESO_MARCA)[0]
            if celdas:                                       # la celda ES la casilla
                a = min(rh - gl * 2, cw[c] - gl * 2)
                est = _marca(L, rng, marca if marca != "circulo_alrededor" else "x_trazo",
                             xs[c] + (cw[c] - a) / 2, y0 + r * rh + (rh - a) / 2, a, tinta, gr)
                caja = [xs[c], y0 + r * rh, xs[c + 1], y0 + (r + 1) * rh]
                vd.append({"caja": [float(v) for v in caja], "estado": est, "kind": "celda", "marca": marca,
                           "lado": float(rh), "pegada": 0, "familia": "celdas", "forma": "cuadrada"})
            else:
                lado = float(min(30.0, max(8.0, rh * rng.uniform(0.25, 0.5))))
                cx = xs[c] + (cw[c] - lado) / 2
                caja, est, _ = casilla(L, rng, cx, y0 + r * rh + rh / 2, lado, kind, marca, tinta, gr, fuente_br)
                vd.append({"caja": [round(float(v), 2) for v in caja], "estado": est, "kind": kind, "marca": marca,
                           "lado": round(lado, 1), "pegada": 0, "familia": "tabla",
                           "forma": "redonda" if kind == "circulo" else "cuadrada"})


def _texto_negativo(L, rng, w, h, esc):
    fuente = rng.choice(FUENTES)
    pal = ["Oficio", "OO", "Q4", "0", "O", "o", "D", "Q", "(O)", "(a)", "(b)", "[1]", "[2]", "O.K.", "XL", "No.", "TOTAL",
           "000", "1.0", "a)", "b)", "(1)", "10", "OXXO", "\u2022", "-", "\u2013", "Dato", "valor", "mesa"]
    ftam = rng.uniform(18, 30)
    y = 90
    tipo = rng.choice(["prosa", "tabla", "firmas", "viñetas"])
    if tipo == "tabla":
        filas, cols = rng.randint(10, 20), rng.randint(3, 5)
        cw = (w - 200) // cols
        rh = int(ftam * 2.2)
        for r in range(filas + 1):
            L.linea([(100, y + r * rh), (100 + cols * cw, y + r * rh)], 60, 1.5)
        for c in range(cols + 1):
            L.linea([(100 + c * cw, y), (100 + c * cw, y + filas * rh)], 60, 1.5)
        for r in range(filas):
            for c in range(cols):
                if rng.random() < 0.7:
                    L.texto(100 + c * cw + 10, y + r * rh + rh / 2, rng.choice(pal) + " " + str(rng.randint(0, 9999)),
                            _f(fuente, ftam), 10)
        return
    while y < h - 100:
        fn = _f(fuente, ftam)
        if tipo == "firmas":
            L.texto(100, y, rng.choice(ETQ) + ":", fn, 10)
            L.linea([(420, y + ftam * .6), (420 + rng.uniform(300, 600), y + ftam * .6)], 20, 1.5)
        elif tipo == "viñetas":
            L.texto(110, y, rng.choice(["\u2022", "-", "\u2013", "(a)", "1.", "[1]", "o"]), fn, 10)
            L.texto(180, y, " ".join(rng.choice(pal + PROSA) for _ in range(rng.randint(2, 6))), fn, 10)
        else:
            L.texto(100, y, " ".join(rng.choice(pal + PROSA) for _ in range(rng.randint(5, 12))), fn, 10)
        y += ftam * rng.uniform(1.5, 2.1)


def _rotar(img, g):
    if abs(g) < 1e-7:
        return img, None
    alto, ancho = img.shape[:2]
    c = (ancho / 2.0, alto / 2.0)
    M = cv2.getRotationMatrix2D(c, g, 1.0)
    cos, sen = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(math.ceil(alto * sen + ancho * cos)), int(math.ceil(alto * cos + ancho * sen))
    M[0, 2] += nw / 2.0 - c[0]
    M[1, 2] += nh / 2.0 - c[1]
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=255), M


def degradar(im, rng, sem, cond):
    if cond == "limpia":
        return im
    ns = np.random.RandomState(sem)
    if cond == "media":
        sig, ruido, q = rng.uniform(0.5, 0.9), 5, rng.randint(65, 85)
    else:                                                  # fuerte
        sig, ruido, q = rng.uniform(0.9, 1.3), 10, rng.randint(35, 55)
    im = cv2.GaussianBlur(im, (0, 0), sig)
    f = im.astype(np.float32)
    h, w = f.shape
    if cond == "fuerte":                                   # luz despareja + tinta que se pierde
        gx = np.linspace(rng.uniform(.82, 1.0), rng.uniform(.82, 1.0), w)[None, :]
        gy = np.linspace(rng.uniform(.88, 1.0), rng.uniform(.88, 1.0), h)[:, None]
        f = f * gx * gy
        f = 255 - (255 - f) * rng.uniform(0.85, 1.0)
    f = f + ns.normal(0, ruido, f.shape)
    im = np.clip(f, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 0)


FAMILIAS = ["formulario", "lista", "pegada", "inline", "tabla", "celdas"]
CONDS = ["limpia", "media", "fuerte", "inclinada"]


def pagina(sem, familia, cond):
    rng = random.Random(sem)
    dpi = rng.choice([150, 150, 200])
    esc = dpi / 150
    w, h = int(8.27 * dpi), int(11.69 * dpi)
    papel = rng.choice([255, 252, 246, 240])
    L = Lienzo(w, h, papel)
    vd: list = []
    tenue = cond in ("fuerte",) and rng.random() < 0.3
    if familia == "texto":
        _texto_negativo(L, rng, w, h, esc)
    elif familia in ("tabla", "celdas"):
        _tabla(L, rng, tenue, w, h, esc, vd, familia == "celdas")
    else:
        _pagina_filas(L, rng, familia, tenue, w, h, esc, vd)
    im = L.final()
    g = 0.0
    if cond == "inclinada":
        g = rng.choice([-1, 1]) * rng.uniform(0.5, 3.0)
        im, M = _rotar(im, g)
        for v in vd:
            x0, y0, x1, y1 = v["caja"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            nx, ny = M @ np.array([cx, cy, 1.0])
            v["caja"] = [round(nx - (x1 - x0) / 2, 2), round(ny - (y1 - y0) / 2, 2),
                         round(nx + (x1 - x0) / 2, 2), round(ny + (y1 - y0) / 2, 2)]
    im = degradar(im, rng, sem, "media" if cond == "inclinada" else cond)
    return im, vd, g


def gen(salida, por):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    meta, k = [], 0
    for fam in FAMILIAS:
        for cond in CONDS:
            for _ in range(por):
                sem = 60000 + k
                k += 1
                im, vd, g = pagina(sem, fam, cond)
                cv2.imencode(".png", im)[1].tofile(str(salida / f"p{sem}.png"))
                meta.append({"sem": sem, "familia": fam, "cond": cond, "giro": g, "verdad": vd})
    for cond in CONDS:
        for _ in range(por * 2):
            sem = 60000 + k
            k += 1
            im, vd, g = pagina(sem, "texto", cond)
            cv2.imencode(".png", im)[1].tofile(str(salida / f"p{sem}.png"))
            meta.append({"sem": sem, "familia": "texto", "cond": cond, "giro": g, "verdad": []})
    (salida / "verdad.json").write_text(json.dumps(meta))
    print(len(meta), "paginas;", sum(len(m["verdad"]) for m in meta), "casillas")


# ----------------------------------------------------------------------------
def _leg():
    os.environ["LEGERE_MODELOS"]  # obligatoria: carpeta de modelos
    import legereocr
    from legereocr import Legere
    from legereocr import casillas as cas
    return legereocr, Legere, cas


def _liviano(lineas):
    from types import SimpleNamespace as N
    return [N(caja=tuple(l.caja), texto=l.texto,
              palabras=[N(texto=w.texto, caja=tuple(w.caja), confianza=w.confianza) for w in (l.palabras or [])])
            for l in lineas]


def _cargar(pkl):
    pags = pickle.load(open(pkl, "rb"))
    for p in pags:
        if p["corr"].ndim == 1:
            p["corr"] = cv2.imdecode(p["corr"], cv2.IMREAD_UNCHANGED)
    return pags


def grabar(datos, pkl):
    """Corre el OCR de Legere una vez por pagina y guarda lo que `casillas` recibe (corregida + lineas)."""
    lg, Legere, cas = _leg()
    print("legereocr:", lg.__file__)
    captura = {}
    original = cas.anotar_pagina

    def espia(pagina, imagen):
        captura["p"], captura["i"] = pagina, imagen
    cas.anotar_pagina = espia
    leg = Legere(casillas=True)
    datos = Path(datos)
    meta = json.loads((datos / "verdad.json").read_text())
    salida = []
    for m in meta:
        ruta = datos / f"p{m['sem']}.png"
        captura.clear()
        leg.analizar(ruta)
        pg, corr = captura["p"], captura["i"]
        orig = cv2.imdecode(np.fromfile(str(ruta), np.uint8), 0)
        salida.append({**m, "corr": cv2.imencode(".png", corr)[1], "orig_hw": orig.shape[:2],
                       "lineas": _liviano(pg.lineas), "deskew": pg.transformacion.deskew_grados,
                       "escala": pg.transformacion.escala, "rot": pg.transformacion.rotacion})
        print(".", end="", flush=True)
    cas.anotar_pagina = original
    pickle.dump(salida, open(pkl, "wb"))
    print()


def _a_corregida(p):
    """Caja de verdad (px de la imagen original) -> px de la corregida (giro del deskew + escala)."""
    h0, w0 = p["orig_hw"]
    hc, wc = p["corr"].shape[:2]
    g = p["deskew"]
    if p["rot"] not in (0, None) and p["rot"] != 0:
        return None
    if abs(g) < 1e-7:
        sx, sy = wc / w0, hc / h0
        return lambda b: [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
    c = (w0 / 2.0, h0 / 2.0)
    M = cv2.getRotationMatrix2D(c, g, 1.0)            # mismo giro que aplica el deskew (rotar_sin_recorte)
    cos, sen = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(math.ceil(h0 * sen + w0 * cos)), int(math.ceil(h0 * cos + w0 * sen))
    M[0, 2] += nw / 2.0 - c[0]
    M[1, 2] += nh / 2.0 - c[1]
    sx, sy = wc / nw, hc / nh

    def f(b):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        nx, ny = M @ np.array([cx, cy, 1.0])
        hw, hh = (b[2] - b[0]) / 2 * sx, (b[3] - b[1]) / 2 * sy
        return [nx * sx - hw, ny * sy - hh, nx * sx + hw, ny * sy + hh]
    return f


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def _oraculo(cas, corr, p, mapa):
    """Detecciones = cajas de la verdad con el estado que da la red (forma segun el tipo de la verdad)."""
    gris, osc, tinta = cas._mapas(corr)
    om, tm = cas._con_margen(osc), cas._con_margen(tinta)
    forma = {"cuadro": "cuadrada", "celda": "cuadrada", "circulo": "redonda", "corchetes": "corchetes",
             "parentesis": "corchetes", "subrayado": "cuadrada"}
    out = []
    for v in (p["verdad"] if mapa else []):
        vb = mapa(v["caja"])
        if vb[2] > corr.shape[1] or vb[3] > corr.shape[0] or vb[0] < 0 or vb[1] < 0:
            continue
        caja = tuple(int(round(x)) for x in vb)
        est, marca, conf = cas._estado(om, tm, caja, forma.get(v.get("kind"), "cuadrada"))
        if est == "no":
            est = "dudosa"
        out.append({"caja": [float(x) for x in caja], "forma": "oraculo", "estado": est, "marca": marca, "confianza": conf})
    return out


def _una_pagina(args):
    ruta, det_nombre, con_lineas, iou_min, ajustes = args
    p = pickle.load(open(ruta, "rb"))
    if p["corr"].ndim == 1:
        p["corr"] = cv2.imdecode(p["corr"], cv2.IMREAD_UNCHANGED)
    _, _, cas = _leg()
    for k, v in ajustes.items():
        setattr(cas, k, v)
    det_fn = None if det_nombre == "ORACULO" else getattr(cas, det_nombre)
    mapa = _a_corregida(p)
    corr = p["corr"]
    alts = [l.caja[3] - l.caja[1] for l in p["lineas"]]
    lh = float(np.median(alts)) if alts else 30.0
    if det_nombre == "ORACULO":      # candidatos perfectos: la caja de la verdad, clasificada por la red (forma de la verdad)
        dets = _oraculo(cas, corr, p, mapa)
    else:
        dets = [c.a_dict() for c in det_fn(corr, lineas=p["lineas"] if con_lineas else None)]
    usados = set()
    filas = []
    for v in (p["verdad"] if mapa else []):                # pagina girada 90/180 por la orientacion: sin verdad
        vb = mapa(v["caja"])
        if vb[2] > corr.shape[1] or vb[3] > corr.shape[0] or vb[0] < 0 or vb[1] < 0:
            continue                                       # cayo fuera de la hoja
        best, bi = 0.0, None
        for i, c in enumerate(dets):
            if i in usados:
                continue
            q = _iou(vb, c["caja"])
            if q > best:
                best, bi = q, i
        fila = {k: v.get(k, "") for k in ("estado", "kind", "marca", "lado", "pegada", "familia")}
        fila["rel"] = round((vb[2] - vb[0]) / lh, 2)
        if best >= iou_min:
            usados.add(bi)
            fila.update(det=1, ok=int(dets[bi]["estado"] == v["estado"]), dud=int(dets[bi]["estado"] == "dudosa"),
                        pred=dets[bi]["estado"])
        else:
            fila.update(det=0, ok=0, dud=0, pred="")
        filas.append(fila)
    fps = [dets[i] for i in range(len(dets)) if i not in usados]
    return {"sem": p["sem"], "familia": p["familia"], "cond": p["cond"], "filas": filas, "fp": len(fps),
            "fps": [f["caja"] for f in fps], "fps_forma": [f["forma"] for f in fps]}


def dividir(pkl, carpeta):
    """Parte el pickle grande en un archivo por pagina (gris), para evaluar en paralelo."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    pags = _cargar(pkl)
    for k, p in enumerate(pags):
        c = p["corr"]
        if c.ndim == 3:
            c = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        p["corr"] = cv2.imencode(".png", c)[1]
        pickle.dump(p, open(carpeta / f"{k:04d}.pkl", "wb"))
    print(len(pags), "paginas en", carpeta)


def evaluar(carpeta, salida=None, detectar="detectar_casillas", con_lineas=True, iou_min=0.4, procs=4, ajustes=None):
    """Puntua en paralelo; ``carpeta`` es la salida de ``dividir``."""
    from multiprocessing import Pool
    rutas = sorted(Path(carpeta).glob("*.pkl"))
    tareas = [(str(r), detectar, con_lineas, iou_min, ajustes or {}) for r in rutas]
    with Pool(procs) as pool:
        res = pool.map(_una_pagina, tareas, chunksize=4)
    if salida:
        Path(salida).write_text(json.dumps(res))
    return res


def resumen(res, titulo=""):
    con = [r for r in res if r["familia"] != "texto"]
    filas = [f for r in con for f in r["filas"]]
    nuc = [f for f in filas if f["familia"] != "celdas" and f["kind"] != "subrayado"]
    def m(fs, k):
        return float(np.mean([f[k] for f in fs])) if fs else float("nan")
    fp = sum(r["fp"] for r in con)
    ft = [r["fp"] for r in res if r["familia"] == "texto"]
    ftc = [sum(1 for f in r.get("fps_forma", []) if f != "corchetes") for r in res if r["familia"] == "texto"]
    print(f"== {titulo}: casillas {len(filas)}  det {m(filas,'det'):.3f}  estado_ok {m(filas,'ok'):.3f} | "
          f"NUCLEO (sin celda/subrayado) n={len(nuc)} det {m(nuc,'det'):.3f} ok {m(nuc,'ok'):.3f} | "
          f"FP/pag con casillas {fp/max(1,len(con)):.2f}  FP/pag texto {np.mean(ft):.2f} ({sum(ft)} en {len(ft)}; sin corchetes {np.mean(ftc):.2f})")


def _boot(v, rng, B=4000):
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), (B, len(v)))
    mm = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))


def comparar(a, b):
    A, B = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    rng = np.random.default_rng(1)
    fa = [f for r in A if r["familia"] != "texto" for f in r["filas"]]
    fb = [f for r in B if r["familia"] != "texto" for f in r["filas"]]
    for nombre, k in (("deteccion", "det"), ("estado_ok", "ok")):
        va, vb = np.array([f[k] for f in fa]), np.array([f[k] for f in fb])
        mm, lo, hi = _boot(vb - va, rng)
        print(f"{nombre}: {va.mean():.3f} -> {vb.mean():.3f} delta {mm:+.3f} IC95 [{lo:+.3f},{hi:+.3f}]")
    pa = np.array([r["fp"] for r in A if r["familia"] != "texto"])
    pb = np.array([r["fp"] for r in B if r["familia"] != "texto"])
    mm, lo, hi = _boot(pb - pa, rng)
    print(f"FP/pag con casillas: {pa.mean():.3f} -> {pb.mean():.3f} delta {mm:+.3f} [{lo:+.3f},{hi:+.3f}]")
    ta = np.array([r["fp"] for r in A if r["familia"] == "texto"])
    tb = np.array([r["fp"] for r in B if r["familia"] == "texto"])
    mm, lo, hi = _boot(tb - ta, rng)
    print(f"FP/pag texto: {ta.mean():.3f} -> {tb.mean():.3f} delta {mm:+.3f} [{lo:+.3f},{hi:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    ap.add_argument("x", nargs="*")
    ap.add_argument("--salida")
    ap.add_argument("--por", type=int, default=8)
    ap.add_argument("--datos")
    ap.add_argument("--set", action="append", default=[], help="NOMBRE=valor de un global de casillas.py")
    ap.add_argument("--pkl")
    ap.add_argument("--detectar", default="detectar_casillas", help="ORACULO = cajas de la verdad")
    a = ap.parse_args()
    if a.modo == "gen":
        gen(a.salida, a.por)
    elif a.modo == "grabar":
        grabar(a.datos, a.pkl)
    elif a.modo == "dividir":
        dividir(a.pkl, a.salida)
    elif a.modo == "evaluar":
        aj = {k: eval(v) for k, v in (x.split("=", 1) for x in a.set)}
        r = evaluar(a.pkl, a.salida, detectar=a.detectar, ajustes=aj)
        resumen(r, " ".join(a.set) or "base")
    else:
        comparar(*a.x)
