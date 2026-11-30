"""Banco TERCERO de casillas (semillas 70000+, 20-oct-2026): generador escrito para verificar la red v2 de forma
independiente. NO comparte codigo con `sintetico.py` ni con `ajeno.py` (otras fuentes, otros disenos de formulario,
otro dibujo de marcas). Todo sintetico (PIL + fuentes del sistema). Mismo formato de salida que `ajeno.py` (PNG +
verdad.json), asi que `ajeno.py grabar/dividir/evaluar/comparar` lo puntuan sin cambios.

Disenos: cuestionario (Si/No a la derecha), columna izquierda con sangrias, matriz de opciones, parrafo con opciones en
linea, dos columnas, formulario tipo maquina de escribir con «[ ]» y «( )». Casillas: cuadro (borde 1-3 px, doble,
esquinas redondas), circulo, glifo de fuente (Wingdings), «[ ]», «( )». Marcas: vacia, X (trazo fino/grueso, se pasa
del borde), visto (curvo), relleno parcial/total, tachon denso, punto, raya, glifos ✓ ✗. Paginas de TEXTO con
distractores: viñetas (•, -, o), letras O, listas «(a)», tablas con rejilla, titulos subrayados, logos circulares.

  tercero.py gen --salida DIR [--por 6]
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = 3
FUENTES = ["bahnschrift.ttf", "framd.ttf", "constan.ttf", "lucon.ttf", "micross.ttf", "javatext.ttf", "sylfaen.ttf",
           "gadugi.ttf", "LeelawUI.ttf", "cambria.ttc", "times.ttf", "segoeui.ttf", "ebrima.ttf", "Nirmala.ttf",
           "arial.ttf", "verdana.ttf", "georgia.ttf", "cour.ttf"]
MONO = ["lucon.ttf", "cour.ttf", "consola.ttf", "CascadiaMono.ttf"]
OPC = ["Sí", "No", "N/A", "Aprobado", "Pendiente", "Hombre", "Mujer", "Soltero", "Casado", "Urbano", "Rural",
       "Efectivo", "Transferencia", "Cheque", "Alta", "Media", "Baja", "Cumple", "Parcial", "Ninguno"]
PREG = ["¿Declara estar al día con sus obligaciones?", "¿Ha recibido capacitación previa?", "¿Cuenta con seguro?",
        "¿Autoriza notificación por correo electrónico?", "¿Presentó los anexos solicitados?",
        "¿Requiere atención prioritaria?", "¿Es la primera vez que solicita el servicio?",
        "¿Acepta las condiciones generales?", "¿Posee vivienda propia?", "¿Reporta novedades este mes?"]
TITULOS = ["Formulario de verificación", "Lista de chequeo", "Encuesta de satisfacción", "Solicitud de servicio",
           "Acta de inspección", "Registro de asistencia"]
PROSA = ["se deja constancia de que la información suministrada es veraz", "el responsable diligenció el presente documento",
         "conforme a lo observado durante la visita realizada", "las observaciones se consignan al final del documento",
         "este formato debe entregarse firmado antes de la fecha límite", "no se aceptan enmiendas ni tachaduras"]


def fnt(nombre, px):
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{nombre}", max(6, int(round(px * S))))
    except OSError:
        return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", max(6, int(round(px * S))))


class Lienzo:
    def __init__(self, w, h, papel):
        self.w, self.h = w, h
        self.im = Image.new("L", (w * S, h * S), papel)
        self.d = ImageDraw.Draw(self.im)

    def linea(self, pts, tinta, g):
        self.d.line([(x * S, y * S) for x, y in pts], fill=tinta, width=max(1, int(round(g * S))), joint="curve")

    def rect(self, x0, y0, x1, y1, tinta, g, r=0.0):
        a = [x0 * S, y0 * S, x1 * S, y1 * S]
        w = max(1, int(round(g * S)))
        if r > 0:
            self.d.rounded_rectangle(a, radius=r * S, outline=tinta, width=w)
        else:
            self.d.rectangle(a, outline=tinta, width=w)

    def elipse(self, x0, y0, x1, y1, tinta, g):
        self.d.ellipse([x0 * S, y0 * S, x1 * S, y1 * S], outline=tinta, width=max(1, int(round(g * S))))

    def relleno(self, x0, y0, x1, y1, tinta):
        self.d.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], fill=tinta)

    def texto(self, x, y, t, f, tinta):
        self.d.text((x * S, y * S), t, font=f, fill=tinta, anchor="ls")

    def ancho(self, t, f):
        return self.d.textlength(t, font=f) / S

    def final(self):
        a = self.im.resize((self.w, self.h), Image.LANCZOS)
        return np.array(a)


# ----------------------------------------------------------------------------
def _marca(L, rng, marca, x, y, lado, tinta, gr):
    """Dibuja una marca dentro de la caja (x, y, lado). Devuelve el estado de verdad."""
    p = lado * rng.uniform(0.12, 0.25)
    gm = gr * rng.uniform(0.8, 1.8)
    x0, y0, x1, y1 = x + p, y + p, x + lado - p, y + lado - p
    jx = lambda: rng.uniform(-0.12, 0.12) * lado
    if marca == "vacia":
        return "vacia"
    if marca == "x":
        o = rng.uniform(0, 0.25) * lado if rng.random() < 0.4 else 0.0
        L.linea([(x0 - o + jx(), y0 - o + jx()), (x1 + o + jx(), y1 + o + jx())], tinta, gm)
        L.linea([(x1 + o + jx(), y0 - o + jx()), (x0 - o + jx(), y1 + o + jx())], tinta, gm)
        return "marcada"
    if marca == "visto":
        a = (x0 - 0.05 * lado, y0 + 0.55 * (y1 - y0))
        b = (x0 + 0.35 * (x1 - x0), y1 + 0.05 * lado)
        c = (x1 + rng.uniform(0, 0.3) * lado, y0 - rng.uniform(0, 0.3) * lado)
        L.linea([a, b, c], tinta, gm)
        return "marcada"
    if marca == "relleno":
        f = rng.uniform(0.5, 1.0)
        L.relleno(x + lado * (1 - f) / 2 + 1, y + lado * (1 - f) / 2 + 1, x + lado * (1 + f) / 2 - 1, y + lado * (1 + f) / 2 - 1, tinta)
        return "marcada"
    if marca == "tachon":
        n = rng.randint(5, 8)
        pts = []
        for k in range(n):
            pts.append((x0 - 0.1 * lado + (k % 2) * (x1 - x0 + 0.2 * lado), y0 + (y1 - y0) * k / (n - 1)))
        L.linea(pts, tinta, gm * 1.3)
        return "tachada"
    if marca == "punto":
        cx, cy, r = x + lado / 2, y + lado / 2, lado * rng.uniform(0.12, 0.2)
        L.d.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S], fill=tinta)
        return "marcada"
    if marca == "raya":
        L.linea([(x0, y + lado / 2 + jx()), (x1, y + lado / 2 + jx())], tinta, gm)
        return "marcada"
    if marca == "glifo":
        f = ImageFont.truetype("C:/Windows/Fonts/seguisym.ttf", int(lado * S * 0.95))
        ch = rng.choice(["✓", "✔", "✗", "✘", "×"])
        L.d.text(((x + lado / 2) * S, (y + lado / 2) * S), ch, font=f, fill=tinta, anchor="mm")
        return "marcada"
    return "vacia"


MARCAS = ["vacia", "x", "visto", "relleno", "tachon", "punto", "raya", "glifo"]
PESO = [0.44, 0.16, 0.12, 0.08, 0.06, 0.04, 0.04, 0.06]


def casilla(L, rng, x, base, lado, tipo, marca, tinta, gr, mono):
    """Casilla con borde izquierdo en x y linea base en ``base``. Devuelve (verdad, ancho)."""
    y = base - lado * 1.02
    if tipo == "cuadro":
        r = lado * 0.2 if rng.random() < 0.2 else 0.0
        L.rect(x, y, x + lado, y + lado, tinta, gr, r)
        if rng.random() < 0.12:
            L.rect(x + 2 * gr, y + 2 * gr, x + lado - 2 * gr, y + lado - 2 * gr, tinta, gr * 0.7, r)
        est = _marca(L, rng, marca, x, y, lado, tinta, gr)
        return dict(caja=[x, y, x + lado, y + lado], estado=est, kind="cuadro", marca=marca), lado
    if tipo == "circulo":
        L.elipse(x, y, x + lado, y + lado, tinta, gr)
        est = _marca(L, rng, marca, x, y, lado, tinta, gr)
        return dict(caja=[x, y, x + lado, y + lado], estado=est, kind="circulo", marca=marca), lado
    if tipo == "glifo":                     # cuadro como caracter de fuente (Wingdings 0xA8)
        f = ImageFont.truetype("C:/Windows/Fonts/wingding.ttf", int(lado * S * 1.1))
        L.d.text((x * S, base * S), "\u00a8", font=f, fill=tinta, anchor="ls")
        bb = L.d.textbbox((x * S, base * S), "\u00a8", font=f, anchor="ls")
        bx = [bb[0] / S, bb[1] / S, bb[2] / S, bb[3] / S]
        est = _marca(L, rng, marca, bx[0], bx[1], min(bx[2] - bx[0], bx[3] - bx[1]), tinta, gr)
        return dict(caja=bx, estado=est, kind="cuadro", marca=marca), bx[2] - bx[0]
    ab, ce = ("[", "]") if tipo == "corchetes" else ("(", ")")
    f = fnt(mono, lado * 1.2)
    esp = L.ancho(" ", f) * rng.choice([1, 1, 2])
    xa = x + L.ancho(ab, f) + esp
    L.texto(x, base, ab, f, tinta)
    L.texto(xa, base, ce, f, tinta)
    interior = max(esp, lado * 0.6)
    cx = x + L.ancho(ab, f) + esp / 2 - interior / 2 + interior / 2
    est = _marca(L, rng, marca, cx - lado * 0.35, base - lado * 0.9, lado * 0.7, tinta, gr) if marca != "glifo" else "vacia"
    ba = L.d.textbbox((x * S, base * S), ab, font=f, anchor="ls")
    bc = L.d.textbbox((xa * S, base * S), ce, font=f, anchor="ls")
    caja = [ba[0] / S, min(ba[1], bc[1]) / S, bc[2] / S, max(ba[3], bc[3]) / S]
    return dict(caja=caja, estado=est, kind="corchetes" if tipo == "corchetes" else "parentesis", marca=marca), caja[2] - x


def _elige(rng):
    return rng.choices(MARCAS, PESO)[0]


def _tinta(rng, tenue):
    return rng.randint(70, 130) if tenue else rng.randint(0, 40)


# ---- disenos --------------------------------------------------------------------------
def _p_cuestionario(L, rng, w, h, esc, vd, tinta, gr, ftam, fuente, tipo, fam):
    y = int(110 * esc)
    f = fnt(fuente, ftam * 1.5)
    L.texto(int(90 * esc), y, rng.choice(TITULOS), f, tinta)
    fb = fnt(fuente, ftam)
    y += int(60 * esc)
    n = 1
    while y < h - 120 * esc:
        q = rng.choice(PREG)
        L.texto(int(90 * esc), y, f"{n}. {q}", fb, tinta)
        xq = w - int(rng.randint(330, 440) * esc)
        for op in rng.sample(OPC[:2], 2) if rng.random() < 0.8 else rng.sample(OPC, 3):
            lado = ftam * rng.uniform(0.85, 1.15)
            L.texto(xq, y, op, fb, tinta)
            xb = xq + L.ancho(op, fb) + int(8 * esc)
            v, a = casilla(L, rng, xb, y, lado, tipo, _elige(rng), tinta, gr, rng.choice(MONO))
            v.update(lado=lado, pegada=True, familia=fam)
            vd.append(v)
            xq = xb + a + int(34 * esc)
        n += 1
        y += int(rng.uniform(55, 80) * esc)


def _p_columna(L, rng, w, h, esc, vd, tinta, gr, ftam, fuente, tipo, fam):
    y = int(120 * esc)
    L.texto(int(90 * esc), y, rng.choice(TITULOS), fnt(fuente, ftam * 1.4), tinta)
    fb = fnt(fuente, ftam)
    y += int(60 * esc)
    while y < h - 100 * esc:
        sang = rng.choice([0, 0, 1, 2]) * int(40 * esc)
        lado = ftam * rng.uniform(0.8, 1.1)
        v, a = casilla(L, rng, int(90 * esc) + sang, y, lado, tipo, _elige(rng), tinta, gr, rng.choice(MONO))
        v.update(lado=lado, pegada=True, familia=fam)
        vd.append(v)
        L.texto(int(90 * esc) + sang + a + int(rng.uniform(8, 20) * esc), y, rng.choice(OPC) + " " + rng.choice(PROSA)[:rng.randint(8, 40)], fb, tinta)
        y += int(rng.uniform(40, 62) * esc)
        if rng.random() < 0.12:
            y += int(40 * esc)
            L.texto(int(90 * esc), y, rng.choice(TITULOS), fnt(fuente, ftam * 1.15), tinta)
            y += int(48 * esc)


def _p_matriz(L, rng, w, h, esc, vd, tinta, gr, ftam, fuente, tipo, fam):
    y = int(120 * esc)
    fb = fnt(fuente, ftam)
    L.texto(int(90 * esc), y, rng.choice(TITULOS), fnt(fuente, ftam * 1.4), tinta)
    y += int(70 * esc)
    ops = rng.sample(OPC, rng.randint(3, 5))
    x0 = int(520 * esc)
    paso = int((w - x0 - 90 * esc) / len(ops))
    for k, o in enumerate(ops):
        L.texto(x0 + k * paso, y, o, fb, tinta)
    y += int(50 * esc)
    rej = rng.random() < 0.4
    while y < h - 100 * esc:
        L.texto(int(90 * esc), y, rng.choice(PREG)[:rng.randint(20, 40)], fb, tinta)
        for k in range(len(ops)):
            lado = ftam * rng.uniform(0.9, 1.1)
            v, a = casilla(L, rng, x0 + k * paso + int(20 * esc), y, lado, tipo, _elige(rng) if rng.random() < 0.5 else "vacia", tinta, gr, rng.choice(MONO))
            v.update(lado=lado, pegada=False, familia=fam)
            vd.append(v)
        if rej:
            L.linea([(int(80 * esc), y + 14 * esc), (w - int(80 * esc), y + 14 * esc)], tinta, gr * 0.7)
        y += int(rng.uniform(52, 70) * esc)


def _p_inline(L, rng, w, h, esc, vd, tinta, gr, ftam, fuente, tipo, fam):
    y = int(120 * esc)
    fb = fnt(fuente, ftam)
    while y < h - 100 * esc:
        x = int(90 * esc)
        L.texto(x, y, rng.choice(PROSA) + ". Marque:", fb, tinta)
        x += L.ancho(rng.choice(PROSA)[:30], fb) + int(300 * esc)
        x = int(rng.uniform(600, 760) * esc)
        for op in rng.sample(OPC, rng.randint(2, 3)):
            lado = ftam * rng.uniform(0.85, 1.1)
            v, a = casilla(L, rng, x, y, lado, tipo, _elige(rng), tinta, gr, rng.choice(MONO))
            v.update(lado=lado, pegada=True, familia=fam)
            vd.append(v)
            x += a + int(10 * esc)
            L.texto(x, y, op, fb, tinta)
            x += L.ancho(op, fb) + int(30 * esc)
            if x > w - 140 * esc:
                break
        y += int(rng.uniform(56, 84) * esc)


def _p_dos_col(L, rng, w, h, esc, vd, tinta, gr, ftam, fuente, tipo, fam):
    y = int(130 * esc)
    fb = fnt(fuente, ftam)
    while y < h - 100 * esc:
        for xb in (int(90 * esc), int(w / 2 + 20 * esc)):
            lado = ftam * rng.uniform(0.85, 1.05)
            v, a = casilla(L, rng, xb, y, lado, tipo, _elige(rng), tinta, gr, rng.choice(MONO))
            v.update(lado=lado, pegada=True, familia=fam)
            vd.append(v)
            L.texto(xb + a + int(10 * esc), y, rng.choice(OPC), fb, tinta)
        y += int(rng.uniform(42, 58) * esc)


# ---- paginas de texto con distractores ------------------------------------------------
def _p_texto(L, rng, w, h, esc, tinta, gr, ftam, fuente):
    fb = fnt(fuente, ftam)
    y = int(120 * esc)
    L.texto(int(90 * esc), y, rng.choice(TITULOS), fnt(fuente, ftam * 1.5), tinta)
    L.linea([(int(90 * esc), y + 8 * esc), (w - int(90 * esc), y + 8 * esc)], tinta, gr)
    y += int(70 * esc)
    while y < h - 100 * esc:
        r = rng.random()
        if r < 0.28:                                    # viñetas
            sim = rng.choice(["•", "-", "o", "○", "▪", "■", "–"])
            fs = fnt("seguisym.ttf" if sim in "○▪■" else fuente, ftam)
            L.texto(int(110 * esc), y, sim, fs, tinta)
            L.texto(int(150 * esc), y, rng.choice(PROSA), fb, tinta)
            y += int(rng.uniform(40, 52) * esc)
        elif r < 0.45:                                  # lista (a) [1] 1)
            ref = rng.choice(["(a)", "(b)", "[1]", "[2]", "1)", "a)", "(i)"])
            L.texto(int(100 * esc), y, ref, fb, tinta)
            L.texto(int(170 * esc), y, rng.choice(PROSA), fb, tinta)
            y += int(rng.uniform(40, 52) * esc)
        elif r < 0.6:                                   # tabla con rejilla
            fil, col = rng.randint(2, 5), rng.randint(2, 5)
            ch = int(rng.uniform(40, 56) * esc)
            cw = int((w - 260 * esc) / col)
            x0 = int(100 * esc)
            for i in range(fil + 1):
                L.linea([(x0, y + i * ch - ch * .7), (x0 + col * cw, y + i * ch - ch * .7)], tinta, gr)
            for j in range(col + 1):
                L.linea([(x0 + j * cw, y - ch * .7), (x0 + j * cw, y + fil * ch - ch * .7)], tinta, gr)
            for i in range(fil):
                for j in range(col):
                    if rng.random() < 0.7:
                        L.texto(x0 + j * cw + int(10 * esc), y + i * ch, rng.choice(OPC), fb, tinta)
            y += fil * ch + int(40 * esc)
        elif r < 0.7:                                   # logo circular con letra
            d = int(rng.uniform(40, 70) * esc)
            L.elipse(int(100 * esc), y - d, int(100 * esc) + d, y, tinta, gr * 1.5)
            L.texto(int(100 * esc) + d * 0.3, y - d * 0.25, rng.choice("ABCDGMOQ"), fnt(fuente, d * 0.5), tinta)
            L.texto(int(100 * esc) + d + int(20 * esc), y - d * .3, rng.choice(TITULOS), fnt(fuente, ftam * 1.2), tinta)
            y += int(40 * esc)
        elif r < 0.8:                                   # linea para firmar y puntos
            L.texto(int(100 * esc), y, "Firma:", fb, tinta)
            L.linea([(int(220 * esc), y + 4 * esc), (int(620 * esc), y + 4 * esc)], tinta, gr)
            y += int(rng.uniform(56, 70) * esc)
        else:
            L.texto(int(90 * esc), y, " ".join(rng.sample(PROSA, 2))[:rng.randint(50, 110)] + " O/o 0.", fb, tinta)
            y += int(rng.uniform(40, 52) * esc)


DISENOS = {"cuestionario": _p_cuestionario, "columna": _p_columna, "matriz": _p_matriz, "inline": _p_inline,
           "doscol": _p_dos_col}
TIPOS = ["cuadro", "cuadro", "cuadro", "circulo", "glifo", "corchetes", "parentesis"]
CONDS = ["limpia", "media", "fuerte", "inclinada"]


def _rotar(img, g):
    alto, ancho = img.shape[:2]
    c = (ancho / 2.0, alto / 2.0)
    M = cv2.getRotationMatrix2D(c, g, 1.0)
    cos, sen = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(math.ceil(alto * sen + ancho * cos)), int(math.ceil(alto * cos + ancho * sen))
    M[0, 2] += nw / 2.0 - c[0]
    M[1, 2] += nh / 2.0 - c[1]
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255), M


def degradar(im, rng, sem, cond):
    if cond == "limpia":
        return im
    ns = np.random.RandomState(sem)
    if cond == "fuerte":
        sig, ruido, q = rng.uniform(0.9, 1.4), 11, rng.randint(30, 50)
    else:
        sig, ruido, q = rng.uniform(0.5, 0.9), 5, rng.randint(60, 85)
    f = cv2.GaussianBlur(im, (0, 0), sig).astype(np.float32)
    h, w = f.shape
    if cond == "fuerte":
        gx = np.linspace(rng.uniform(.8, 1.0), rng.uniform(.8, 1.0), w)[None, :]
        gy = np.linspace(rng.uniform(.85, 1.0), rng.uniform(.85, 1.0), h)[:, None]
        f = 255 - (255 - f * gx * gy) * rng.uniform(0.8, 1.0)
    f = np.clip(f + ns.normal(0, ruido, f.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 0)


def pagina(sem, familia, cond):
    rng = random.Random(sem)
    dpi = rng.choice([150, 200, 200, 300])
    esc = dpi / 150
    w, h = int(8.27 * dpi), int(11.69 * dpi)
    L = Lienzo(w, h, rng.choice([255, 250, 244, 238]))
    tenue = cond == "fuerte" and rng.random() < 0.3
    tinta = _tinta(rng, tenue)
    gr = max(1.0, esc * rng.uniform(0.9, 2.2))
    ftam = rng.uniform(15, 26) * esc
    fuente = rng.choice(FUENTES)
    vd: list = []
    if familia == "texto":
        _p_texto(L, rng, w, h, esc, tinta, gr, ftam, fuente)
    else:
        tipo = rng.choice(TIPOS)
        DISENOS[familia](L, rng, w, h, esc, vd, tinta, gr, ftam, fuente, tipo, familia)
    im = L.final()
    g = 0.0
    if cond == "inclinada":
        g = rng.choice([-1, 1]) * rng.uniform(0.5, 3.0)
        im, M = _rotar(im, g)
        for v in vd:
            x0, y0, x1, y1 = v["caja"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            nx, ny = M @ np.array([cx, cy, 1.0])
            v["caja"] = [nx - (x1 - x0) / 2, ny - (y1 - y0) / 2, nx + (x1 - x0) / 2, ny + (y1 - y0) / 2]
    for v in vd:
        v["caja"] = [round(float(c), 2) for c in v["caja"]]
        v["lado"] = round(float(v["lado"]), 2)
    im = degradar(im, rng, sem, "media" if cond == "inclinada" else cond)
    return im, vd, g


def gen(salida, por):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    meta, k = [], 0
    for fam in list(DISENOS) + ["texto"]:
        for cond in CONDS:
            for _ in range(por * (2 if fam == "texto" else 1)):
                sem = 70000 + k
                k += 1
                im, vd, g = pagina(sem, fam, cond)
                cv2.imencode(".png", im)[1].tofile(str(salida / f"p{sem}.png"))
                meta.append({"sem": sem, "familia": fam, "cond": cond, "giro": g, "verdad": vd})
    (salida / "verdad.json").write_text(json.dumps(meta))
    print(len(meta), "paginas;", sum(len(m["verdad"]) for m in meta), "casillas")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["gen"])
    ap.add_argument("--salida", required=True)
    ap.add_argument("--por", type=int, default=6)
    a = ap.parse_args()
    gen(a.salida, a.por)
