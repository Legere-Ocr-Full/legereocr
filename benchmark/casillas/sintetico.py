"""Generador SINTÉTICO de casillas con verdad (PIL): páginas con casillas de varios estados.

Estados de verdad: ``vacia``, ``x``, ``visto``, ``rellena``, ``tachon``. Formas: ``cuadrada`` y
``redonda``. Se dibuja a 4x y se reduce al dpi pedido (bordes con gris, como un escaneo), y se
degrada (papel, desenfoque, ruido, JPEG, giro). Todo es inventado: sin datos reales.
"""
from __future__ import annotations

import io
import math
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ESTADOS = ("vacia", "x", "visto", "rellena", "tachon")
SS = 4
PALABRAS = ["Opción", "Oficio", "Dato", "Persona", "Natural", "Jurídica", "Sí", "No", "Otro",
            "Dirección", "OD", "Observación", "Contrato", "Radicado", "Obra", "Compra", "Doc",
            "Cédula", "Ciudadanía", "Extranjería", "Del", "Orden", "Pago", "Ordinario", "Marido",
            "Mujeres", "Vino", "Licor", "Total", "Hora", "Fecha", "Lugar", "Nombre", "Zona", "Xiomara",
            "Yolanda", "Wilson", "Juan", "Kilómetros", "Quinto", "Universidad", "Teléfono", "Edificio",
            "Beneficiario", "Giro", "Embargo", "Firma", "Gestión", "Informe", "Acta", "Valor", "Unidad",
            "SOLICITUD", "MUNICIPIO", "VALOR", "AUTORIZADA", "HIJO", "MADRE", "WEB", "XYZ", "ZETA", "KM"]


NIVELES = {          # sigma de ruido, desenfoque, calidad JPEG, giro (grados), sal y pimienta
    "limpio": (0.0, 0.0, 95, 0.0, 0.0),
    "medio": (4.0, 0.6, 75, 0.4, 0.0005),
    "fuerte": (10.0, 1.0, 45, 0.8, 0.002),
}


FUENTES = ["arial.ttf", "arialbd.ttf", "ariali.ttf", "calibri.ttf", "calibrib.ttf", "cambria.ttc",
           "Candara.ttf", "consola.ttf", "constan.ttf", "corbel.ttf", "cour.ttf", "courbd.ttf",
           "framd.ttf", "georgia.ttf", "lucon.ttf", "segoeui.ttf", "tahoma.ttf", "times.ttf",
           "timesbd.ttf", "trebuc.ttf", "verdana.ttf", "verdanab.ttf"]


def _fuente(px, nombre=None):
    for n in ([nombre] if nombre else []) + ["arial.ttf", "calibri.ttf"]:
        try:
            return ImageFont.truetype(n, px)
        except OSError:
            continue
    return ImageFont.load_default()


def _tinta(rng):
    return rng.randint(0, 70) if rng.random() < 0.8 else rng.randint(90, 150)


def _dibujar_marca(d, estado, x0, y0, s, w, rng, forma):
    j = lambda v=0.07: rng.uniform(-v, v) * s            # noqa: E731
    col = _tinta(rng)
    lw = max(1, int(round(w * rng.uniform(1.0, 2.2))))
    ov = 0.22 if rng.random() < 0.3 else 0.0
    if estado == "x":
        a = rng.uniform(0.12, 0.2)
        b = 1 - a
        for (p, q) in (((a, a), (b, b)), ((b, a), (a, b))):
            d.line([(x0 + (p[0] - ov * (b - a)) * s + j(), y0 + (p[1] - ov * (b - a)) * s + j()),
                    (x0 + (q[0] + ov * (b - a)) * s + j(), y0 + (q[1] + ov * (b - a)) * s + j())],
                   fill=col, width=lw)
    elif estado == "visto":
        pts = [(0.14, 0.55), (0.40, 0.86), (0.93 + ov, 0.08 - ov)]
        d.line([(x0 + px * s + j(), y0 + py * s + j()) for px, py in pts], fill=col, width=lw,
               joint="curve")
    elif estado == "rellena":
        if forma == "redonda":
            r = rng.uniform(0.25, 0.42) * s
            d.ellipse([x0 + s / 2 - r, y0 + s / 2 - r, x0 + s / 2 + r, y0 + s / 2 + r], fill=col)
        elif rng.random() < 0.7:
            m = rng.uniform(0.05, 0.2) * s
            d.rectangle([x0 + m, y0 + m, x0 + s - m, y0 + s - m], fill=col)
        else:
            m = Image.new("L", (int(s) + 2, int(s) + 2), 0)
            dm = ImageDraw.Draw(m)
            for k in range(-int(s), int(s), max(2, int(2.2 * lw))):
                dm.line([(k, s), (k + s, 0)], fill=255, width=lw)
            d._image.paste(col, (int(x0), int(y0)), m)
    elif estado == "tachon":
        n = rng.randint(3, 5)
        pts = []
        for i in range(n):
            xa = rng.uniform(0.05, 0.25) if i % 2 == 0 else rng.uniform(0.75, 0.95)
            pts.append((xa, 0.1 + 0.8 * i / (n - 1)))
        d.line([(x0 + px * s + j(0.04), y0 + py * s + j(0.04)) for px, py in pts], fill=col,
               width=lw, joint="curve")


def pagina(rng: random.Random, dpi: int = 150, nivel: str = "limpio", n_col: int = 3, n_fil: int = 6,
           estados=ESTADOS, formas=("cuadrada",)):
    """Devuelve ``(imagen uint8 gris, verdad)``; verdad = lista de dicts (caja, estado, forma)."""
    ancho = int(6.0 * dpi)
    alto = int(0.55 * dpi * n_fil + 0.4 * dpi)
    W, H = ancho * SS, alto * SS
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    pt = rng.choice((9, 10, 11, 12, 14))
    fuente = _fuente(int(pt * dpi / 72 * SS), rng.choice(FUENTES))
    verdad = []
    for f in range(n_fil):
        for c in range(n_col):
            forma = rng.choice(formas)
            estado = rng.choice(estados)
            s = dpi * rng.uniform(0.09, 0.17) * SS
            w = max(1, round(SS * dpi * rng.uniform(0.005, 0.011)))
            x0 = (0.25 * dpi + c * (ancho / n_col - 0.05 * dpi)) * SS + rng.uniform(-3, 3) * SS
            y0 = (0.3 * dpi + f * 0.55 * dpi) * SS + rng.uniform(-3, 3) * SS
            col = _tinta(rng) // 2
            if forma == "cuadrada":
                d.rectangle([x0, y0, x0 + s, y0 + s], outline=col, width=w)
            else:
                d.ellipse([x0, y0, x0 + s, y0 + s], outline=col, width=w)
            if estado != "vacia":
                _dibujar_marca(d, estado, x0, y0, s, w, rng, forma)
            txt = " ".join(rng.choice(PALABRAS) for _ in range(rng.randint(1, 2)))
            d.text((x0 + s * rng.uniform(1.3, 1.8), y0 + s / 2), txt, fill=_tinta(rng) // 2, font=fuente,
                   anchor="lm")
            verdad.append({"caja": [x0 / SS, y0 / SS, (x0 + s) / SS, (y0 + s) / SS],
                           "estado": estado, "forma": forma})
    a = np.asarray(img)
    a = cv2.resize(a, (ancho, alto), interpolation=cv2.INTER_AREA)
    return degradar(a, rng, nivel, verdad), verdad


def degradar(a, rng, nivel, verdad=None):
    sig, desen, jpg, giro, sp = NIVELES[nivel]
    af = a.astype(np.float32)
    h, w = af.shape
    papel = rng.uniform(215, 255) if nivel != "limpio" else 255.0
    grad = np.linspace(0, rng.uniform(-12, 12), w, dtype=np.float32)[None, :] if nivel != "limpio" else 0
    af = af / 255.0 * papel + grad
    if desen:
        af = cv2.GaussianBlur(af, (0, 0), desen)
    if sig:
        af = af + np.random.default_rng(rng.randint(0, 2**31)).normal(0, sig, af.shape).astype(np.float32)
    if sp:
        m = np.random.default_rng(rng.randint(0, 2**31)).random(af.shape)
        af[m < sp] = 0
        af[m > 1 - sp] = 255
    out = np.clip(af, 0, 255).astype(np.uint8)
    if giro:
        ang = rng.uniform(-giro, giro)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=int(papel))
        if verdad:
            for v in verdad:
                x0, y0, x1, y1 = v["caja"]
                pts = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]]) @ M.T
                v["caja"] = [float(pts[:, 0].min()), float(pts[:, 1].min()),
                             float(pts[:, 0].max()), float(pts[:, 1].max())]
    if jpg < 95:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpg])
        out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return out


def pagina_texto(rng: random.Random, dpi: int = 150, nivel: str = "limpio"):
    """Página SOLO de texto (negativos): varias fuentes y tamaños, cifras, puntuación, reglas,
    subrayados y celdas no cuadradas. La verdad es vacía."""
    ancho = int(6.0 * dpi)
    alto = int(3.2 * dpi)
    W, H = ancho * SS, alto * SS
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    y = 0.25 * dpi * SS
    while y < H - 0.4 * dpi * SS:
        pt = rng.choice((8, 9, 10, 11, 12, 14, 18))
        fuente = _fuente(int(pt * dpi / 72 * SS), rng.choice(FUENTES))
        n = rng.randint(3, 9)
        palabras = []
        for _ in range(n):
            r = rng.random()
            if r < 0.15:
                palabras.append(str(rng.randint(0, 99999)))
            elif r < 0.25:
                palabras.append(rng.choice(["O", "D", "0", "()", "[]", "OO", "o", "a", "e", "-", "•", "·", ":", "N°", "M", "V", "W", "X", "N", "H", "A", "K", "U", "S", "B"]))
            else:
                palabras.append(rng.choice(PALABRAS) + rng.choice(["", "", ",", ".", ";"]))
        d.text((0.3 * dpi * SS, y), " ".join(palabras), fill=_tinta(rng) // 2, font=fuente)
        y += pt * dpi / 72 * SS * rng.uniform(1.4, 2.2)
        r = rng.random()
        if r < 0.12:
            d.line([(0.3 * dpi * SS, y), (W - 0.3 * dpi * SS, y)], fill=_tinta(rng) // 2, width=rng.randint(1, 2 * SS))
            y += 0.1 * dpi * SS
        elif r < 0.2:
            x0 = 0.3 * dpi * SS
            w = rng.uniform(0.6, 2.0) * dpi * SS
            h = rng.uniform(0.15, 0.4) * dpi * SS
            d.rectangle([x0, y, x0 + w, y + h], outline=_tinta(rng) // 2, width=rng.randint(1, 2 * SS))
            y += h + 0.1 * dpi * SS
    a = np.asarray(img)
    a = cv2.resize(a, (ancho, alto), interpolation=cv2.INTER_AREA)
    return degradar(a, rng, nivel, []), []
