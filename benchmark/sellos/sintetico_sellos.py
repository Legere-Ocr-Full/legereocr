r"""Corpus sintético de sellos con verdad (PIL): circulares, ovalados y rectangulares.

    .venv\Scripts\python.exe -I benchmark\sellos\sintetico_sellos.py [--por-celda 8] [--semilla 7] [--salida DIR]

Cada página es un trozo de hoja con renglones de texto negro; el sello (tinta azul, roja, violeta o
negra) se estampa ENCIMA del texto y de una firma, con textura de tinta irregular, a veces girado, a
150 y 300 dpi, en nivel ``limpio`` y ``degradado`` (desenfoque, ruido, JPEG, contraste bajo).
Escribe ``<salida>/NNNN.png`` y ``verdad.json``. El contrato es siempre 202600000926; todo inventado.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CONTRATO = "202600000926"
FUENTES = r"C:\Windows\Fonts"
TINTAS = {"azul": (28, 52, 165), "roja": (182, 28, 38), "violeta": (92, 32, 140), "negra": (35, 35, 38)}
PESOS_TINTA = (("azul", 0.42), ("roja", 0.38), ("violeta", 0.08), ("negra", 0.12))
ARCO_SUP = ["NOTARIA UNICA", "ALCALDIA EJEMPLO", "REGISTRO MERCANTIL", "OFICINA DE ARCHIVO",
            "SECRETARIA GENERAL", "ENTIDAD EJEMPLO", "JUZGADO PRIMERO", "UNIDAD DE RECIBO"]
ARCO_INF = [f"RADICADO {CONTRATO}", "CIRCULO DE EJEMPLO", "CORRESPONDENCIA", "VENTANILLA UNICA",
            f"NO. {CONTRATO}", "BOGOTA D.C.", "ARCHIVO CENTRAL"]
PALABRAS = ("el contratista se obliga a ejecutar las actividades descritas en la clausula primera "
            "del presente documento conforme a lo pactado por las partes y dentro del plazo fijado "
            "para su cumplimiento sin que medie relacion laboral alguna entre ellas").split()


def _fuente(nombre: str, px: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(Path(FUENTES) / nombre), max(6, int(round(px))))


def _fecha(rng: random.Random) -> tuple[str, str]:
    d = date(2026, 1, 1) + timedelta(days=rng.randrange(0, 290))
    sep = rng.choice(["/", "/", "-", "."])
    return f"{d.day:02d}{sep}{d.month:02d}{sep}{d.year}", d.isoformat()


def _glifo(canvas: np.ndarray, ch: str, fuente, x: float, y: float, rot_cw: float) -> None:
    lado = int(fuente.size * 2.4)
    t = Image.new("L", (lado, lado), 0)
    ImageDraw.Draw(t).text((lado / 2, lado / 2), ch, font=fuente, fill=255, anchor="mm")
    t = t.rotate(-rot_cw, resample=Image.BICUBIC)
    a = np.asarray(t)
    x0, y0 = int(round(x - lado / 2)), int(round(y - lado / 2))
    h, w = canvas.shape
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + lado), min(h, y0 + lado)
    if xb > xa and yb > ya:
        canvas[ya:yb, xa:xb] = np.maximum(canvas[ya:yb, xa:xb], a[ya - y0:yb - y0, xa - x0:xb - x0])


def _arco(canvas, texto, nombre_fuente, c, r, tamano, centro_deg, abajo, span_max_deg=150.0) -> None:
    """Texto en arco centrado en ``centro_deg`` (brújula, horario desde arriba)."""
    fuente = _fuente(nombre_fuente, tamano)
    anchos = [fuente.getlength(ch) * 1.06 for ch in texto]
    span = sum(anchos) / r
    if math.degrees(span) > span_max_deg:
        tamano = tamano * math.radians(span_max_deg) / span
        fuente = _fuente(nombre_fuente, tamano)
        anchos = [fuente.getlength(ch) * 1.06 for ch in texto]
        span = sum(anchos) / r
    acum = 0.0
    for ch, w in zip(texto, anchos):
        mid = (acum + w / 2) / r
        acum += w
        if ch == " ":
            continue
        off = mid - span / 2
        phi = centro_deg - math.degrees(off) if abajo else centro_deg + math.degrees(off)
        x = c + r * math.sin(math.radians(phi))
        y = c - r * math.cos(math.radians(phi))
        _glifo(canvas, ch, fuente, x, y, (phi - 180.0) if abajo else phi)
    return math.degrees(span)


def _anillo(d: ImageDraw.ImageDraw, c: float, r: float, grosor: float) -> None:
    d.ellipse([c - r, c - r, c + r, c + r], outline=255, width=max(1, int(round(grosor))))


def _sello_circular(rng, D: int) -> tuple[np.ndarray, dict]:
    """Máscara de tinta (uint8 0-255) de un sello redondo de lado ``D`` y sus segmentos de verdad."""
    S = 2
    L = D * S
    c = L / 2
    R = L / 2 - 2 * S
    img = Image.new("L", (L, L), 0)
    d = ImageDraw.Draw(img)
    g = max(1.0, 0.03 * R)
    _anillo(d, c, R, g * 1.6)
    _anillo(d, c, R * 0.93, g * 0.7)
    r_int = R * rng.uniform(0.58, 0.64)
    _anillo(d, c, r_int, g * 1.1)
    canvas = np.asarray(img).copy()
    fuente_n = rng.choice(["arialbd.ttf", "arialbd.ttf", "timesbd.ttf", "verdana.ttf"])
    banda = (R * 0.93 + r_int) / 2
    cap = (R * 0.93 - r_int) * 0.80
    seg: dict = {"r_int_rel": round(r_int / R, 4), "r_banda_rel": round(banda / R, 4), "r_ext_px": round(R / S, 2)}
    sup = rng.choice(ARCO_SUP)
    seg["span_sup"] = round(_arco(canvas, sup, fuente_n, c, banda, cap * 1.30, 0, False), 2)
    seg["arco_sup"] = sup
    inf = rng.choice(ARCO_INF) if rng.random() < 0.9 else None
    if inf:
        seg["span_inf"] = round(_arco(canvas, inf, fuente_n, c, banda, cap * 1.30, 180, True), 2)
        seg["arco_inf"] = inf
    img = Image.fromarray(canvas)
    d = ImageDraw.Draw(img)
    fecha, iso = _fecha(rng)
    centro = rng.choice([["RECIBIDO", fecha], [fecha], ["RECIBIDO", fecha, "RADICADO"],
                         [f"NO. {CONTRATO}"], ["RECIBIDO", f"NO. {CONTRATO}", fecha]])
    n = len(centro)
    alto_c = r_int * 1.5 / max(n, 2)
    tam_max = alto_c * 1.0
    for i, linea in enumerate(centro):
        f = _fuente(fuente_n, tam_max)
        y = c + (i - (n - 1) / 2) * alto_c * 1.15
        cuerda = 2 * math.sqrt(max(r_int ** 2 - (abs(y - c) + f.size * 0.5) ** 2, 1.0)) * 0.88
        while f.getlength(linea) > cuerda and f.size > 6:
            f = _fuente(fuente_n, f.size - 1)
        d.text((c, y), linea, font=f, fill=255, anchor="mm")
    seg["centro"] = centro
    seg["fecha"] = iso if any(fecha in x for x in centro) else None
    return np.asarray(img.resize((D, D), Image.LANCZOS)), seg


def _sello_rectangular(rng, ancho: int, alto: int) -> tuple[np.ndarray, dict]:
    S = 2
    W, H = ancho * S, alto * S
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    g = max(2, int(0.02 * H))
    d.rectangle([2, 2, W - 3, H - 3], outline=255, width=g * 2)
    d.rectangle([2 + 4 * g, 2 + 4 * g, W - 3 - 4 * g, H - 3 - 4 * g], outline=255, width=g)
    fecha, iso = _fecha(rng)
    lineas = ["RECIBIDO", rng.choice(["ENTIDAD EJEMPLO", "VENTANILLA UNICA", "ARCHIVO CENTRAL"]),
              f"RADICADO {CONTRATO}" if rng.random() < 0.7 else f"NO. {CONTRATO}", f"FECHA {fecha}"]
    nombre = rng.choice(["arialbd.ttf", "courbd.ttf", "timesbd.ttf"])
    n = len(lineas)
    zona = H - 12 * g - 8
    for i, linea in enumerate(lineas):
        f = _fuente(nombre, zona / n * 0.82)
        while f.getlength(linea) > W - 16 * g and f.size > 6:
            f = _fuente(nombre, f.size - 1)
        d.text((W / 2, 4 * g + 6 + zona / n * (i + 0.5)), linea, font=f, fill=255, anchor="mm")
    seg = {"lineas": lineas, "fecha": iso}
    return np.asarray(img.resize((ancho, alto), Image.LANCZOS)), seg


def _textura(rng_np: np.random.Generator, mascara: np.ndarray, degradado: bool) -> np.ndarray:
    """Tinta irregular: desvanecidos de baja frecuencia y pequeños vacíos."""
    h, w = mascara.shape
    suave = cv2.resize(rng_np.random((max(2, h // 14), max(2, w // 14))).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
    suave = (suave - suave.min()) / max(1e-6, suave.max() - suave.min())
    a = mascara.astype(np.float32) / 255.0
    a *= (0.60 if degradado else 0.78) + (0.40 if degradado else 0.22) * suave
    gr = rng_np.random((h, w)).astype(np.float32)
    umbral = 0.10 if degradado else 0.04
    a *= np.where(cv2.GaussianBlur(gr, (0, 0), 0.8) < umbral * 0.55, 0.3, 1.0)
    return np.clip(a, 0, 1)


def _firma(rng, lienzo: Image.Image, caja, tinta, dpi) -> None:
    x0, y0, x1, y1 = caja
    d = ImageDraw.Draw(lienzo)
    puntos = []
    n = 14
    for i in range(n):
        t = i / (n - 1)
        puntos.append((x0 + t * (x1 - x0) + rng.uniform(-0.05, 0.05) * (x1 - x0),
                       (y0 + y1) / 2 + math.sin(t * rng.uniform(5, 11)) * (y1 - y0) * 0.35
                       + rng.uniform(-0.08, 0.08) * (y1 - y0)))
    d.line(puntos, fill=tinta, width=max(2, int(dpi / 90)), joint="curve")


def pagina(rng: random.Random, dpi: int, nivel: str, semilla_np: int, forzar: dict | None = None):
    """Devuelve (imagen BGR uint8, [verdad de cada sello])."""
    W, H = int(7.2 * dpi), int(4.6 * dpi)
    papel = Image.new("RGB", (W, H), (248, 247, 243))
    d = ImageDraw.Draw(papel)
    f = _fuente("times.ttf", 11 * dpi / 72)
    y = 0.3 * dpi
    while y < H - 0.4 * dpi:
        k = rng.randint(6, 12)
        texto = " ".join(rng.choice(PALABRAS) for _ in range(k))
        d.text((0.4 * dpi, y), texto[:int(W / (dpi / 72) / 5.2)], font=f, fill=(20, 20, 22))
        y += 14.5 * dpi / 72
    rng_np = np.random.default_rng(semilla_np)
    degradado = nivel == "degradado"
    base = np.asarray(papel).astype(np.float32)
    verdad = []
    n = (forzar or {}).get("n", 1 if rng.random() < 0.7 else 2)
    ocupados: list[tuple[int, int, int, int]] = []
    for _ in range(n):
        forma = (forzar or {}).get("forma") or rng.choices(["circular", "ovalado", "rectangular"], (0.42, 0.28, 0.30))[0]
        tn = (forzar or {}).get("tinta") or rng.choices([t for t, _ in PESOS_TINTA], [p for _, p in PESOS_TINTA])[0]
        rgb = TINTAS[tn]
        cm = rng.uniform(3.0, 4.4)
        D = int(cm / 2.54 * dpi)
        if forma == "rectangular":
            m, seg = _sello_rectangular(rng, int(rng.uniform(5.0, 6.8) / 2.54 * dpi), int(rng.uniform(2.3, 3.0) / 2.54 * dpi))
        else:
            m, seg = _sello_circular(rng, D)
            if forma == "ovalado":
                k = rng.uniform(0.66, 0.80)
                m = cv2.resize(m, (m.shape[1], int(m.shape[0] * k)), interpolation=cv2.INTER_AREA)
        giro = 0.0
        if rng.random() < (forzar or {}).get("p_giro", 0.45):
            giro = rng.uniform(0, 360) if forma != "rectangular" else rng.choice([rng.uniform(-10, 10), 90.0, 180.0, 270.0])
        # lienzo con margen para la rotación y la firma
        mh, mw = m.shape
        diag = int(math.hypot(mh, mw)) + 8
        lienzo = np.zeros((diag, diag), np.uint8)
        oy, ox = (diag - mh) // 2, (diag - mw) // 2
        lienzo[oy:oy + mh, ox:ox + mw] = m
        if giro:
            M = cv2.getRotationMatrix2D((diag / 2, diag / 2), giro, 1.0)
            lienzo = cv2.warpAffine(lienzo, M, (diag, diag), flags=cv2.INTER_CUBIC)
        ys, xs = np.nonzero(lienzo > 40)
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        lienzo = lienzo[by0:by1, bx0:bx1]
        h2, w2 = lienzo.shape
        for _intento in range(30):
            px = rng.randint(int(0.1 * dpi), max(int(0.1 * dpi) + 1, W - w2 - int(0.1 * dpi)))
            py = rng.randint(int(0.1 * dpi), max(int(0.1 * dpi) + 1, H - h2 - int(0.1 * dpi)))
            if all(px + w2 < o[0] or px > o[2] or py + h2 < o[1] or py > o[3] for o in ocupados):
                break
        else:
            continue
        ocupados.append((px, py, px + w2, py + h2))
        alfa = _textura(rng_np, lienzo, degradado)
        # firma encima del sello, a veces
        cap = Image.fromarray(np.zeros((h2, w2, 3), np.uint8))
        firma = np.zeros((h2, w2), np.uint8)
        con_firma = rng.random() < 0.6
        if con_firma:
            fl = Image.new("L", (w2, h2), 0)
            _firma(rng, fl, (0.05 * w2, 0.35 * h2, 0.95 * w2, 0.75 * h2), 255, dpi)
            firma = np.asarray(fl)
        reg = base[py:py + h2, px:px + w2]
        tinta = np.array(rgb, np.float32)
        reg[:] = reg * (1 - alfa[..., None]) + (reg * tinta / 255.0) * alfa[..., None]
        if con_firma:
            fa = (firma.astype(np.float32) / 255.0)[..., None] * 0.9
            azul_pluma = np.array((30, 40, 120), np.float32)
            reg[:] = reg * (1 - fa) + azul_pluma * fa * 0.6 + reg * fa * 0.4
        v = {"caja": [int(px), int(py), int(px + w2), int(py + h2)], "forma": forma, "tinta": tn,
             "giro": round(giro, 1), "con_firma": con_firma, **seg}
        if forma != "rectangular":      # geometría de la verdad (solo medición; no consume azar)
            ka = seg["r_ext_px"]
            kb = ka * (mh / (m.shape[1])) if forma == "ovalado" else ka
            v["geom"] = {"centro": [round(float(px + diag / 2 - bx0 - 0.5), 2), round(float(py + diag / 2 - by0 - 0.5), 2)],
                         "ejes": [round(float(ka), 2), round(float(kb), 2)], "angulo_cv": round(float(-giro) % 180, 2)}
        partes = []
        if "arco_sup" in seg:
            partes.append(seg["arco_sup"])
        if seg.get("arco_inf"):
            partes.append(seg["arco_inf"])
        partes += seg.get("centro", []) + seg.get("lineas", [])
        v["texto"] = " ".join(partes)
        verdad.append(v)
    img = np.clip(base, 0, 255).astype(np.uint8)
    img = img[..., ::-1].copy()
    if degradado:
        img = cv2.GaussianBlur(img, (0, 0), 0.9 * dpi / 150)
        ruido = rng_np.normal(0, 7, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) * 0.88 + 18 + ruido, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 45])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, verdad


def generar(salida: Path, por_celda: int, semilla: int) -> list[dict]:
    salida.mkdir(parents=True, exist_ok=True)
    meta = []
    k = 0
    for dpi in (150, 300):
        for nivel in ("limpio", "degradado"):
            rng = random.Random(semilla * 7919 + dpi + (1 if nivel == "limpio" else 2))
            for _ in range(por_celda):
                img, v = pagina(rng, dpi, nivel, semilla * 100003 + k)
                nombre = f"{k:04d}.png"
                ok, buf = cv2.imencode(".png", img)
                (salida / nombre).write_bytes(buf.tobytes())
                meta.append({"id": nombre, "dpi": dpi, "nivel": nivel, "sellos": v})
                k += 1
    (salida / "verdad.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-celda", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=7)
    ap.add_argument("--salida", type=Path, default=Path(__file__).resolve().parent / "corpus")
    a = ap.parse_args()
    m = generar(a.salida, a.por_celda, a.semilla)
    print(f"{len(m)} páginas, {sum(len(p['sellos']) for p in m)} sellos en {a.salida}")
    sys.exit(0)
