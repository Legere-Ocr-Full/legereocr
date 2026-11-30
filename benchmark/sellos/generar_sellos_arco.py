r"""Generador de sellos redondos de otro estilo para afinar el arco (oct-2026), con verdad geométrica.

    python -I benchmark\sellos\generar_sellos_arco.py --salida DIR --semilla-base 75000 [--por-celda 3]

Estilos (cada uno en azul, roja, violeta y verde; tinta firme o desvaída; completo o cortado por el borde de la página):
``dos_anillos`` (anillo exterior con arco superior e inferior y anillo interior con otro texto), ``envolvente`` (un
texto corrido ~290 grados con estrellas en el hueco), ``inf_invertido`` (el texto inferior sigue el sentido horario:
letras boca abajo con la cabeza hacia fuera), ``estrellas`` (clásico con estrellas separadoras). Circulares y ovalados,
girados al azar, encima de renglones de texto y de una firma. Todo inventado; contrato 202600000926.
Escribe ``DIR/aNNNN.png`` y ``DIR/verdad.json`` (mismo formato que ``sintetico_sellos.py``, con ``geom``,
``anillos``, ``r_int_rel``). Semillas desde 70000 (aquí 75000+); nada de esto se usó para afinar antes.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sintetico_sellos as ss  # noqa: E402

W, H = 1200, 1700
TINTAS = {"azul": (28, 52, 165), "roja": (182, 28, 38), "violeta": (92, 32, 140), "verde": (25, 120, 60)}
TINTA_NEGRA = {"negra": (24, 24, 28)}      # solo con --solo-negra: sellos de caucho negros sobre el texto de la página
ESTILOS = ["dos_anillos", "envolvente", "inf_invertido", "estrellas"]
EXT = ["NOTARIA UNICA", "ALCALDIA EJEMPLO", "REGISTRO MERCANTIL", "OFICINA DE ARCHIVO", "SECRETARIA GENERAL",
       "JUZGADO PRIMERO CIVIL", "UNIDAD DE RECIBO", "DIRECCION ADMINISTRATIVA"]
INT = ["CORRESPONDENCIA", "VENTANILLA UNICA", "ARCHIVO CENTRAL", "RADICACION", "GESTION DOCUMENTAL"]
INF = [f"RADICADO {ss.CONTRATO}", "BOGOTA D.C.", "CIRCULO DE EJEMPLO", f"NO. {ss.CONTRATO}"]
ENV = ["ALCALDIA EJEMPLO SECRETARIA GENERAL", "REGISTRO MERCANTIL DE EJEMPLO", "OFICINA DE ARCHIVO CENTRAL DE EJEMPLO"]


def _estrella(d: ImageDraw.ImageDraw, x: float, y: float, r: float) -> None:
    pts = []
    for k in range(10):
        rr = r if k % 2 == 0 else r * 0.42
        a = math.pi * k / 5 - math.pi / 2
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    d.polygon(pts, fill=255)


def _sello(rng: random.Random, D: int, estilo: str):
    S = 2
    L = D * S
    c = L / 2
    R = L / 2 - 2 * S
    img = Image.new("L", (L, L), 0)
    d = ImageDraw.Draw(img)
    g = max(1.0, 0.03 * R)
    ss._anillo(d, c, R, g * 1.6)
    ss._anillo(d, c, R * 0.93, g * 0.7)
    seg: dict = {"anillos": [], "r_ext_px": round(R / S, 2)}
    fuente = rng.choice(["arialbd.ttf", "arialbd.ttf", "timesbd.ttf", "verdana.ttf"])
    if estilo == "dos_anillos":
        r_med = R * rng.uniform(0.60, 0.64)           # anillo del medio (frontera entre los dos textos)
        r_int = R * rng.uniform(0.40, 0.44)
        ss._anillo(d, c, r_med, g * 0.9)
        ss._anillo(d, c, r_int, g * 1.0)
    elif estilo == "envolvente":
        r_int = R * rng.uniform(0.56, 0.62)
        ss._anillo(d, c, r_int, g * 1.1)
    else:
        r_int = R * rng.uniform(0.58, 0.64)
        ss._anillo(d, c, r_int, g * 1.1)
    canvas = np.asarray(img).copy()
    banda = (R * 0.93 + (r_med if estilo == "dos_anillos" else r_int)) / 2
    cap = (R * 0.93 - (r_med if estilo == "dos_anillos" else r_int)) * 0.80
    rr = banda / R
    semi = round((R * 0.93 - (r_med if estilo == "dos_anillos" else r_int)) / 2 / R, 4)
    if estilo in ("dos_anillos", "estrellas", "inf_invertido"):
        sup = rng.choice(EXT)
        sp = ss._arco(canvas, sup, fuente, c, banda, cap * 1.30, 0, False, span_max_deg=rng.choice([110, 150]))
        seg["arco_sup"] = sup
        seg["anillos"].append({"r_rel": round(rr, 4), "texto": sup, "centro_deg": 0.0, "span": round(sp, 2), "abajo": False, "semi": semi})
        inf = rng.choice(INF)
        sp = ss._arco(canvas, inf, fuente, c, banda, cap * 1.30, 180, estilo != "inf_invertido", span_max_deg=150)
        seg["arco_inf"] = inf
        seg["anillos"].append({"r_rel": round(rr, 4), "texto": inf, "centro_deg": 180.0, "span": round(sp, 2),
                               "abajo": estilo != "inf_invertido", "semi": semi})
    else:
        env = rng.choice(ENV)
        sp = ss._arco(canvas, env, fuente, c, banda, cap * 1.25, 0, False, span_max_deg=290)
        seg["arco_sup"] = env
        seg["anillos"].append({"r_rel": round(rr, 4), "texto": env, "centro_deg": 0.0, "span": round(sp, 2), "abajo": False, "semi": semi})
    if estilo == "dos_anillos":
        banda2 = (r_med + r_int) / 2
        cap2 = (r_med - r_int) * 0.78
        t2 = rng.choice(INT)
        sp = ss._arco(canvas, t2, fuente, c, banda2, cap2 * 1.3, 0, False, span_max_deg=rng.choice([120, 200]))
        seg["arco_2"] = t2
        seg["anillos"].append({"r_rel": round(banda2 / R, 4), "texto": t2, "centro_deg": 0.0, "span": round(sp, 2), "abajo": False,
                               "semi": round((r_med - r_int) / 2 / R, 4)})
        seg["r_int_rel"] = round(r_int / R, 4)
    else:
        seg["r_int_rel"] = round(r_int / R, 4)
    img = Image.fromarray(canvas)
    d = ImageDraw.Draw(img)
    if estilo in ("estrellas", "envolvente", "dos_anillos"):
        rs = cap * 0.34
        for ang in ((90, 270) if estilo != "envolvente" else (180,)):
            _estrella(d, c + banda * math.sin(math.radians(ang)), c - banda * math.cos(math.radians(ang)), rs)
    fecha, iso = ss._fecha(rng)
    centro = rng.choice([["RECIBIDO", fecha], [fecha], ["RECIBIDO", fecha, "RADICADO"], [f"NO. {ss.CONTRATO}"]])
    r_c = r_int
    n = len(centro)
    alto_c = r_c * 1.5 / max(n, 2)
    for i, linea in enumerate(centro):
        f = ss._fuente(fuente, alto_c)
        y = c + (i - (n - 1) / 2) * alto_c * 1.15
        cuerda = 2 * math.sqrt(max(r_c ** 2 - (abs(y - c) + f.size * 0.5) ** 2, 1.0)) * 0.88
        while f.getlength(linea) > cuerda and f.size > 6:
            f = ss._fuente(fuente, f.size - 1)
        d.text((c, y), linea, font=f, fill=255, anchor="mm")
    seg["centro"] = centro
    seg["fecha"] = iso if any(fecha in x for x in centro) else None
    return np.asarray(img.resize((D, D), Image.LANCZOS)), seg


def _pagina(rng: random.Random) -> Image.Image:
    im = Image.new("RGB", (W, H), rng.choice([(255, 255, 255), (248, 247, 243), (250, 245, 232)]))
    d = ImageDraw.Draw(im)
    f = ss._fuente(rng.choice(["times.ttf", "arial.ttf"]), rng.uniform(15, 19))
    y = 160
    while y < H - 90:
        d.text((90, y), " ".join(rng.choice(ss.PALABRAS) for _ in range(rng.randint(9, 15)))[:96], font=f, fill=(22, 22, 24))
        y += rng.uniform(26, 30)
    return im


def _un_sello(rng: random.Random, rn: np.random.Generator, base: np.ndarray, estilo: str, tinta: str, forma: str,
              desvaida: bool, parcial: bool):
    D = rng.randint(200, 340)
    m, seg = _sello(rng, D, estilo)
    if forma == "ovalado":
        m = cv2.resize(m, (m.shape[1], int(m.shape[0] * rng.uniform(0.68, 0.8))), interpolation=cv2.INTER_AREA)
    mh, mw = m.shape
    giro = rng.uniform(0, 360) if rng.random() < 0.6 else 0.0
    diag = int(math.hypot(mh, mw)) + 8
    lienzo = np.zeros((diag, diag), np.uint8)
    oy, ox = (diag - mh) // 2, (diag - mw) // 2
    lienzo[oy:oy + mh, ox:ox + mw] = m
    if giro:
        lienzo = cv2.warpAffine(lienzo, cv2.getRotationMatrix2D((diag / 2, diag / 2), giro, 1.0), (diag, diag), flags=cv2.INTER_CUBIC)
    ys, xs = np.nonzero(lienzo > 40)
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    lienzo = lienzo[by0:by1, bx0:bx1]
    h2, w2 = lienzo.shape
    if parcial:
        lado = rng.choice("lrtb")
        corte = rng.uniform(0.18, 0.42)
        px = {"l": -int(corte * w2), "r": W - int((1 - corte) * w2)}.get(lado, rng.randint(80, W - w2 - 80))
        py = {"t": -int(corte * h2), "b": H - int((1 - corte) * h2)}.get(lado, rng.randint(200, H - h2 - 120))
    else:
        px, py = rng.randint(60, W - w2 - 60), rng.randint(200, H - h2 - 120)
    alfa = ss._textura(rn, lienzo, desvaida)
    if desvaida:
        alfa = alfa * rng.uniform(0.40, 0.65)
    a_pag = np.zeros((H, W), np.float32)
    x0, y0, x1, y1 = max(0, px), max(0, py), min(W, px + w2), min(H, py + h2)
    a_pag[y0:y1, x0:x1] = alfa[y0 - py:y1 - py, x0 - px:x1 - px]
    out = base * (1 - a_pag[..., None]) + base * (np.array({**TINTAS, **TINTA_NEGRA}[tinta], np.float32) / 255.0) * a_pag[..., None]
    if rng.random() < 0.6:                     # firma encima
        fl = Image.new("L", (W, H), 0)
        ss._firma(rng, fl, (max(0, px) + 0.05 * w2, max(0, py) + 0.35 * h2, min(W, px + w2) - 0.05 * w2, max(0, py) + 0.75 * h2), 255, 150)
        fa = (np.asarray(fl).astype(np.float32) / 255.0)[..., None] * 0.9
        out = out * (1 - fa) + np.array((30, 40, 120), np.float32) * fa * 0.6 + out * fa * 0.4
    cx, cy = px + diag / 2 - bx0 - 0.5, py + diag / 2 - by0 - 0.5
    ka = seg["r_ext_px"]
    kb = ka * (mh / mw) if forma == "ovalado" else ka
    v = {"caja": [int(x0), int(y0), int(x1), int(y1)], "forma": forma, "tinta": tinta, "giro": round(giro, 1), "estilo": estilo,
         "desvaida": desvaida, "parcial": parcial, **seg,
         "geom": {"centro": [round(float(cx), 2), round(float(cy), 2)], "ejes": [round(ka, 2), round(float(kb), 2)],
                  "angulo_cv": round(float(-giro) % 180, 2)}}
    v["texto"] = " ".join([seg[k] for k in ("arco_sup", "arco_inf", "arco_2") if seg.get(k)] + seg["centro"])
    return out, v


def generar(salida: Path, base_sem: int, por_celda: int, solo_negra: bool = False) -> list[dict]:
    salida.mkdir(parents=True, exist_ok=True)
    meta, k = [], 0
    for estilo in ESTILOS:
        for tinta in (TINTA_NEGRA if solo_negra else TINTAS):
            for forma in ("circular", "ovalado"):
                for j in range(por_celda):
                    sem = base_sem + k
                    rng, rn = random.Random(sem), np.random.default_rng(sem)
                    desvaida = j % 2 == 1
                    parcial = (k % 5 == 4)
                    im = np.asarray(_pagina(rng)).astype(np.float32)
                    out, v = _un_sello(rng, rn, im, estilo, tinta, forma, desvaida, parcial)
                    img = np.clip(out, 0, 255).astype(np.uint8)[..., ::-1].copy()
                    img = cv2.GaussianBlur(img, (0, 0), rng.choice([0.6, 1.0, 1.4]))
                    img = np.clip(img.astype(np.float32) + rn.normal(0, rng.choice([3, 6]), img.shape), 0, 255).astype(np.uint8)
                    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.choice([55, 70, 85])])[1], cv2.IMREAD_COLOR)
                    nombre = f"a{k:04d}.png"
                    (salida / nombre).write_bytes(cv2.imencode(".png", img)[1].tobytes())
                    meta.append({"id": nombre, "dpi": 150, "nivel": "degradado" if desvaida else "limpio", "sellos": [v]})
                    k += 1
    (salida / "verdad.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--semilla-base", type=int, default=75000)
    ap.add_argument("--por-celda", type=int, default=3)
    ap.add_argument("--solo-negra", action="store_true")
    a = ap.parse_args()
    m = generar(a.salida, a.semilla_base, a.por_celda, a.solo_negra)
    print(f"{len(m)} páginas, {sum(len(p['sellos']) for p in m)} sellos en {a.salida}")
