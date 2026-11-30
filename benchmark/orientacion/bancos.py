"""Genera los bancos SINTETICOS de orientacion (b, c, d) y el manifiesto de los cinco bancos.

Uso: python benchmark/orientacion/bancos.py DIRECTORIO_SALIDA [--n-gt 12]

Bancos (todo sintetico con PIL, salvo (a) que gira paginas del corpus GT fase0 y (e) que lee los casos13):
  a  paginas GT giradas 0/90/180/270 (texto de verdad = .txt del corpus)
  b  paginas derechas con 3-4 lineas a 180 (palabras de verdad por grupo)
  c  tablas con texto vertical en celdas, 90 horario y 90 antihorario
  d  paginas mixtas: tabla apaisada pegada girada, nota al margen girada, sello inclinado
  e  casos reales (benchmark/validacion/casos13), solo falsas alarmas: no hay verdad

El manifiesto lista por pagina: clave, banco, ruta y ``grupos`` {nombre: [palabras]} con las palabras (seudo-palabras
sin tildes, casi unicas) cuya lectura se mide por recall. La orientacion esperada de (a) va en ``giro``.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RAIZ = Path(__file__).resolve().parent.parent.parent
CORPUS = RAIZ / "benchmark" / "fase0" / "corpus"
FUENTES = ["arial.ttf", "calibri.ttf", "cour.ttf", "arialbd.ttf"]
SILABAS = ["ba", "be", "bi", "bo", "ca", "co", "cu", "da", "de", "di", "fa", "fe", "ga", "go", "la", "le", "li", "lo",
           "ma", "me", "mi", "mo", "na", "ne", "ni", "no", "pa", "pe", "po", "ra", "re", "ri", "ro", "sa", "se", "si",
           "so", "ta", "te", "ti", "to", "va", "ve", "vi", "za", "zo", "tran", "cion", "mente", "dor", "sur", "ment"]


def palabra(rng: random.Random) -> str:
    return "".join(rng.choice(SILABAS) for _ in range(rng.randint(2, 3)))


def linea_texto(rng: random.Random, n: int) -> list[str]:
    return [palabra(rng) if rng.random() < 0.85 else str(rng.randint(100, 99999)) for _ in range(n)]


def tira(texto: str, tam: int, fuente: str, ancho_min: int = 0) -> Image.Image:
    f = ImageFont.truetype(f"C:/Windows/Fonts/{fuente}", tam)
    caja = f.getbbox(texto)
    w, h = max(caja[2] + 16, ancho_min), tam + 18
    im = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(im).text((8, 4), texto, fill=(20, 20, 20), font=f)
    return im


def girar_img(im: Image.Image, grados: int) -> Image.Image:
    """grados HORARIOS aplicados a la imagen."""
    return {0: im, 90: im.transpose(Image.ROTATE_270), 180: im.transpose(Image.ROTATE_180),
            270: im.transpose(Image.ROTATE_90)}[grados]


def lienzo() -> Image.Image:
    return Image.new("RGB", (1654, 2339), "white")


def pagina_lineas(rng, n_lineas=24, volteadas=()) -> tuple[Image.Image, dict]:
    pag = lienzo()
    fuente = rng.choice(FUENTES[:2])
    tam = rng.choice([32, 36, 40])
    y = 160
    grupos = {"normal": [], "rotado": []}
    for i in range(n_lineas):
        pals = linea_texto(rng, rng.randint(6, 9))
        t = tira(" ".join(pals), tam, fuente)
        if i in volteadas:
            t = girar_img(t, 180)
            grupos["rotado"] += pals
        else:
            grupos["normal"] += pals
        pag.paste(t, (150, y))
        y += tam + 44
    return pag, grupos


def tabla_horizontal(rng, filas, cols, tam=30, ancho_col=380, alto_fila=70) -> tuple[Image.Image, list[str]]:
    w, h = cols * ancho_col + 1, filas * alto_fila + 1
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    pals = []
    for r in range(filas + 1):
        d.line([(0, r * alto_fila), (w, r * alto_fila)], fill=(0, 0, 0), width=2)
    for c in range(cols + 1):
        d.line([(c * ancho_col, 0), (c * ancho_col, h)], fill=(0, 0, 0), width=2)
    for r in range(filas):
        for c in range(cols):
            t = " ".join(linea_texto(rng, 2))
            pals += t.split()
            im.paste(tira(t, tam, "arial.ttf"), (c * ancho_col + 8, r * alto_fila + 14))
    return im, pals


def banco_c(rng, i: int, sentido: int) -> tuple[Image.Image, dict]:
    """Tabla 5 filas x 3 columnas; la primera columna lleva texto vertical (sentido: 90 antihorario | 270 horario)."""
    pag = lienzo()
    ancho_c = [330, 520, 520]
    alto_f = 330
    x0, y0 = 150, 250
    d = ImageDraw.Draw(pag)
    n = 5
    for r in range(n + 1):
        d.line([(x0, y0 + r * alto_f), (x0 + sum(ancho_c), y0 + r * alto_f)], fill=0, width=3)
    xs = [x0]
    for a in ancho_c:
        xs.append(xs[-1] + a)
    for x in xs:
        d.line([(x, y0), (x, y0 + n * alto_f)], fill=0, width=3)
    grupos = {"vertical": [], "horizontal": []}
    for r in range(n):
        pals = linea_texto(rng, 2)
        t = tira(" ".join(pals), 36, "arial.ttf")
        # sentido 90: la imagen se gira 90 antihorario (texto sube); 270: horario (texto baja)
        tv = t.transpose(Image.ROTATE_90) if sentido == 90 else t.transpose(Image.ROTATE_270)
        pag.paste(tv, (xs[0] + (ancho_c[0] - tv.width) // 2, y0 + r * alto_f + (alto_f - tv.height) // 2))
        grupos["vertical"] += pals
        for c in (1, 2):
            ph = linea_texto(rng, 2)
            th = tira(" ".join(ph), 34, "arial.ttf")
            pag.paste(th, (xs[c] + 16, y0 + r * alto_f + alto_f // 2 - 20))
            grupos["horizontal"] += ph
    return pag, grupos


def banco_d(rng, i: int) -> tuple[Image.Image, dict]:
    pag = lienzo()
    grupos = {"normal": [], "tabla": [], "margen": [], "sello": []}
    y = 150
    for _ in range(6):
        pals = linea_texto(rng, 8)
        pag.paste(tira(" ".join(pals), 36, "arial.ttf"), (250, y))
        grupos["normal"] += pals
        y += 80
    # tabla apaisada: se dibuja horizontal (1250 de ancho x 4 filas) y se pega girada 90 en un sentido al azar
    tab, pals = tabla_horizontal(rng, 6, 3, ancho_col=410, alto_fila=90)
    sentido = rng.choice([90, 270])
    tab = girar_img(tab, sentido)
    pag.paste(tab, (250, y + 40))
    grupos["tabla"] = pals
    # nota al margen girada 90 (antihorario) en el borde izquierdo
    nota = linea_texto(rng, 5)
    tn = tira(" ".join(nota), 32, "arial.ttf").transpose(Image.ROTATE_90)
    pag.paste(tn, (70, 900))
    grupos["margen"] = nota
    # sello rectangular inclinado 25 grados abajo a la derecha
    ps = linea_texto(rng, 2)
    sel = Image.new("RGB", (520, 150), "white")
    ds = ImageDraw.Draw(sel)
    ds.rectangle([3, 3, 516, 146], outline=(170, 30, 30), width=5)
    ds.text((30, 45), " ".join(ps), fill=(170, 30, 30), font=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 50))
    sel = sel.rotate(25, expand=True, fillcolor=(255, 255, 255))
    pag.paste(sel, (1000, 1950))
    grupos["sello"] = ps
    return pag, grupos


def guardar(im: Image.Image, ruta: Path, degradar: bool, rng: random.Random):
    a = np.asarray(im)
    if degradar:
        a = cv2.GaussianBlur(a, (0, 0), 0.7)
        a = np.clip(a.astype(np.float32) + np.random.default_rng(rng.randint(0, 9999)).normal(0, 6, a.shape),
                    0, 255).astype(np.uint8)
    cv2.imencode(".png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))[1].tofile(str(ruta))


def girar_np(img, grados, rng):
    ang = float(rng.uniform(-1.5, 1.5))
    h, w = img.shape[:2]
    img = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0), (w, h), borderValue=(255, 255, 255))
    r = np.random.default_rng(rng.randint(0, 9999)).normal(0, 6, img.shape)
    img = np.clip(img.astype(np.float32) + r, 0, 255).astype(np.uint8)
    cod = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(img, cod[grados]) if grados else img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("salida", type=Path)
    ap.add_argument("--n-gt", type=int, default=12)
    ap.add_argument("--n-sint", type=int, default=16)
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261018)
    man = []

    ids = sorted({p.name.split("__")[0] for p in (CORPUS / "imagenes").glob("*__limpia.png")})
    elegidos = [(i, e) for i in ids for e in ("limpia", "media")]
    elegidos = elegidos[:: max(1, len(elegidos) // (a.n_gt * 2))][: a.n_gt * 2]
    for gid, est in elegidos:
        base = cv2.imdecode(np.fromfile(str(CORPUS / "imagenes" / f"{gid}__{est}.png"), np.uint8), cv2.IMREAD_COLOR)
        for g in (0, 90, 180, 270):
            ruta = a.salida / f"a_{gid}_{est}_{g}.png"
            cv2.imencode(".png", girar_np(base, g, rng))[1].tofile(str(ruta))
            man.append({"clave": ruta.stem, "banco": "a", "ruta": str(ruta), "giro": g, "estrato": est,
                        "gt": str(CORPUS / "gt" / f"{gid}.txt")})
    for i in range(a.n_sint):
        pag, gr = pagina_lineas(rng, volteadas=set(rng.sample(range(24), rng.choice([3, 4]))))
        ruta = a.salida / f"b_{i:02d}.png"
        guardar(pag, ruta, i % 2 == 1, rng)
        man.append({"clave": ruta.stem, "banco": "b", "ruta": str(ruta), "grupos": gr})
    for i in range(a.n_sint):
        sentido = 90 if i % 2 == 0 else 270
        pag, gr = banco_c(rng, i, sentido)
        ruta = a.salida / f"c_{i:02d}_{sentido}.png"
        guardar(pag, ruta, i % 4 >= 2, rng)
        man.append({"clave": ruta.stem, "banco": "c", "ruta": str(ruta), "grupos": gr, "sentido": sentido})
    for i in range(a.n_sint):
        pag, gr = banco_d(rng, i)
        ruta = a.salida / f"d_{i:02d}.png"
        guardar(pag, ruta, i % 2 == 1, rng)
        man.append({"clave": ruta.stem, "banco": "d", "ruta": str(ruta), "grupos": gr})
    # documento sintetico real de Word con texto girado en celda (benchmark/word_excel): 3 celdas verticales
    wx = RAIZ / "benchmark" / "validacion" / "word_excel_sintetico"
    if (wx / "verdad" / "giro_celda.json").exists():
        pals = [w["t"] for w in json.loads((wx / "verdad" / "giro_celda.json").read_text(encoding="utf-8"))["paginas"][0]["palabras"]]
        vert = ["Norte", "Sur", "Este"]
        for var, ext in (("limpio", "png"), ("deg", "jpg")):
            ruta = wx / "img" / f"giro_celda_{var}.{ext}"
            man.append({"clave": f"c_giro_celda_{var}", "banco": "c", "ruta": str(ruta), "sentido": 90,
                        "grupos": {"vertical": vert, "horizontal": [w for w in pals if w not in vert]}})
    for p in sorted((RAIZ / "benchmark" / "validacion" / "casos13").rglob("*.png")):
        if "_evidencia" in p.parts:
            continue
        man.append({"clave": "e_" + p.parent.name[:2] + p.stem, "banco": "e", "ruta": str(p)})
    (a.salida / "manifiesto.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    from collections import Counter
    print(dict(Counter(m["banco"] for m in man)))


if __name__ == "__main__":
    main()
