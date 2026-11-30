"""Banco SINTETICO con verdad para `legereocr/salidas/fuentes_id.py` y su medicion.

Paginas y tickets dibujados con fuentes DEL paquete (verdad = esa cara) y con fuentes del sistema que NO estan
en el paquete (se leen de la carpeta de fuentes de Windows solo para medir; verdad = su clon metrico o la mas
parecida, fijada en SISTEMA_VERDAD antes de medir). Texto inventado; cajas de palabra = tinta con jitter de 1 px.

Uso:  LEGERE_FUENTES_DIR=<carpeta del paquete> python benchmark/fuentes/medir.py --salida r.json [--n-cond 4] [--sin-h2]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))
from legereocr.salidas import fuentes_id as FI  # noqa: E402

PALABRAS = ("acuerdo proyecto resultado analisis metodo informe sistema proceso cantidad valor periodo entrega "
            "revision documento articulo seccion tabla figura modelo datos medida prueba muestra control fecha "
            "nombre direccion telefono total subtotal descripcion unidad precio contrato servicio objeto plazo "
            "the results method system process value report section table figure model data measure sample "
            "control date name address price unit service object term review evaluation approach training "
            "network layer output input feature error accuracy baseline paper study Maria Jose Pedro Bogota "
            "Medellin Colombia Garcia Rodriguez Martinez Lopez Universidad Facultad Ingenieria").split()

# Verdad de las fuentes del sistema (definida ANTES de medir): (archivos R,B,I,BI), (familia del paquete mas parecida)
SISTEMA_VERDAD = {
    "Arial": (("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"), "Liberation Sans"),
    "Times New Roman": (("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"), "Liberation Serif"),
    "Courier New": (("cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf"), "Liberation Mono"),
    "Calibri": (("calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf"), "Carlito"),
    "Cambria": (("cambria.ttc", "cambriab.ttf", "cambriai.ttf", "cambriaz.ttf"), "Caladea"),
    "Georgia": (("georgia.ttf", "georgiab.ttf", "georgiai.ttf", "georgiaz.ttf"), "Gelasio"),
    "Segoe UI": (("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf"), "Selawik"),
    "Verdana": (("verdana.ttf", "verdanab.ttf", "verdanai.ttf", "verdanaz.ttf"), "DejaVu Sans"),
    "Tahoma": (("tahoma.ttf", "tahomabd.ttf", None, None), "Selawik"),
    "Consolas": (("consola.ttf", "consolab.ttf", "consolai.ttf", "consolaz.ttf"), "Inconsolata"),
    "Trebuchet MS": (("trebuc.ttf", "trebucbd.ttf", "trebucit.ttf", "trebucbi.ttf"), "Fira Sans"),
}
PAQUETE_40 = ("Liberation Sans|Liberation Serif|Liberation Mono|Carlito|Caladea|Gelasio|Selawik|DejaVu Sans|DejaVu Serif|"
              "DejaVu Sans Mono|EB Garamond|TeX Gyre Heros|TeX Gyre Termes|TeX Gyre Cursor|TeX Gyre Pagella|TeX Gyre Bonum|"
              "TeX Gyre Schola|TeX Gyre Adventor|TeX Gyre Chorus|Roboto|Open Sans|Lato|Montserrat|Source Sans 3|"
              "Source Serif 4|PT Sans|PT Serif|Merriweather|Noto Sans|Noto Serif|Raleway|Nunito|Ubuntu|IBM Plex Sans|"
              "IBM Plex Mono|Roboto Mono|Inconsolata|VT323|Share Tech Mono|Courier Prime").split("|")
CONDICIONES = [  # dpi, pt, desenfoque, ruido, jpeg, perspectiva
    dict(nombre="150dpi_jpeg", dpi=150, pt=10, blur=0.0, ruido=0, jpeg=70, persp=False),
    dict(nombre="200dpi_blur", dpi=200, pt=11, blur=0.8, ruido=4, jpeg=0, persp=False),
    dict(nombre="300dpi_ruido", dpi=300, pt=9, blur=0.0, ruido=8, jpeg=0, persp=False),
    dict(nombre="foto_persp", dpi=150, pt=12, blur=0.7, ruido=3, jpeg=40, persp=True),
]


def _palabra(rng, ticket):
    r = rng.random()
    if ticket:
        if r < 0.35:
            return f"{rng.randint(1, 999)},{rng.randint(0, 999):03d}.{rng.randint(0, 99):02d}"
        return rng.choice(PALABRAS).upper()
    if r < 0.08:
        return f"{rng.randint(1, 9999)}"
    w = rng.choice(PALABRAS)
    return w.capitalize() if r < 0.2 else w


def generar(cara_fuente, tam_px, cond, ticket, semilla, lineas=14):
    """Devuelve (gris uint8, palabras [dict texto, caja, conf], lineas [dict texto, ancho_real], escala)."""
    rng = random.Random(semilla)
    dpi = cond["dpi"]
    W, H = int(8.27 * dpi), int(2.0 * tam_px * lineas / 1.0 + 0.6 * dpi)
    f = cara_fuente(tam_px)
    bg, ink = (235, 30) if ticket else (255, 0)
    pagina = Image.new("L", (W, H), bg)
    d = ImageDraw.Draw(pagina)
    mar = int(0.8 * dpi)
    inter = 1.35 * tam_px
    esp = f.getlength(" ")
    palabras, lins = [], []
    y = mar + tam_px
    for _ in range(lineas):
        x = mar
        ws = []
        while True:
            t = _palabra(rng, ticket)
            w = f.getlength(t)
            if x + w > W - mar:
                break
            ws.append((t, x, w))
            x += w + esp
        if len(ws) < 3:
            continue
        ini, fin = None, None
        for t, x0, w in ws:
            d.text((x0, y), t, fill=ink, font=f, anchor="ls")
        yy = int(y)
        a = np.asarray(pagina)
        cajas = []
        for t, x0, w in ws:
            sl = a[int(yy - 1.1 * tam_px):int(yy + 0.45 * tam_px), int(x0) - 1:int(x0 + w) + 2]
            m = np.abs(sl.astype(np.int16) - bg) > 90
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            c = (int(x0) - 1 + xs.min(), int(yy - 1.1 * tam_px) + ys.min(), int(x0) - 1 + xs.max() + 1, int(yy - 1.1 * tam_px) + ys.max() + 1)
            cajas.append((t, c))
        if len(cajas) < 3:
            continue
        for t, c in cajas:
            palabras.append(dict(texto=t, caja=list(c), conf=0.97 if rng.random() > 0.05 else 0.6, linea=len(lins)))
        lins.append(dict(texto=" ".join(t for t, _ in cajas), ancho=cajas[-1][1][2] - cajas[0][1][0],
                         x0=cajas[0][1][0], x1=cajas[-1][1][2], y=cajas[0][1][1]))
        y += inter
    img = np.asarray(pagina).copy()
    img = img[: int(y + tam_px)]
    # degradaciones
    M = None
    if cond["persp"]:
        h, w = img.shape
        dx, dy = 0.025 * w, 0.015 * h
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[dx, dy * 0.3], [w - dx * 0.4, 0], [w, h - dy], [0, h]])
        M = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, M, (w, h), borderValue=int(bg))
    if cond["blur"] > 0:
        img = cv2.GaussianBlur(img, (0, 0), cond["blur"])
    if cond["ruido"]:
        r = np.random.RandomState(semilla)
        img = np.clip(img.astype(np.float32) + r.normal(0, cond["ruido"], img.shape), 0, 255).astype(np.uint8)
    if cond["jpeg"]:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, cond["jpeg"]])[1], cv2.IMREAD_GRAYSCALE)
    for p in palabras:
        x0, y0, x1, y1 = p["caja"]
        if M is not None:
            pts = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), M)[0]
            x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
        j = [rng.uniform(-1, 1) for _ in range(4)]
        p["caja"] = [x0 + j[0] - 1, y0 + j[1] - 1, x1 + j[2] + 1, y1 + j[3] + 1]
    for ln in lins:
        if M is not None:
            pts = cv2.perspectiveTransform(np.float32([[[ln["x0"], ln["y"]], [ln["x1"], ln["y"]]]]), M)[0]
            ln["ancho"] = float(pts[1, 0] - pts[0, 0])
    return img, palabras, lins


def error_lineas(cat, f_idx, palabras, lins, em=None):
    """Ancho de renglon predicho con la cara f_idx (tamano del em ajustado a las palabras de la pagina) vs real."""
    u = FI._utiles([FI.Palabra(p["texto"], tuple(p["caja"]), p["conf"]) for p in palabras], 3, 0.8)
    if len(u) < 4:
        return []
    w = np.array([palabras[i]["caja"][2] - palabras[i]["caja"][0] for i in u], np.float32)
    pred = FI._prediccion(cat, [palabras[i]["texto"] for i in u])[f_idx]
    ok = np.isfinite(pred)
    if ok.sum() < 3:
        return []
    s, c0 = FI.ajuste_em(cat, f_idx, [FI.Palabra(p["texto"], tuple(p["caja"]), p["conf"]) for p in palabras], u)
    out = []
    adv, lsb, rsb = cat.adv[f_idx], cat.lsb[f_idx], cat.rsb[f_idx]
    for ln in lins:
        t = ln["texto"]
        if any(c not in FI._IDX for c in t) or len(t) < 8:
            continue
        a = sum(adv[FI._IDX[c]] for c in t) - lsb[FI._IDX[t[0]]] - rsb[FI._IDX[t[-1]]]
        out.append((a * s / FI._UNIDAD + c0 - ln["ancho"]) / ln["ancho"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="resultados_fuentesid.json")
    ap.add_argument("--n-cond", type=int, default=4)
    ap.add_argument("--sin-h2", action="store_true")
    ap.add_argument("--n-h2", type=int, default=None, help="H2 solo sobre las n mejores de H1 (defecto: las 25)")
    ap.add_argument("--max-pal", type=int, default=30, help="palabras de H2")
    ap.add_argument("--fam-h2", type=int, default=5, help="familias de H1 cuyos otros estilos entran a H2")
    ap.add_argument("--solo", default=None, help="subconjunto de verdades separado por |")
    ap.add_argument("--paneles", default=None, help="carpeta donde guardar las imagenes de cada pagina (opcional)")
    a = ap.parse_args()
    raiz = os.environ["LEGERE_FUENTES_DIR"]
    cat = FI.cargar_catalogo(raiz, cache=os.environ.get("LEGERE_FUENTES_CACHE") or None)
    grupos = cat.grupos_equivalentes()
    win = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    verdades = []
    for fam in PAQUETE_40:
        for est in ("R", "B", "I", "BI"):
            i = cat.por_id.get(f"{fam}|{est}")
            if i is not None:
                verdades.append(dict(nombre=fam, tipo="paquete", estilo=est, cara=i, fuente=cat.caras[i].fuente))
    for nombre, (archs, clon) in SISTEMA_VERDAD.items():
        for k, est in enumerate(("R", "B", "I", "BI")):
            if archs[k] is None or not (win / archs[k]).exists():
                continue
            i = cat.por_id.get(f"{clon}|{est}")
            if i is None:
                continue
            ruta = str(win / archs[k])
            verdades.append(dict(nombre=nombre, tipo="sistema", estilo=est, cara=i,
                                 fuente=(lambda t, r=ruta: ImageFont.truetype(r, t, layout_engine=FI._BASICO))))
    sel = set(a.solo.split("|")) if a.solo else None
    rng = random.Random(7)
    por_nombre: dict = {}
    for v in verdades:
        por_nombre.setdefault(v["nombre"], []).append(v)
    filas = []
    base = {"serif": cat.por_id["Liberation Serif|R"], "sans": cat.por_id["Liberation Sans|R"], "mono": cat.por_id["Liberation Mono|R"]}
    cache_f = {}
    for nombre, vs in por_nombre.items():
        if sel and nombre not in sel:
            continue
        for ci, cond in enumerate(CONDICIONES[: a.n_cond]):
            # estilo: R casi siempre; B o I en 1 de cada 4 condiciones si existen
            est = "R" if ci % 4 in (0, 1) else rng.choice([x["estilo"] for x in vs if x["estilo"] != "R"] or ["R"])
            v = next(x for x in vs if x["estilo"] == est)
            cara = cat.caras[v["cara"]]
            ticket = cara.clase == "mono" and ci % 2 == 1
            cond2 = dict(cond)
            if ticket:
                cond2.update(dpi=150, pt=8.5)
            tam = cond2["pt"] * cond2["dpi"] / 72
            img, pal, lins = generar(v["fuente"], tam, cond2, ticket, 1000 * ci + len(filas))
            P = [FI.Palabra(p["texto"], tuple(p["caja"]), p["conf"]) for p in pal]
            t0 = time.perf_counter()
            h1 = FI.filtro_anchos(cat, P)
            t1 = time.perf_counter() - t0
            t0 = time.perf_counter()
            r = FI.identificar(cat, P, img, h2=not a.sin_h2, cache_f=cache_f, n_h2=a.n_h2, max_palabras=a.max_pal, familias_h2=a.fam_h2)
            t12 = time.perf_counter() - t0
            fila = dict(nombre=nombre, tipo=v["tipo"], cond=cond["nombre"], ticket=ticket, verdad=cara.id, clase=cara.clase,
                        estilo=est, n_palabras=len(pal), t_h1=t1, t_h1h2=t12, h1=r["h1"][:3])
            fila["gv"] = int(grupos[v["cara"]])
            fila["h1_all"], fila["h2_all"], fila["h2n_all"] = r["h1"], r["h2"], r.get("h2_ncc", [])
            for etiqueta, rk in (("h1", r["h1"]), ("h2", r["h2"]), ("fin", r.get("final") or [])):
                if not rk:
                    continue
                ids = [cat.por_id[x[0]] for x in rk]
                fila[etiqueta + "_top1"] = rk[0][0]
                fila[etiqueta + "_ok1"] = ids[0] == v["cara"]
                fila[etiqueta + "_ok3"] = v["cara"] in ids[:3]
                fila[etiqueta + "_eq1"] = grupos[ids[0]] == grupos[v["cara"]]
                fila[etiqueta + "_eq3"] = any(grupos[i] == grupos[v["cara"]] for i in ids[:3])
                fila[etiqueta + "_clase"] = cat.caras[ids[0]].clase == cara.clase
                fila[etiqueta + "_fam1"] = cat.caras[ids[0]].familia == cara.familia
                fila[etiqueta + "_fam3"] = cara.familia in {cat.caras[i].familia for i in ids[:3]}
                fila[etiqueta + "_estilo"] = cat.caras[ids[0]].estilo == est
            ident = cat.por_id[(r.get("final") or r["h1"])[0][0]] if (r.get("final") or r["h1"]) else None
            if ident is not None:
                fila["err_ident"] = error_lineas(cat, ident, pal, lins)
            fila["err_hoy"] = error_lineas(cat, base[cara.clase], pal, lins)  # clase VERDADERA (optimista para hoy)
            fila["err_hoy_clase_ident"] = error_lineas(cat, base[cat.caras[ident].clase], pal, lins) if ident is not None else []
            fila["err_verdad"] = error_lineas(cat, v["cara"], pal, lins) if v["tipo"] == "paquete" else None
            filas.append(fila)
            if a.paneles:
                Path(a.paneles).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(a.paneles) / f"{len(filas):03d}_{nombre.replace(' ', '_')}_{cond['nombre']}.png"), img)
                json.dump(dict(palabras=pal, lineas=lins, fila={k: v for k, v in fila.items() if not isinstance(v, (list, np.ndarray))}),
                          open(Path(a.paneles) / f"{len(filas):03d}_{nombre.replace(chr(32), chr(95))}_{cond[chr(110)+chr(111)+chr(109)+chr(98)+chr(114)+chr(101)]}.json", "w"), default=float)
            print(len(filas), nombre, cond["nombre"], est, fila.get("h1_top1"), fila.get("h2_top1"), f"{t12:.1f}s", flush=True)
            Path(a.salida).write_text(json.dumps(filas, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
