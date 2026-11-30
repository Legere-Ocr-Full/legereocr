"""Paneles: recorte del original | render con la fuente identificada | render con la de hoy (Times/Arial/Courier).
Uso: LEGERE_FUENTES_DIR=... python paneles.py <carpeta con imagenes+json de medir.py --paneles> <salida> [n]"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw
RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))
from legereocr.salidas import fuentes_id as FI
cat = FI.cargar_catalogo(os.environ["LEGERE_FUENTES_DIR"], cache=os.environ.get("LEGERE_FUENTES_CACHE") or None)
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
js = sorted(src.glob("*.json"))
filas = [(p, json.load(open(p))) for p in js]
def elegir():
    out = []
    tk = [x for x in filas if x[1]["fila"]["ticket"]][:3]
    sis = [x for x in filas if x[1]["fila"]["tipo"] == "sistema" and not x[1]["fila"]["ticket"]]
    sis = [sis[3], sis[17]] if len(sis) > 18 else sis[:2]
    mal = [x for x in filas if not x[1]["fila"].get("fin_ok1")]
    bien = [x for x in filas if x[1]["fila"].get("fin_ok1") and x[1]["fila"]["tipo"] == "paquete" and not x[1]["fila"]["ticket"]]
    out = tk + sis + mal[::max(1, len(mal)//3)][:3] + bien[::max(1, len(bien)//2)][:2]
    return out[: int(sys.argv[3]) if len(sys.argv) > 3 else 10]
def linea(face_i, texto, x0, anc, ancho_px, alto):
    c = cat.caras[face_i]
    s, pad = FI.ajuste_em(cat, face_i, [FI.Palabra(p["texto"], tuple(p["caja"]), 1.0) for p in D["palabras"]])
    f = c.fuente(s)
    im = Image.new("L", (ancho_px, alto), 255); ImageDraw.Draw(im).text((x0, alto * 0.7), texto, fill=0, font=f, anchor="ls")
    return np.asarray(im), s
for p, D in elegir():
    img = cv2.imread(str(p.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
    fi = D["fila"]; ver = fi["verdad"]; ident = fi.get("fin_top1") or fi.get("h1_top1")
    cl = fi["clase"]; hoy = {"serif": "Liberation Serif|R", "sans": "Liberation Sans|R", "mono": "Liberation Mono|R"}[cl]
    if ident not in cat.por_id: continue
    L = D["lineas"][:3]
    y0 = int(min(l["y"] for l in L)) - 8
    alto_l = int(max(14, (D["lineas"][1]["y"] - D["lineas"][0]["y"]) if len(D["lineas"]) > 1 else 40))
    y1 = y0 + alto_l * 3
    W = img.shape[1]; x0 = max(0, int(L[0]["x0"]) - 10)
    orig = img[y0:y1, x0:W - 10]
    filas_im = [orig]
    for fid in (cat.por_id[ident], cat.por_id[hoy]):
        ims = []
        for l in L:
            im, s = linea(fid, l["texto"], 10, 0, orig.shape[1], alto_l)
            ims.append(im)
        filas_im.append(np.vstack(ims)[: orig.shape[0]])
    h = min(a.shape[0] for a in filas_im)
    panel = np.vstack([a[:h] for a in filas_im[:1]] + [np.full((4, orig.shape[1]), 128, np.uint8)] + [a[:h] for a in filas_im[1:2]] +
                      [np.full((4, orig.shape[1]), 128, np.uint8)] + [a[:h] for a in filas_im[2:]])
    out = dst / (p.stem + ".png")
    cv2.imwrite(str(out), panel)
    print(out.name, "| verdad", ver, "| identificada", ident, "| hoy", hoy)
