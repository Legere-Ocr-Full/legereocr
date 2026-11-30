"""E0 del ítem 14: ¿dónde caen los falsos de nativo contra escaneo? Dentro de una caja de imagen del PDF nativo, dentro
de un trazado vectorial denso, o en otro sitio. Solo CONTEOS (nada de texto de las páginas reales).

  comparar_fp_geom.py e0 --datos DIR [--raiz RAIZ]

Cada falso (estado «cambio» sin explicación en el par de edición, o cualquier «cambio» en los pares sin cambios) se
ubica con su caja en el lado donde hay texto, normalizada a fracción de página, y se prueba contra las cajas de imagen
y de trazado de la página del PDF nativo (`rN_a.pdf`).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import comparar_fp as fp                                            # noqa: E402


def cajas_pdf(ruta, indice=0):
    """(imágenes, trazados) de la página en fracciones de página (x0, y0, x1, y1), origen arriba-izquierda."""
    from legereocr.ingesta import pdf as ip
    doc = ip._abrir(Path(ruta))
    try:
        pg = doc[indice]
        ancho, alto = pg.get_size()
        imgs, rutas = [], []
        for obj in pg.get_objects(filter=(ip.pdfium_c.FPDF_PAGEOBJ_IMAGE, ip.pdfium_c.FPDF_PAGEOBJ_PATH)):
            try:
                x0, y0, x1, y1 = ip.caja_visual(pg, *obj.get_bounds())
            except Exception:                                       # noqa: BLE001
                continue
            c = (max(0.0, x0 / ancho), max(0.0, y0 / alto), min(1.0, x1 / ancho), min(1.0, y1 / alto))
            if c[2] <= c[0] or c[3] <= c[1]:
                continue
            (imgs if obj.type == ip.pdfium_c.FPDF_PAGEOBJ_IMAGE else rutas).append(c)
        return imgs, rutas
    finally:
        doc.close()


def _dentro(c, cajas, margen=0.0):
    cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
    return any(b[0] - margen <= cx <= b[2] + margen and b[1] - margen <= cy <= b[3] + margen for b in cajas)


def _solapa(c, cajas, minimo=0.5):
    """Fracción del área de c cubierta por la unión aproximada (suma acotada) de cajas."""
    ar = (c[2] - c[0]) * (c[3] - c[1])
    if ar <= 0:
        return 0.0
    cub = 0.0
    for b in cajas:
        w = min(c[2], b[2]) - max(c[0], b[0])
        h = min(c[3], b[3]) - max(c[1], b[1])
        if w > 0 and h > 0:
            cub += w * h
    return min(1.0, cub / ar)


def e0(datos, raiz):
    fp._legere(raiz)
    from legereocr import comparar as cmpm
    datos = Path(datos)
    meta = json.loads((datos / "meta.json").read_text())
    tot = Counter()
    por_par = {}
    for m in meta:
        if m["tipo"] != "real":
            continue
        i = m["id"]
        imgs, rutas = cajas_pdf(datos / f"{i}_a.pdf")
        # trazados «densos»: mayores que una raya de tabla (ambos lados > 1.5 % de la página)
        rutas_g = [r for r in rutas if (r[2] - r[0]) > 0.015 and (r[3] - r[1]) > 0.015]
        docs = {x: pickle.loads((datos / "cache" / f"{i}_{x}.pkl").read_bytes()) for x in ("a", "b", "b0", "c", "d")}
        for par, (x, y) in fp.PARES.items():
            if par == "sc_esc_esc":
                continue
            comp = cmpm.comparar_documentos(docs[x], docs[y])
            for d in comp.diferencias:
                if d.estado != "cambio":
                    continue
                e = fp.v4.explica(d, m["ed"]) if par.startswith("ed") else None
                if e is not None:
                    continue
                lado, dd = (d.b, docs[y]) if d.b and d.b.texto else (d.a, docs[x])
                if not lado or not lado.ubicaciones:
                    cat = "sin_ubicacion"
                else:
                    u = lado.ubicaciones[0]
                    pg = dd.paginas[u["pagina"]]
                    c = (u["caja"][0] / pg.ancho, u["caja"][1] / pg.alto, u["caja"][2] / pg.ancho, u["caja"][3] / pg.alto)
                    if _dentro(c, imgs):
                        cat = "imagen"
                    elif _dentro(c, imgs, 0.02):
                        cat = "imagen_margen2%"
                    elif _dentro(c, rutas_g):
                        cat = "trazado"
                    else:
                        cat = "otro"
                    cat = f"{d.tipo}:{cat}"
                tot[(par, cat)] += 1
        por_par[i] = (len(imgs), len(rutas), len(rutas_g))
    print("paginas reales", len(por_par), "con imagen", sum(1 for v in por_par.values() if v[0]),
          "con trazado denso", sum(1 for v in por_par.values() if v[2]))
    res = {}
    for (par, cat), n in sorted(tot.items()):
        res.setdefault(par, {})[cat] = n
    for par, d in res.items():
        print(par, sum(d.values()), dict(sorted(d.items())))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    ap.add_argument("--datos")
    ap.add_argument("--raiz", default=".")
    a = ap.parse_args()
    e0(a.datos, a.raiz)
