"""Comparar documentos: falsos positivos por causa y filtros (semillas 130000+).

Banco nuevo (no reusa semillas de v2/v4):
- reales: paginas del corpus real (SOLO LECTURA, ruta por LEGERE_CORPUS_REAL, carpetas separadas por «;») elegidas de
  atras hacia adelante; la edicion y los cuatro pares (nativo-vs-escaneo editado, idem limpio, nativo-vs-escaneo sin
  cambios, escaneo-vs-escaneo sin cambios) son los de v4_comparar. Todo queda FUERA del repo (carpeta de datos).
- sinteticas con ediciones (cifra, palabra, quitado, agregado).
- benignas: dos versiones del mismo texto que difieren SOLO en algo que no es un cambio (reflujo de lineas, guion de
  fin de renglon, formato de cifras con miles/decimales, escaneo ruidoso). Todo `cambio` ahi es falso y la causa se conoce.

  comparar_fp.py gen --salida DIR [--reales 40] [--sinteticas 24] [--benignas 12]
  comparar_fp.py ocr --raiz RAIZ --datos DIR            (una sola lectura OCR por PDF, cache en pickle)
  comparar_fp.py medir --raiz RAIZ --datos DIR --variante base --salida out.json
  comparar_fp.py stats a.json [b.json ...] [--mitad 0|1]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "verificacion" / "expediente"))
import v4_comparar as v4                                      # noqa: E402  (helpers de pagina real y de degradado)

SEM = int(os.environ.get("COMPARAR_FP_SEMILLA", "130000"))
PALS = v4.PALS + ("contrato obra suministro garantia interventoria acta liquidacion cronograma presupuesto anexo "
                  "modificacion adicion prorroga supervision entregable informe").split()
KINDS_BENIGNO = ("reflujo", "guion", "formato_cifras", "ruido")


def _corpus():
    rutas = [p for p in os.environ.get("LEGERE_CORPUS_REAL", "").split(";") if p]
    if not rutas:
        raise SystemExit("defina LEGERE_CORPUS_REAL (carpetas con PDFs reales, separadas por «;»)")
    return sorted(p for c in rutas for p in Path(c).rglob("*.pdf"))


def _parrafos(rng, n=5):
    out = []
    for _ in range(n):
        ws = []
        for _ in range(rng.randint(40, 70)):
            r = rng.random()
            if r < .08:
                ws.append(str(rng.randint(1000, 9_999_999)))
            elif r < .12:
                ws.append(f"{rng.randint(1, 999)}{rng.choice([',', '.'])}{rng.randint(10, 99)}")
            else:
                ws.append(rng.choice(PALS))
        out.append(ws)
    return out


def _agrupar(n: str, sep: str) -> str:
    return f"{int(n):,}".replace(",", sep) if n.isdigit() and len(n) > 3 else n


def _formato(ws, rng, variante):
    """Reescribe las cifras: A sin miles, B con miles `.` o `,` y decimal contrario."""
    out = []
    for w in ws:
        if w.isdigit() and len(w) > 3:
            out.append(_agrupar(w, "." if variante == "b1" else ","))
        elif variante in ("b1", "b2") and len(w) >= 4 and w[:-3].isdigit() and w[-3] in ",." and w[-2:].isdigit() and len(w) <= 6:
            out.append(w[:-3] + ("," if variante == "b1" else ".") + w[-2:])
        else:
            out.append(w)
    return out


def _pintar(parrafos, fuente, ancho_px, guionar=False):
    f = ImageFont.truetype(f"C:/Windows/Fonts/{fuente}", 30)
    im = Image.new("RGB", (1654, 2339), "white")
    d = ImageDraw.Draw(im)
    y = 140
    for ws in parrafos:
        linea = ""
        for w in ws:
            prueba = (linea + " " + w).strip()
            if d.textlength(prueba, font=f) <= ancho_px:
                linea = prueba
                continue
            if guionar and len(w) >= 8 and w.isalpha():
                for k in range(len(w) - 3, 2, -1):
                    if d.textlength((linea + " " + w[:k] + "-").strip(), font=f) <= ancho_px:
                        d.text((140, y), (linea + " " + w[:k] + "-").strip(), font=f, fill=(10, 10, 10))
                        y += 46
                        linea = w[k:]
                        break
                else:
                    d.text((140, y), linea, font=f, fill=(10, 10, 10))
                    y += 46
                    linea = w
            else:
                d.text((140, y), linea, font=f, fill=(10, 10, 10))
                y += 46
                linea = w
        if linea:
            d.text((140, y), linea, font=f, fill=(10, 10, 10))
            y += 46
        y += 30
    return im


def pagina_benigna(rng, fuente, kind):
    par = _parrafos(rng)
    if kind == "reflujo":
        return _pintar(par, fuente, 1380), _pintar(par, fuente, 1010), "limpio", "limpio"
    if kind == "guion":
        return _pintar(par, fuente, 1380), _pintar(par, fuente, 900, guionar=True), "limpio", "limpio"
    if kind == "formato_cifras":
        var = rng.choice(["b1", "b2"])
        return _pintar(par, fuente, 1380), _pintar([_formato(p, rng, var) for p in par], fuente, 1380), "limpio", "limpio"
    return _pintar(par, fuente, 1380), _pintar(par, fuente, 1380), "limpio", "fuerte"        # ruido


def gen(salida, n_reales, n_sint, n_ben):
    import pypdfium2 as pdfium
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    pdfs = _corpus()
    rng = random.Random(SEM)
    rng.shuffle(pdfs)
    meta, k = [], 0
    for ruta in pdfs:
        if k >= n_reales:
            break
        try:
            src = pdfium.PdfDocument(str(ruta))
            eleg = None
            for i in range(min(len(src), 12) - 1, -1, -1):             # de atras hacia adelante
                p, n = v4.palabras_pagina(src[i])
                if 250 <= len(p) <= 900 and n > 1200:
                    eleg = i
                    break
            if eleg is None:
                src.close()
                continue
            nuevo = pdfium.PdfDocument.new()
            nuevo.import_pages(src, [eleg])
            nuevo.save(str(salida / f"r{k}_a.pdf"))
            pg = src[eleg]
            alto = pg.get_height()
            palabras, _ = v4.palabras_pagina(pg)
            base = pg.render(scale=v4.ESC).to_pil().convert("RGB")
            ed_img = base.copy()
            ed = v4.editar_real(ed_img, palabras, alto, rng)
            v4.guardar(v4.degradar(ed_img, rng, "media"), salida / f"r{k}_b.pdf")
            v4.guardar(v4.degradar(ed_img, rng, "limpio"), salida / f"r{k}_b0.pdf")
            v4.guardar(v4.degradar(base, rng, "media"), salida / f"r{k}_c.pdf")
            v4.guardar(v4.degradar(base, rng, "fuerte"), salida / f"r{k}_d.pdf")
            meta.append({"id": f"r{k}", "tipo": "real", "ed": ed})
            src.close()
            k += 1
        except Exception as e:                                        # noqa: BLE001
            print("saltada:", type(e).__name__)
    fuentes = ["georgia.ttf", "calibri.ttf", "segoeui.ttf", "arial.ttf", "cambria.ttc"]
    for s in range(n_sint):
        r = random.Random(SEM + 1000 + s)
        A, B, ed = v4.pagina_sintetica(r, fuentes[s % 5], True)
        v4.guardar(v4.degradar(A, r, "limpio"), salida / f"s{s}_a.pdf")
        v4.guardar(v4.degradar(B, r, "media"), salida / f"s{s}_b.pdf")
        v4.guardar(v4.degradar(A, r, "media"), salida / f"s{s}_c.pdf")
        v4.guardar(v4.degradar(A, r, "fuerte"), salida / f"s{s}_d.pdf")
        meta.append({"id": f"s{s}", "tipo": "sint", "ed": ed})
    for kind in KINDS_BENIGNO:
        for s in range(n_ben):
            r = random.Random(SEM + 2000 + 100 * KINDS_BENIGNO.index(kind) + s)
            A, B, na, nb = pagina_benigna(r, fuentes[s % 5], kind)
            v4.guardar(v4.degradar(A, r, na), salida / f"b_{kind}{s}_a.pdf")
            v4.guardar(v4.degradar(B, r, nb if kind == "ruido" else "media"), salida / f"b_{kind}{s}_b.pdf")
            meta.append({"id": f"b_{kind}{s}", "tipo": "benigna", "kind": kind, "ed": []})
    (salida / "meta.json").write_text(json.dumps(meta))
    print("reales", k, "sinteticas", n_sint, "benignas", n_ben * len(KINDS_BENIGNO))


def _legere(raiz):
    sys.path.insert(0, str(Path(raiz)))
    os.environ.setdefault("LEGERE_MODELOS", str(AQUI.parents[1] / "modelos"))
    import legereocr
    assert str(Path(raiz).resolve()).lower() in str(Path(legereocr.__file__).resolve()).lower(), legereocr.__file__
    return legereocr


def ocr(raiz, datos):
    _legere(raiz)
    from legereocr import Legere
    leg = Legere()
    datos = Path(datos)
    (datos / "cache").mkdir(exist_ok=True)
    for pdf in sorted(datos.glob("*.pdf")):
        c = datos / "cache" / (pdf.stem + ".pkl")
        if not c.exists():
            c.write_bytes(pickle.dumps(leg.analizar(str(pdf))))
        print(".", end="", flush=True)
    print()


def ocr2(raiz, datos):
    """Segunda lectura de los escaneos (perfil distinto) para el filtro de persistencia entre dos lecturas."""
    _legere(raiz)
    from legereocr import Legere
    leg = Legere(perfil="minimo")
    datos = Path(datos)
    (datos / "cache2").mkdir(exist_ok=True)
    for pdf in sorted(datos.glob("*.pdf")):
        if pdf.stem.endswith("_a") and not pdf.stem.startswith("b_"):
            continue                                                  # el nativo (o el limpio de referencia) no se relee
        c = datos / "cache2" / (pdf.stem + ".pkl")
        if not c.exists():
            c.write_bytes(pickle.dumps(leg.analizar(str(pdf))))
        print(".", end="", flush=True)
    print()


PARES = {"ed_escaneo": ("a", "b"), "ed_limpio": ("a", "b0"), "sc_nat_esc": ("a", "c"), "sc_esc_esc": ("c", "d")}


def medir(raiz, datos, variante, salida):
    _legere(raiz)
    from legereocr import comparar as cmpm
    datos = Path(datos)
    meta = json.loads((datos / "meta.json").read_text())
    docs = {}

    def doc(i, x):
        if (i, x) not in docs:
            docs[(i, x)] = pickle.loads((datos / "cache" / f"{i}_{x}.pkl").read_bytes())
        return docs[(i, x)]

    res = []
    for m in meta:
        i, ed = m["id"], m["ed"]
        pares = {"ben": ("a", "b")} if m["tipo"] == "benigna" else dict(PARES)
        if m["tipo"] == "sint":
            pares.pop("ed_limpio")
        reg = {"id": i, "tipo": m["tipo"], "kind": m.get("kind"), "ed": [e["tipo"] for e in ed], "pares": {}}
        for par, (x, y) in pares.items():
            tinta = cmpm.TintaArchivos(datos / f"{i}_{x}.pdf", datos / f"{i}_{y}.pdf") if os.environ.get("COMPARAR_FP_TINTA") else None
            comp = cmpm.comparar_documentos(doc(i, x), doc(i, y), tinta=tinta)
            comp = aplicar_variante(variante, comp, doc(i, x), doc(i, y), datos, i, x, y)
            difs = []
            cub = {}
            for d in comp.diferencias:
                e = v4.explica(d, ed) if par.startswith("ed") else None
                if d.estado == "cambio" and e is not None:
                    cub[e] = 1
                lado, dd = (d.b, doc(i, y)) if d.b and d.b.texto else (d.a, doc(i, x))
                yf = None
                if lado and lado.ubicaciones:
                    u = lado.ubicaciones[0]
                    alto = dd.paginas[u["pagina"]].alto or 0
                    yf = round((u["caja"][1] + u["caja"][3]) / 2 / alto, 3) if alto else None
                difs.append({"y": yf, "nw": len((lado.texto if lado else "").split()),
                             "tipo": d.tipo, "estado": d.estado, "conf": round(d.confianza, 3), "e": e,
                             "a": d.a.texto[:120] if d.a else "", "b": d.b.texto[:120] if d.b else ""})
            reg["pares"][par] = {"difs": difs, "hit": sorted(cub)}
        res.append(reg)
        print(".", end="", flush=True)
    Path(salida).write_text(json.dumps(res))
    print()


def aplicar_variante(variante, comp, doc_a, doc_b, datos, i, x, y):
    if variante == "base":
        return comp
    from comparar_variantes import VARIANTES
    return VARIANTES[variante](comp, doc_a, doc_b, datos, i, x, y)


def _boot_pag(filas, f, rng, B=2000):
    v = []
    for _ in range(B):
        idx = rng.integers(0, len(filas), len(filas))
        v.append(f([filas[k] for k in idx]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def _filas(R, sub, par, mitad):
    sel = [r for r in R if r["tipo"] == sub and par in r["pares"]]
    if mitad is not None:
        sel = [r for k, r in enumerate(sel) if k % 2 == mitad]
    return sel


def _falsos(r, par):
    return sum(1 for d in r["pares"][par]["difs"] if d["estado"] == "cambio" and d["e"] is None)


def _aciertos(r, par):
    return len(r["pares"][par]["hit"])


def stats(rutas, mitad=None):
    """Una linea por variante y subconjunto; deltas pareados por pagina contra la primera variante."""
    R = [json.loads(Path(r).read_text()) for r in rutas]
    rng = np.random.default_rng(11)
    plan = (("real", ("ed_escaneo", "ed_limpio", "sc_nat_esc", "sc_esc_esc")), ("sint", ("ed_escaneo", "sc_nat_esc", "sc_esc_esc")),
            ("benigna", ("ben",)))
    for sub, pares in plan:
        for par in pares:
            ed = par.startswith("ed")
            for k, X in enumerate(R):
                fl = _filas(X, sub, par, mitad)
                if not fl:
                    continue
                if ed:
                    def pr(f):
                        h = sum(_aciertos(r, par) for r in f)
                        return h / max(1, h + sum(_falsos(r, par) for r in f))

                    def rc(f):
                        return sum(_aciertos(r, par) for r in f) / max(1, sum(len(r["ed"]) for r in f))
                    lo, hi = _boot_pag(fl, pr, rng)
                    rl, rh = _boot_pag(fl, rc, rng)
                    print(f"{sub:8s} {par:11s} v{k} pags={len(fl)} precision={pr(fl):.3f} [{lo:.3f},{hi:.3f}] "
                          f"recall={rc(fl):.3f} [{rl:.3f},{rh:.3f}] falsos={sum(_falsos(r, par) for r in fl)}")
                else:
                    def cam(r):
                        return sum(1 for d in r["pares"][par]["difs"] if d["estado"] == "cambio")
                    fp = lambda f: sum(cam(r) for r in f) / max(1, len(f))
                    lo, hi = _boot_pag(fl, fp, rng)
                    extra = ""
                    if sub == "benigna":
                        extra = " " + ", ".join(f"{kk}={sum(cam(r) for r in fl if r['kind'] == kk)}" for kk in sorted({r['kind'] for r in fl}))
                    print(f"{sub:8s} {par:11s} v{k} pags={len(fl)} falsos/pag={fp(fl):.2f} [{lo:.2f},{hi:.2f}]{extra}")
            for k in range(1, len(R)):
                A, B = _filas(R[0], sub, par, mitad), _filas(R[k], sub, par, mitad)
                if not A:
                    continue
                n = len(A)
                if ed:
                    fa = [_falsos(B[i], par) - _falsos(A[i], par) for i in range(n)]
                else:
                    c = lambda r: sum(1 for d in r["pares"][par]["difs"] if d["estado"] == "cambio")
                    fa = [c(B[i]) - c(A[i]) for i in range(n)]
                ha = [(_aciertos(B[i], par) - _aciertos(A[i], par)) if ed else 0 for i in range(n)]
                bf = [np.mean(np.array(fa)[rng.integers(0, n, n)]) for _ in range(2000)]
                bh = [np.mean(np.array(ha)[rng.integers(0, n, n)]) for _ in range(2000)]
                print(f"      v{k}-v0: dfalsos/pag={np.mean(fa):+.2f} [{np.percentile(bf, 2.5):+.2f},{np.percentile(bf, 97.5):+.2f}]"
                      + (f"; daciertos/pag={np.mean(ha):+.2f} [{np.percentile(bh, 2.5):+.2f},{np.percentile(bh, 97.5):+.2f}]" if ed else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    ap.add_argument("x", nargs="*")
    ap.add_argument("--salida")
    ap.add_argument("--raiz")
    ap.add_argument("--datos")
    ap.add_argument("--variante", default="base")
    ap.add_argument("--mitad")
    ap.add_argument("--reales", type=int, default=40)
    ap.add_argument("--sinteticas", type=int, default=24)
    ap.add_argument("--benignas", type=int, default=12)
    a = ap.parse_args()
    if a.modo == "gen":
        gen(a.salida, a.reales, a.sinteticas, a.benignas)
    elif a.modo == "ocr":
        ocr(a.raiz, a.datos)
    elif a.modo == "ocr2":
        ocr2(a.raiz, a.datos)
    elif a.modo == "medir":
        medir(a.raiz, a.datos, a.variante, a.salida)
    else:
        stats(a.x, None if a.mitad is None else int(a.mitad))
