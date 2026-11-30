"""Verificación de las firmas visuales ( la zona del rotulo termina antes del rotulo vecino de la misma fila).

Generador PROPIO centrado en el caso del cambio: filas con 1, 2 o 3 bloques (rotulo + linea + firma) lado a lado,
bloques firmados junto a vacios, rotulos largos, rotulos vecinos con desnivel, firmas anchas que casi tocan al vecino.
Semillas 120000+ (las 110000-113999 las uso la quinta verificacion; las 120000+ de casillas no tocan firmas).

  firmas_vecinos.py gen --salida DIR [--n 60] [--base 120000]
  firmas_vecinos.py run --raiz RAIZ --datos DIR --salida out.json     (RAIZ = worktree del commit a medir)
  firmas_vecinos.py tabla --rutas a.json b.json --nombres antes despues
La verdad es el tipo de bloque (firmado / no firmado); el emparejamiento rotulo-bloque es por posicion.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROT_BASE = ["Firma", "Firma y sello", "Firmado por"]
ROT_EXTRA = ["Vo.Bo.", "Elaboró", "Firma del representante legal", "Firma autorizada del contratista",
             "Responsable de la revisión"]
ROT_EXTRA_ENV = ["Vo.Bo.", "Elaboró", "Responsable de la revisión"]   # los demas contienen "firma" (rotulo generico)
ROT_LARGOS = ["Firma del representante legal", "Firma autorizada del contratista"]
IMPR = ["calibri.ttf", "georgia.ttf", "candara.ttf", "corbel.ttf", "constan.ttf", "pala.ttf", "trebuc.ttf", "framd.ttf"]
TINTAS = [(15, 15, 15), (25, 40, 130), (40, 40, 40), (110, 25, 25), (0, 0, 90)]
POS = ["f_rub_corta", "f_rub_larga", "f_onda", "f_espiral", "f_florete"]
NEG = ["n_vacio"] * 6 + ["n_x_casilla", "n_folio", "n_fecha"]      # vacio domina: es el caso del cambio


def _f(n, t):
    return ImageFont.truetype(f"C:/Windows/Fonts/{n}", max(8, int(t)))


def _linea(d, pts, tinta, g):
    d.line(pts, fill=tinta, width=max(1, int(g)), joint="curve")


def _marca(d, rng, kind, x, y, w, h, tinta, g):
    if kind == "f_rub_corta":
        pts = [(x, y + h * .9), (x + w * .15, y), (x + w * .3, y + h), (x + w * .45, y + h * .1), (x + w * .6, y + h * .8),
               (x + w * .8, y + h * .5), (x + w, y + h * .6)]
        _linea(d, pts, tinta, g)
    elif kind == "f_rub_larga":
        pts = [(x + w * i / 299 + h * .35 * math.sin(11 * i / 299 * math.pi),
                y + h * .5 + h * .4 * math.sin(5 * i / 299 * math.pi + 1) * math.cos(3 * i / 299) + rng.uniform(-.8, .8))
               for i in range(300)]
        _linea(d, pts, tinta, g)
        _linea(d, [(x + w * .1, y + h * .95), (x + w * 1.0, y + h * .8)], tinta, max(1, g - 1))
    elif kind == "f_onda":
        pts = [(x + w * i / 160, y + h / 2 + h * .35 * math.sin(i / 160 * rng.uniform(5, 9) * math.pi) * (1 - .4 * i / 160)
                + rng.uniform(-1, 1)) for i in range(161)]
        _linea(d, pts, tinta, g)
    elif kind == "f_espiral":
        pts = []
        for i in range(240):
            t = i / 239
            r = h * (.15 + .35 * t)
            pts.append((x + w * t + r * math.cos(7 * math.pi * t), y + h / 2 + r * math.sin(7 * math.pi * t)))
        _linea(d, pts, tinta, g)
    elif kind == "f_florete":
        pts = [(x, y + h), (x + w * .1, y), (x + w * .2, y + h), (x + w * .5, y + h * .3)]
        pts += [(x + w * (.5 + .5 * i / 30), y + h * (.3 + .6 * math.sin(i / 30 * math.pi))) for i in range(31)]
        _linea(d, pts, tinta, g)


def bloque(d, rng, x0, yl, ancho_slot, kind, tinta, L, esc, rotulos):
    """Rotulo en (x0, yl) dentro de un ancho de columna; devuelve (rotulo, x del final de la marca)."""
    rot = rng.choice(rotulos)
    fr = _f(rng.choice(IMPR), L)
    d.text((x0, yl), rot, fill=(0, 0, 0), font=fr)
    rw = d.textlength(rot, font=fr)
    xm = x0 + rw + L * rng.uniform(1.0, 2.0)
    base = yl + L * 1.15
    libre = max(L * 3.0, x0 + ancho_slot - xm)               # espacio que la columna le deja a la marca
    if rng.random() < .8:
        d.line([(xm - L * .3, base), (xm + min(libre * .9, L * 14), base)], fill=(0, 0, 0), width=max(1, int(esc)))
    g = max(2, int(rng.uniform(2, 4.5) * esc))
    hm = L * rng.uniform(2.2, 3.6)
    wm = min(libre * rng.uniform(.55, .95), L * rng.uniform(5, 12))
    if kind in POS:
        _marca(d, rng, kind, xm, base - hm, wm, hm, tinta, g)
    elif kind == "n_x_casilla":
        s = hm * .7
        d.rectangle([xm, base - s, xm + s, base], outline=(0, 0, 0), width=max(1, int(esc)))
        if rng.random() < .6:
            _linea(d, [(xm + s * .2, base - s * .8), (xm + s * .8, base - s * .2)], (0, 0, 0), g)
            _linea(d, [(xm + s * .8, base - s * .8), (xm + s * .2, base - s * .2)], (0, 0, 0), g)
    elif kind == "n_folio":
        d.text((xm, base - hm * .7 * 1.05), str(rng.randint(1, 999)), fill=(0, 0, 0), font=_f(rng.choice(IMPR), hm * .7 * 1.15))
    elif kind == "n_fecha":
        d.text((xm, base - hm * .5 * 1.05), "%02d/%02d/2026" % (rng.randint(1, 28), rng.randint(1, 12)), fill=(0, 0, 0),
               font=_f(rng.choice(IMPR), hm * .5 * 1.15))
    return rot


def pagina(sem):
    rng = random.Random(sem)
    esc = rng.uniform(.8, 1.35)
    W, H = int(1700 * esc), int(2200 * esc)
    img = Image.new("RGB", (W, H), rng.choice([(255, 255, 255), (250, 247, 238), (244, 244, 244)]))
    d = ImageDraw.Draw(img)
    L = int(rng.uniform(20, 32) * esc)
    margen = int(rng.uniform(90, 160) * esc)
    verdad = []
    paso = int(rng.uniform(250, 320) * esc)
    y = int(rng.uniform(180, 280) * esc)
    ncol_pag = rng.choice([1, 2, 2, 3, 3])
    while y + paso < H:
        ncol = ncol_pag if rng.random() < .8 else rng.choice([1, 2, 3])
        slot = (W - 2 * margen) / ncol
        gris = rng.choice(["mix", "mix", "pares"])
        for c in range(ncol):
            if gris == "pares":
                kind = rng.choice(POS) if c % 2 == 0 else "n_vacio"       # firmado junto a vacio, siempre
            else:
                kind = rng.choice(POS) if rng.random() < .45 else rng.choice(NEG)
            largos = rng.random() < .3 and ncol <= 2
            rotulos = ROT_LARGOS if largos else (ROT_BASE + ROT_EXTRA_ENV)
            dy = int(rng.uniform(-.5, .9) * L) if rng.random() < .3 else 0   # vecino algo desnivelado
            x0 = int(margen + c * slot + rng.uniform(0, .06) * slot)
            yl = y + dy
            tinta = rng.choice(TINTAS)
            rot = bloque(d, rng, x0, yl, slot, kind, tinta, L, esc, rotulos)
            verdad.append({"kind": kind, "firmada": kind in POS, "rotulo": rot, "ncol": ncol, "col": c, "x0": x0,
                           "yc": yl + L * .6, "vacio_junto_a_firmado": False})
        fila = verdad[-ncol:]
        hay_f = any(v["firmada"] for v in fila)
        for v in fila:
            v["vacio_junto_a_firmado"] = (not v["firmada"]) and hay_f and v["kind"] == "n_vacio"
        y += paso
    im = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    modo = sem % 4
    if modo == 1:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(.7, 1.3))
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(50, 75)])[1], 1)
    elif modo == 2:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-.8, .8), 1)
        im = cv2.warpAffine(im, M, (W, H), borderValue=(255, 255, 255))
        im = np.clip(im.astype(np.float32) + np.random.default_rng(sem).normal(0, 9, im.shape), 0, 255).astype(np.uint8)
    elif modo == 3:
        im = cv2.resize(im, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA)
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 1)
        im = cv2.resize(im, (W, H))
    return im, verdad


def gen(salida, n, base):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    meta = []
    for i in range(n):
        sem = base + i
        im, ver = pagina(sem)
        cv2.imencode(".png", im)[1].tofile(str(salida / f"g{sem}.png"))
        meta.append({"sem": sem, "verdad": ver})
    (salida / "verdad.json").write_text(json.dumps(meta))


def run(raiz, datos, salida):
    sys.path.insert(0, str(Path(raiz)))
    os.environ.setdefault("LEGERE_MODELOS", str(Path(__file__).resolve().parents[2] / "modelos"))
    import legereocr
    assert str(Path(raiz).resolve()).lower() in str(Path(legereocr.__file__).resolve()).lower(), legereocr.__file__
    os.environ["LEGERE_ROTULOS_FIRMA"] = "|".join(ROT_EXTRA_ENV)
    from legereocr import Legere
    leg = Legere(firmas_visuales=True, sellos=True)
    datos = Path(datos)
    meta = json.loads((datos / "verdad.json").read_text())
    filas = []
    for m in meta:
        ruta = datos / f"g{m['sem']}.png"
        doc = leg.analizar(ruta, relaciones=False)
        pg = doc.paginas[0]
        im = cv2.imdecode(np.fromfile(str(ruta), np.uint8), 1)
        k = pg.ancho / im.shape[1]
        rot = (pg.diagnostico.get("firmas_visuales") or {}).get("rotulos", [])
        for j, v in enumerate(m["verdad"]):
            mejor, dm = None, 1e9
            for r in rot:
                dd = abs((r["caja"][1] + r["caja"][3]) / 2 / k - v["yc"]) + abs(r["caja"][0] / k - v["x0"]) * .3
                if dd < dm:
                    dm, mejor = dd, r
            est = mejor["estado"] if mejor is not None and dm < 45 else "sin_rotulo"
            filas.append({"sem": m["sem"], "j": j, "kind": v["kind"], "firmada": v["firmada"], "ncol": v["ncol"],
                          "vj": v["vacio_junto_a_firmado"], "largo": v["rotulo"] in ROT_LARGOS, "estado": est})
        print(".", end="", flush=True)
    Path(salida).write_text(json.dumps(filas))
    print()


def _pr(si, ver):
    tp = int((si & ver).sum())
    return tp / max(1, int(si.sum())), tp / max(1, int(ver.sum()))


def tabla(rutas, nombres):
    R = [json.loads(Path(r).read_text()) for r in rutas]
    for X in R[1:]:
        assert [(r["sem"], r["j"]) for r in X] == [(r["sem"], r["j"]) for r in R[0]]
    ver = np.array([r["firmada"] for r in R[0]])
    sems = np.array([r["sem"] for r in R[0]])
    ncol = np.array([r["ncol"] for r in R[0]])
    vj = np.array([r["vj"] for r in R[0]])
    largo = np.array([r["largo"] for r in R[0]])
    S = [np.array([r["estado"] == "si" for r in X]) for X in R]
    A = [np.array([r["estado"] in ("si", "dudoso") for r in X]) for X in R]
    u = np.unique(sems)
    por_pag = [np.where(sems == s)[0] for s in u]
    rng = np.random.default_rng(7)
    boots = [np.concatenate([por_pag[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(2000)]

    def ci(f):
        v = [f(ix) for ix in boots]
        return f"[{np.percentile(v, 2.5):+.3f},{np.percentile(v, 97.5):+.3f}]"

    print(f"{len(u)} paginas, {len(ver)} bloques: {int(ver.sum())} firmados, {int((~ver).sum())} no firmados "
          f"({int(vj.sum())} vacios junto a firmado)")
    for nom, s, a, X in zip(nombres, S, A, R):
        p, r = _pr(s, ver)
        print(f"{nom}: P(si)={p:.3f} ({int((s & ver).sum())}/{int(s.sum())}) IC95 P {ci(lambda ix, s=s: _pr(s[ix], ver[ix])[0])} "
              f"R(si)={r:.3f} IC95 {ci(lambda ix, s=s: _pr(s[ix], ver[ix])[1])} | R(si|dudoso)={_pr(a, ver)[1]:.3f} "
              f"| si en no firmados={int((s & ~ver).sum())}/{int((~ver).sum())} | si en vacio junto a firmado={int((s & vj).sum())}/{int(vj.sum())} "
              f"| sin_rotulo={sum(x['estado'] == 'sin_rotulo' for x in X)}")
        print("   estados firmados:", dict(Counter(x["estado"] for x in X if x["firmada"])), "| no firmados:",
              dict(Counter(x["estado"] for x in X if not x["firmada"])))
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            f_p = lambda ix: _pr(S[b][ix], ver[ix])[0] - _pr(S[a][ix], ver[ix])[0]
            f_r = lambda ix: _pr(S[b][ix], ver[ix])[1] - _pr(S[a][ix], ver[ix])[1]
            f_f = lambda ix: ((S[b][ix] & ~ver[ix]).sum() - (S[a][ix] & ~ver[ix]).sum()) / max(1, (~ver[ix]).sum())
            allx = np.arange(len(ver))
            print(f"{nombres[b]} - {nombres[a]}: dP={f_p(allx):+.3f} IC95 {ci(f_p)}; dR={f_r(allx):+.3f} IC95 {ci(f_r)}; "
                  f"d(falsos si / no firmados)={f_f(allx):+.4f} IC95 {ci(f_f)}")
    print("alerta (si|dudoso): falsa alarma = no firmados en alerta / no firmados; recall de alerta sobre firmados")
    for a in range(len(S)):
        fa = lambda ix, a=a: (A[a][ix] & ~ver[ix]).sum() / max(1, (~ver[ix]).sum())
        ra = lambda ix, a=a: (A[a][ix] & ver[ix]).sum() / max(1, ver[ix].sum())
        allx = np.arange(len(ver))
        print(f"  {nombres[a]}: falsa alarma={fa(allx):.3f} IC95 {ci(fa)}; recall de alerta={ra(allx):.3f} IC95 {ci(ra)}")
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            dfa = lambda ix: (A[b][ix] & ~ver[ix]).sum() / max(1, (~ver[ix]).sum()) - (A[a][ix] & ~ver[ix]).sum() / max(1, (~ver[ix]).sum())
            dra = lambda ix: (A[b][ix] & ver[ix]).sum() / max(1, ver[ix].sum()) - (A[a][ix] & ver[ix]).sum() / max(1, ver[ix].sum())
            allx = np.arange(len(ver))
            print(f"  {nombres[b]} - {nombres[a]}: d falsa alarma={dfa(allx):+.3f} IC95 {ci(dfa)}; d recall de alerta={dra(allx):+.3f} IC95 {ci(dra)}")
    for nom_g, mk in [("1 columna", ncol == 1), ("2 columnas", ncol == 2), ("3 columnas", ncol == 3), ("rotulo largo", largo)]:
        print(f"  [{nom_g}] n={int(mk.sum())}, firmados={int((mk & ver).sum())}: " + " / ".join(
            f"{nom} P={_pr(s[mk], ver[mk])[0]:.3f} R={_pr(s[mk], ver[mk])[1]:.3f} falsos={int((s[mk] & ~ver[mk]).sum())}"
            for nom, s in zip(nombres, S)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    ap.add_argument("--salida")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--base", type=int, default=120000)
    ap.add_argument("--raiz")
    ap.add_argument("--datos")
    ap.add_argument("--rutas", nargs="*")
    ap.add_argument("--nombres", nargs="*")
    a = ap.parse_args()
    if a.modo == "gen":
        gen(a.salida, a.n, a.base)
    elif a.modo == "run":
        run(a.raiz, a.datos, a.salida)
    else:
        tabla(a.rutas, a.nombres)
