r"""Laboratorio del arco (oct-2026): descompone el error de los sellos redondos y mide oráculos y variantes de lectura.

    python -I benchmark\sellos\arco_lab.py correr DIR VARIANTE [VARIANTE...] --salida out.json [--max N]
    python -I benchmark\sellos\arco_lab.py puntuar out.json [out2.json ...]

DIR = carpeta con ``verdad.json`` de ``sintetico_sellos.py`` (con ``geom``) o de ``generar_sellos_arco.py``.
Solo sellos circulares y ovalados. Puntúa por ZONA (arco: arco_sup+arco_inf; centro) con CER de bolsa de
palabras (``medir.costo_bolsa``); lo no hallado cuenta 1.0. Variantes ``o_*`` usan la geometría de la VERDAD.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))
from medir import _iou, _norm, costo_bolsa  # noqa: E402
from legereocr import sellos as S  # noqa: E402
import arco_variantes as V  # noqa: E402


def cargar(d: Path):
    meta = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
    for p in meta:
        img = cv2.imdecode(np.fromfile(str(d / p["id"]), np.uint8), cv2.IMREAD_COLOR)
        yield p, img


def cand_verdad(v: dict) -> S.Candidato:
    g = v["geom"]
    a, b = g["ejes"]
    forma = "circular" if abs(a - b) < 1.5 else "ovalado"
    return S.Candidato(forma, tuple(v["caja"]), tuple(g["centro"]), (max(a, b), min(a, b)), g["angulo_cv"], v["tinta"] != "negra")


def correr(d: Path, variantes: list[str], salida: Path, maximo: int | None, loc: str = "nuevo"):
    from legereocr.api import Legere
    lg = Legere()
    motores = lg._asegurar_motores()
    motores[0].detectar(np.full((64, 256, 3), 255, np.uint8))
    filas = []
    for p, img in list(cargar(d))[:maximo]:
        vs = [v for v in p["sellos"] if v["forma"] != "rectangular"]
        if not vs:
            continue
        t0 = time.perf_counter()
        cands = S.localizar_sellos(img, tenue=False) if loc == "viejo" else S.localizar_sellos(img, dudosos=True, tenue=True)
        t_loc = time.perf_counter() - t0
        for v in vs:
            mejor, mc = 0.0, None
            for c in cands:
                i = _iou(v["caja"], c.caja)
                if i > mejor:
                    mejor, mc = i, c
            fila = {"id": p["id"], "dpi": p.get("dpi"), "nivel": p.get("nivel"), "forma": v["forma"], "tinta": v["tinta"],
                    "giro": v["giro"], "firma": v.get("con_firma"), "estilo": v.get("estilo"), "parcial": v.get("parcial"),
                    "desvaida": v.get("desvaida"),
                    "arco": " ".join(x for x in (v.get("arco_sup"), v.get("arco_inf"), v.get("arco_2")) if x),
                    "centro": " ".join(v.get("centro", [])), "hallado": mejor >= 0.3, "res": {}}
            if mc is not None and mejor >= 0.3:
                g = v["geom"]
                fila["geo"] = {"dc": math.hypot(mc.centro[0] - g["centro"][0], mc.centro[1] - g["centro"][1]),
                               "ra": mc.ejes[0] / g["ejes"][0], "rb": mc.ejes[1] / min(g["ejes"]),
                               "ang": (mc.angulo - g["angulo_cv"] + 90) % 180 - 90, "R": g["ejes"][0]}
            for nombre in variantes:
                fn = V.VARIANTES[nombre]
                if nombre.startswith("o"):
                    cand = cand_verdad(v)
                elif mejor >= 0.3:
                    cand = mc
                else:
                    continue
                t1 = time.perf_counter()
                try:
                    lineas = fn(img, cand, motores, v)
                except Exception as e:  # noqa: BLE001
                    lineas = [("ERROR " + repr(e)[:80], 0.0, "arco")]
                fila["res"][nombre + ("@viejo" if loc == "viejo" else "")] = {"lineas": [list(l) for l in lineas], "s": round(time.perf_counter() - t1, 3)}
            filas.append(fila)
        print(p["id"], len(vs), f"loc {t_loc:.1f}s", flush=True)
    salida.write_text(json.dumps(filas, ensure_ascii=False), encoding="utf-8")


def puntuar_variante(filas, nombre: str, filtro=None):
    acc = {"arco": [0, 0], "centro": [0, 0], "todo": [0, 0]}
    n = 0
    for f in filas:
        if filtro and not filtro(f):
            continue
        r = f["res"].get(nombre) or {"lineas": []}
        pa = " ".join(t for t, c, z in r["lineas"] if z == "arco")
        pc = " ".join(t for t, c, z in r["lineas"] if z != "arco")
        for z, gt, pr in (("arco", f["arco"], pa), ("centro", f["centro"], pc), ("todo", f["arco"] + " " + f["centro"], pa + " " + pc)):
            costo, ch = costo_bolsa(gt, pr)
            tot = sum(len(x) for x in _norm(gt))
            acc[z][0] += costo + (tot - ch)
            acc[z][1] += tot
        n += 1
    return {z: (c / max(t, 1)) for z, (c, t) in acc.items()}, n


def fusionar(archivos):
    filas = []
    for a in archivos:
        for f in json.loads(Path(a).read_text(encoding="utf-8")):
            ya = next((x for x in filas if x["id"] == f["id"] and x["arco"] == f["arco"] and x["centro"] == f["centro"]
                       and x["giro"] == f["giro"]), None)
            if ya:
                ya["res"].update(f["res"])
            else:
                filas.append(f)
    return filas


GRUPOS = {"todos": None, "circular": lambda f: f["forma"] == "circular", "ovalado": lambda f: f["forma"] == "ovalado",
          "limpio": lambda f: f["nivel"] == "limpio", "degradado": lambda f: f["nivel"] == "degradado"}


def puntuar(archivos):
    filas = fusionar(archivos)
    nombres = sorted({k for f in filas for k in f["res"]})
    print("| variante | grupo | n | CER arco | CER centro | CER todo |")
    print("|---|---|---|---|---|---|")
    for nom in nombres:
        for g, fl in GRUPOS.items():
            m, n = puntuar_variante(filas, nom, fl)
            print(f"| {nom} | {g} | {n} | {m['arco']:.3f} | {m['centro']:.3f} | {m['todo']:.3f} |")


def cer_sello(f, nombre, zona="todo"):
    r = f["res"].get(nombre) or {"lineas": []}
    pa = " ".join(t for t, c, z in r["lineas"] if z == "arco")
    pc = " ".join(t for t, c, z in r["lineas"] if z != "arco")
    gt, pr = {"arco": (f["arco"], pa), "centro": (f["centro"], pc), "todo": (f["arco"] + " " + f["centro"], pa + " " + pc)}[zona]
    costo, ch = costo_bolsa(gt, pr)
    return min(1.0, costo / max(sum(len(x) for x in _norm(gt)), 1))


def comparar(antes: str, despues: str, archivos, grupo=None, n_boot=4000):
    """Δ de CER por sello (despues - antes) con IC95 por bootstrap pareado sobre sellos, por zona y total."""
    filas = [f for f in fusionar(archivos) if (grupo is None or GRUPOS_X[grupo](f))]
    rng = np.random.default_rng(7)
    out = []
    for zona in ("arco", "centro", "todo"):
        a = np.array([cer_sello(f, antes, zona) for f in filas])
        b = np.array([cer_sello(f, despues, zona) for f in filas])
        d = b - a
        idx = rng.integers(0, len(d), (n_boot, len(d)))
        medias = d[idx].mean(axis=1)
        lo, hi = np.percentile(medias, [2.5, 97.5])
        out.append(f"{zona}: {a.mean():.3f} -> {b.mean():.3f} (d {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ' n.s.'})")
    return f"n={len(filas)} " + " | ".join(out)


GRUPOS_X = {"todos": lambda f: True, "color": lambda f: f["tinta"] != "negra", "negra": lambda f: f["tinta"] == "negra",
            "desvaida": lambda f: bool(f.get("desvaida")), "firme": lambda f: f.get("desvaida") is False,
            "parcial": lambda f: bool(f.get("parcial")), "completo": lambda f: f.get("parcial") is False,
            "circular": lambda f: f["forma"] == "circular", "ovalado": lambda f: f["forma"] == "ovalado"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("correr")
    a.add_argument("dir", type=Path)
    a.add_argument("variantes", nargs="+")
    a.add_argument("--salida", type=Path, required=True)
    a.add_argument("--max", type=int, default=None)
    a.add_argument("--loc", choices=("viejo", "nuevo"), default="nuevo", help="viejo = localizar sin dudosos ni tinta tenue")
    b = sub.add_parser("puntuar")
    b.add_argument("archivos", nargs="+", type=Path)
    c = sub.add_parser("comparar")
    c.add_argument("antes")
    c.add_argument("despues")
    c.add_argument("archivos", nargs="+", type=Path)
    c.add_argument("--grupo", default=None)
    ns = ap.parse_args()
    if ns.cmd == "comparar":
        print(comparar(ns.antes, ns.despues, ns.archivos, ns.grupo))
    elif ns.cmd == "correr":
        correr(ns.dir, ns.variantes, ns.salida, ns.max, ns.loc)
    else:
        puntuar(ns.archivos)
