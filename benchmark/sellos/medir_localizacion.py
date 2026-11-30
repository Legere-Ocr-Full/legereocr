r"""Mide la LOCALIZACIÓN de sellos (y, con --leer, la función completa) sobre un banco con verdad.

    python -I benchmark\sellos\medir_localizacion.py correr BANCO_DIR SALIDA.json [--repo RAIZ] [--leer]
    python -I benchmark\sellos\medir_localizacion.py puntuar BANCO_DIR A.json [B.json]

El banco es una carpeta con ``verdad.json``: lista de ``{"id", "img"?, "sellos": [{"caja", "forma"?, "tinta"?, ...}]}``
(``img`` opcional: si falta, ``BANCO_DIR/id``). Una predicción acierta un sello si su caja tiene IoU >= 0.3.
``puntuar`` da recall, falsos por página sin sello y, con dos archivos, la diferencia pareada con IC95 (bootstrap por
página). ``--repo`` permite medir el «antes» desde un ``git worktree`` del commit padre.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _costo_bolsa(gt: str, pred: str) -> tuple[int, int]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from medir import costo_bolsa
    return costo_bolsa(gt, pred)


def _verdad(banco: Path) -> list[dict]:
    return json.loads((banco / "verdad.json").read_text(encoding="utf-8"))


def correr(banco: Path, salida: Path, repo: Path, leer: bool, todo: bool = False) -> None:
    sys.path.insert(0, str(repo))
    import cv2
    import numpy as np
    from legereocr import sellos as S
    motores = None
    if leer:
        from legereocr.api import Legere
        motores = Legere()._asegurar_motores()
    filas = []
    for p in _verdad(banco):
        ruta = Path(p["img"]) if p.get("img") else banco / p["id"]
        if not ruta.exists():
            ruta = banco / Path(p.get("img") or p["id"]).name
        img = cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)
        if leer:
            if hasattr(S, "sellos_de_pagina"):
                rs = S.sellos_de_pagina(img, motores, validar=not todo)
            else:                                        # commit anterior: localizar y leer todo, sin validar
                rs = [S.leer_sello(img, c, motores) for c in S.localizar_sellos(img)]
            res = [{"caja": r["caja"], "forma": r["forma"], "texto": r["texto"], "conf": r["confianza"],
                    **({k: r[k] for k in ("dudoso", "rasgos", "lineas") if k in r} if todo else {})} for r in rs]
        else:
            res = [{"caja": [int(v) for v in c.caja], "forma": c.forma} for c in S.localizar_sellos(img)]
        filas.append({"id": p["id"], "pred": res})
    salida.write_text(json.dumps(filas), encoding="utf-8")
    print(f"{len(filas)} páginas, {sum(len(f['pred']) for f in filas)} candidatos -> {salida}")


def _por_pagina(banco: Path, pred: Path):
    """Por página: (aciertos, n_sellos, falsos, [aciertos por sello], grupo de cada sello)."""
    pr = {f["id"]: f["pred"] for f in json.loads(pred.read_text(encoding="utf-8"))}
    filas = []
    for p in _verdad(banco):
        preds = pr.get(p["id"], [])
        usados, hits, cers = set(), [], []
        for s in p["sellos"]:
            mejor, mi = 0.0, None
            for j, q in enumerate(preds):
                o = _iou(s["caja"], q["caja"])
                if j not in usados and o > mejor:
                    mejor, mi = o, j
            ok = mejor >= 0.3
            if ok:
                usados.add(mi)
            hits.append(ok)
            gt = s.get("texto") or " ".join(s.get("palabras") or [])
            if ok and "texto" in preds[mi] and gt:
                costo, chars = _costo_bolsa(gt, preds[mi]["texto"])
                cers.append((costo, chars))
            else:
                cers.append(None)
        filas.append({"id": p["id"], "sellos": p["sellos"], "hits": hits, "cers": cers, "fp": len(preds) - len(usados),
                      "sin": not p["sellos"], "cond": p.get("cond", "")})
    return filas


def _ic(difs: list[float], n_boot: int = 4000, semilla: int = 60001) -> tuple[float, float, float]:
    rng = random.Random(semilla)
    n = len(difs)
    medias = sorted(sum(difs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(difs) / n, medias[int(0.025 * n_boot)], medias[int(0.975 * n_boot)]


def puntuar(banco: Path, a: Path, b: Path | None) -> None:
    fa = _por_pagina(banco, a)
    fb = _por_pagina(banco, b) if b else None

    def resumen(f, nombre):
        hits = [h for x in f for h in x["hits"]]
        sin = [x for x in f if x["sin"]]
        con = [x for x in f if not x["sin"]]
        fp_sin = sum(x["fp"] for x in sin)
        pag_fp = sum(1 for x in sin if x["fp"] > 0)
        fp_con = sum(x["fp"] for x in con)
        print(f"{nombre}: sellos {len(hits)}, recall {sum(hits) / max(len(hits), 1):.3f} ({sum(hits)}); "
              f"páginas sin sello {len(sin)}: con falso {pag_fp}, falsos {fp_sin} ({fp_sin / max(len(sin), 1):.3f}/pág); "
              f"extras en páginas con sello {fp_con}")
        cs = [c for x in f for c in x["cers"] if c]
        if cs:
            tot = [c[0] / max(c[1], 1) if c else 1.0 for x in f for c in x["cers"]]
            print(f"   CER hallados {sum(c[0] for c in cs) / max(sum(c[1] for c in cs), 1):.3f}; "
                  f"CER por sello con lo no hallado en 1.0: {sum(min(t, 1.0) for t in tot) / len(tot):.3f}")
        grupos: dict[str, list[bool]] = {}
        for x in f:
            for s, h in zip(x["sellos"], x["hits"]):
                for g in (s.get("forma"), s.get("tinta"), s.get("variante"), s.get("color")):
                    if g:
                        grupos.setdefault(str(g), []).append(h)
        print("   " + "; ".join(f"{g} {sum(v)}/{len(v)}" for g, v in sorted(grupos.items())))
        cond: dict[str, list[int]] = {}
        for x in sin:
            cond.setdefault(x["cond"], []).append(1 if x["fp"] else 0)
        if cond:
            print("   sin sello con falso por tipo: " + "; ".join(f"{c} {sum(v)}/{len(v)}" for c, v in sorted(cond.items())))
    resumen(fa, a.name)
    if fb:
        resumen(fb, b.name)
        rec = [h2 - h1 for x1, x2 in zip(fa, fb) for h1, h2 in zip(x1["hits"], x2["hits"])]
        m, lo, hi = _ic([float(v) for v in rec])
        print(f"D recall (B-A) {m:+.3f} IC95 [{lo:+.3f}, {hi:+.3f}] ({'significativo' if lo > 0 or hi < 0 else 'no significativo'})")
        cer = [(min(c2[0] / max(c2[1], 1), 1.0) if c2 else 1.0) - (min(c1[0] / max(c1[1], 1), 1.0) if c1 else 1.0)
               for x1, x2 in zip(fa, fb) for c1, c2 in zip(x1["cers"], x2["cers"])]
        if cer and any(c for x in fb for c in x["cers"]):
            m_, lo, hi = _ic(cer)
            print(f"D CER por sello (B-A, no hallado = 1.0) {m_:+.3f} IC95 [{lo:+.3f}, {hi:+.3f}] "
                  f"({'significativo' if lo > 0 or hi < 0 else 'no significativo'})")
        fps = [float(x2["fp"] - x1["fp"]) for x1, x2 in zip(fa, fb) if x1["sin"]]
        if fps:
            m, lo, hi = _ic(fps)
            print(f"D falsos/pág sin sello (B-A) {m:+.3f} IC95 [{lo:+.3f}, {hi:+.3f}] "
                  f"({'significativo' if lo > 0 or hi < 0 else 'no significativo'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("correr")
    c.add_argument("banco", type=Path)
    c.add_argument("salida", type=Path)
    c.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    c.add_argument("--leer", action="store_true")
    c.add_argument("--todo", action="store_true", help="con --leer: sin validar, guarda todas las lecturas (para simular reglas)")
    p = sub.add_parser("puntuar")
    p.add_argument("banco", type=Path)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path, nargs="?")
    ns = ap.parse_args()
    if ns.cmd == "correr":
        correr(ns.banco, ns.salida, ns.repo, ns.leer, ns.todo)
    else:
        puntuar(ns.banco, ns.a, ns.b)
