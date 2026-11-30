r"""Mide la lectura de sellos sobre el corpus sintético: vías (a) clásica y (b) seal_det ONNX; puntúa también (c).

    .venv\Scripts\python.exe -I benchmark\sellos\medir.py correr --via a [--max N]       # escribe salidas\a.json
    .venv\Scripts\python.exe -I benchmark\sellos\medir.py correr --via b
    .venv\Scripts\python.exe -I benchmark\sellos\medir.py puntuar a b c                  # tabla markdown

Una predicción es ``{"id", "sellos": [{"caja", "texto"}], "s": segundos}``. Métricas por sello de verdad:
recall (predicción con IoU >= 0.3), CER de bolsa de palabras (orden libre; lo no hallado cuenta 1.0 en
``cer_total``), lectura exacta del radicado y de la fecha, falsos positivos por página y segundos por sello.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))

CONTRATO = "202600000926"
CORPUS = AQUI / "corpus"
SALIDAS = AQUI / "salidas"


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _norm(t: str) -> list[str]:
    t = unicodedata.normalize("NFKD", t.upper())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^A-Z0-9/ .\-]", " ", t).split()


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def costo_bolsa(gt: str, pred: str) -> tuple[int, int]:
    """(costo de edición, caracteres de verdad) con emparejado voraz de palabras, sin orden."""
    g, p = _norm(gt), _norm(pred)
    pares = sorted(((_lev(a, b) / max(len(a), len(b)), i, j) for i, a in enumerate(g) for j, b in enumerate(p)))
    ug, up, costo = set(), set(), 0
    for _, i, j in pares:
        if i in ug or j in up:
            continue
        d = _lev(g[i], p[j])
        if d >= max(len(g[i]), len(p[j])):
            continue
        ug.add(i), up.add(j)
        costo += d
    costo += sum(len(g[i]) for i in range(len(g)) if i not in ug)
    costo += sum(len(p[j]) for j in range(len(p)) if j not in up)
    return costo, sum(len(x) for x in g)


def _solo_digitos(t: str) -> str:
    return re.sub(r"\D", "", t)


def correr(via: str, maximo: int | None) -> None:
    import cv2
    import numpy as np
    from legereocr import sellos as S
    from legereocr.api import Legere

    meta = json.loads((CORPUS / "verdad.json").read_text(encoding="utf-8"))[:maximo]
    lg = Legere()
    motores = lg._asegurar_motores()
    det_b = None
    if via == "b":
        from seal_onnx import LectorSealOnnx
        det_b = LectorSealOnnx(motores)
    # calienta sesiones
    motores[0].detectar(np.full((64, 256, 3), 255, np.uint8))
    SALIDAS.mkdir(exist_ok=True)
    filas = []
    for p in meta:
        img = cv2.imdecode(np.fromfile(str(CORPUS / p["id"]), np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        res = []
        for k, c in enumerate(S.localizar_sellos(img)):
            r = det_b.leer(p["id"], k, c) if det_b else S.leer_sello(img, c, motores)
            res.append({"caja": r["caja"], "texto": r["texto"], "forma": r["forma"]})
        filas.append({"id": p["id"], "sellos": res, "s": round(time.perf_counter() - t0, 3)})
    (SALIDAS / f"{via}.json").write_text(json.dumps(filas, ensure_ascii=False), encoding="utf-8")
    print(f"vía {via}: {len(filas)} páginas, {sum(len(f['sellos']) for f in filas)} sellos hallados")


def aislar() -> None:
    """Guarda el recorte de cada sello de ``a.json`` con la tinta aislada (para las vías que corren aparte)."""
    import cv2
    import numpy as np
    from legereocr import sellos as S
    destino = SALIDAS / "aislados"
    destino.mkdir(parents=True, exist_ok=True)
    for p in json.loads((CORPUS / "verdad.json").read_text(encoding="utf-8")):
        img = cv2.imdecode(np.fromfile(str(CORPUS / p["id"]), np.uint8), cv2.IMREAD_COLOR)
        for k, c in enumerate(S.localizar_sellos(img)):
            x0, y0, x1, y1 = c.caja
            m = int(0.08 * max(x1 - x0, y1 - y0))
            roi = img[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
            cv2.imencode(".png", S.tinta_aislada(roi, c.color))[1].tofile(str(destino / f"{p['id'][:-4]}_{k}.png"))


def puntuar(vias: list[str]) -> None:
    from legereocr import sellos as S
    meta = {p["id"]: p for p in json.loads((CORPUS / "verdad.json").read_text(encoding="utf-8"))}
    print("| vía | grupo | sellos | recall | CER (hallados) | CER total | radicado ok | fecha ok | FP/pág | s/sello |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for via in vias:
        preds = {f["id"]: f for f in json.loads((SALIDAS / f"{via}.json").read_text(encoding="utf-8"))}
        grupos: dict[str, dict] = {}

        def acum(clave, **kw):
            g = grupos.setdefault(clave, dict(n=0, hall=0, costo=0, chars=0, chars_tot=0, rad=0, fec=0, nfec=0,
                                              fp=0, pags=0, seg=0.0, nsell=0))
            for k, v in kw.items():
                g[k] += v
        for pid, pm in meta.items():
            pr = preds.get(pid)
            if pr is None:
                continue
            usados = set()
            claves = [("todos",), ("dpi%d" % pm["dpi"],), (pm["nivel"],)]
            for v in pm["sellos"]:
                mejor, mi = 0.0, None
                for j, ps in enumerate(pr["sellos"]):
                    if j in usados:
                        continue
                    i = _iou(v["caja"], ps["caja"])
                    if i > mejor:
                        mejor, mi = i, j
                hall = mejor >= 0.3
                kw = dict(n=1, chars_tot=sum(len(x) for x in _norm(v["texto"])))
                grp = [("todos",), (f"dpi{pm['dpi']}",), (pm["nivel"],), ("forma:" + v["forma"],), ("tinta:" + v["tinta"],),
                       ("giro" if v["giro"] else "sin giro",)]
                if hall:
                    usados.add(mi)
                    txt = pr["sellos"][mi]["texto"]
                    costo, ch = costo_bolsa(v["texto"], txt)
                    kw.update(hall=1, costo=costo, chars=ch,
                              rad=int(CONTRATO in _solo_digitos(txt)) if CONTRATO in _solo_digitos(v["texto"]) else 0)
                    if v.get("fecha"):
                        kw.update(nfec=1, fec=int(S.fecha_de(txt) == v["fecha"]))
                else:
                    if v.get("fecha"):
                        kw.update(nfec=1)
                if CONTRATO in _solo_digitos(v["texto"]):
                    kw["nrad"] = 1
                for (g,) in grp:
                    acum(g, **{k: x for k, x in kw.items() if k != "nrad"}, **({"nsell": 0}))
                    grupos[g].setdefault("nrad", 0)
                    grupos[g]["nrad"] += kw.get("nrad", 0)
            fp = len(pr["sellos"]) - len(usados)
            for g in ("todos", f"dpi{pm['dpi']}", pm["nivel"]):
                acum(g, fp=fp, pags=1, seg=pr["s"], nsell=len(pm["sellos"]))
        for g, d in grupos.items():
            if g not in ("todos", "dpi150", "dpi300", "limpio", "degradado") and not g.startswith(("forma", "tinta", "giro", "sin")):
                continue
            rec = d["hall"] / max(d["n"], 1)
            cer_h = d["costo"] / max(d["chars"], 1)
            cer_t = (d["costo"] + (d["chars_tot"] - d["chars"])) / max(d["chars_tot"], 1)
            print(f"| {via} | {g} | {d['n']} | {rec:.3f} | {cer_h:.3f} | {cer_t:.3f} | "
                  f"{d['rad']}/{d.get('nrad', 0)} | {d['fec']}/{d['nfec']} | "
                  f"{d['fp'] / max(d['pags'], 1) if d['pags'] else 0:.2f} | "
                  f"{(d['seg'] / max(d['nsell'], 1)) if d['nsell'] else 0:.2f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("correr")
    a.add_argument("--via", choices=["a", "b"], required=True)
    a.add_argument("--max", type=int, default=None)
    b = sub.add_parser("puntuar")
    b.add_argument("vias", nargs="+")
    sub.add_parser("aislar")
    ns = ap.parse_args()
    if ns.cmd == "aislar":
        aislar()
    elif ns.cmd == "correr":
        sys.path.insert(0, str(AQUI))
        correr(ns.via, ns.max)
    else:
        puntuar(ns.vias)
