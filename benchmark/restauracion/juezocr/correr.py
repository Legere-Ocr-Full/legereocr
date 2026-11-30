r"""Corrida e2e de métodos de desenfoque sobre un banco (``banco_fresco.py``, ``deconv_integrar/banco_nuevo.py``...). JSONL reanudable, compatible con
``deconv_calco/resumen.py`` (``--ref crudo``). Métodos (``nombre@CONST=valor,...`` pisa constantes de ``pre.deconvolucion`` o ``pre.juez_ocr``):
  crudo   la foto tal cual            l0     ``desenfoque.aplicar`` (lo de ``LEGERE_DESENFOQUE=l0``)       techo  L0 con la PSF VERDADERA
  l0i8    como l0 con 8 iteraciones de L0     juez    ``deconvolver`` con ``LEGERE_DESENFOQUE=juez`` (juez barato + L0)      tv_jpsf   el juez de ayer (TV)
Los tiempos de cada imagen se miden con los métodos INTERCALADOS en la misma corrida (con la máquina cargada: relativos).
Uso (bajo tope): python -I -X utf8 correr.py --banco B/banco.json --salida s.jsonl --metodos "crudo;l0;juez" [--conjunto prueba] [--guardar DIR]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI.parent / "fotometria"))
import cadenas  # noqa: E402
from legereocr.pre import deconvolucion as D, desenfoque as DS, juez_ocr as J  # noqa: E402


def parsear(nombre):
    base, _, kv = nombre.partition("@")
    kw = {}
    for p in filter(None, kv.split(",")):
        k, v = p.split("=")
        try:
            kw[k] = int(v)
        except ValueError:
            try:
                kw[k] = float(v)
            except ValueError:
                kw[k] = {"True": True, "False": False}.get(v, v)
    return base, kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--metodos", required=True)
    ap.add_argument("--conjunto", default="")
    ap.add_argument("--conds", default="")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--guardar", type=Path)
    a = ap.parse_args()
    items = json.loads(a.banco.read_text(encoding="utf-8"))
    if a.conjunto:
        items = [i for i in items if i["conjunto"] == a.conjunto]
    if a.conds:
        items = [i for i in items if i["cond"] in set(a.conds.split(","))]
    if a.max:
        items = items[:a.max]
    hechos = set()
    if a.salida.exists():
        for l in a.salida.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                hechos.add((r["id"], r["metodo"]))
    lector = cadenas.Lector(pre=False)
    motores = lector.legere._asegurar_motores()[:2]
    with a.salida.open("a", encoding="utf-8") as fh:
        for it in items:
            img = cv2.imdecode(np.fromfile(it["img"], np.uint8), cv2.IMREAD_GRAYSCALE)
            k_true = np.load(it["npz"])["k"]
            for nom in a.metodos.split(";"):
                if (it["id"], nom) in hechos:
                    continue
                base, kw = parsear(nom)
                viejo = []
                for k, v in kw.items():
                    for mod in (D, J, DS):
                        if hasattr(mod, k):
                            viejo.append((mod, k, getattr(mod, k)))
                            setattr(mod, k, v)
                diag = {}
                try:
                    t0 = time.perf_counter()
                    if base == "crudo":
                        out = img
                    elif base == "l0":
                        os.environ["LEGERE_DESENFOQUE"] = "l0"
                        out, info = DS.aplicar(img)
                        diag = {"l0": info}
                    elif base == "l0i8":
                        os.environ["LEGERE_DESENFOQUE"] = "l0"
                        orig = DS.deconvolucionar
                        DS.deconvolucionar = lambda gris, k, **kw: orig(gris, k, iteraciones=8)
                        try:
                            out, info = DS.aplicar(img)
                        finally:
                            DS.deconvolucionar = orig
                        diag = {"l0": info}
                    elif base == "techo":
                        out = DS.deconvolucionar(img, k_true[0].astype(np.float32))
                    elif base in ("juez", "tv_jpsf", "juezl0"):
                        os.environ["LEGERE_DESENFOQUE"] = base
                        out, _k, diag = D.deconvolver(img, motores, modo="1")
                    else:
                        raise ValueError(base)
                    dt = time.perf_counter() - t0
                    os.environ["LEGERE_DESENFOQUE"] = "0"
                    if a.guardar:
                        a.guardar.mkdir(parents=True, exist_ok=True)
                        cv2.imencode(".png", out)[1].tofile(str(a.guardar / f"{it['id']}__{nom.split('@')[0]}.png"))
                    r = lector.leer(out, it["gt"])
                    r["seg"] = round(dt, 2)
                    r["cambio"] = bool(out is not img and not np.array_equal(out, img))
                except Exception as e:                                          # noqa: BLE001
                    r = {"error": type(e).__name__ + str(e)[:80], "cer": 9.0, "dist": 9999, "n": 1, "sumconf": 0.0}
                finally:
                    for mod, k, v in viejo:
                        setattr(mod, k, v)
                r.pop("texto", None)
                r.update(id=it["id"], cond=it["cond"], base=it["base"], conjunto=it["conjunto"], metodo=nom, diag=diag)
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                fh.flush()
            print(it["id"], flush=True)


if __name__ == "__main__":
    main()
