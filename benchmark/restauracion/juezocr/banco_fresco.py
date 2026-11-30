r"""Banco FRESCO de desenfoque para el juez OCR: páginas sintéticas NUEVAS (semilla propia; el corpus GT de 43 páginas ya se gastó en
``deconv_calco``, ``limite`` y ``deconv_integrar``) con texto verdad exacto, degradadas con el modelo de ``deconv_integrar/banco_nuevo.py``
y semillas nuevas. 36 páginas: 12 de AJUSTE y 24 de PRUEBA (PRUEBA se mira UNA vez). Cada página: ``sac`` (sacudida, foco de la tarea) +
3 de {g, disco, mov, comb, var} rotando + ``lim`` (control nítido).
Uso: python -I -X utf8 banco_fresco.py --salida DIR   (DIR fuera del repo)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
sys.path.insert(0, str(AQUI.parent / "deconv_calco"))
sys.path.insert(0, str(AQUI.parent / "deconv_integrar"))
import banco_deconv as B  # noqa: E402
import banco_nuevo as BN  # noqa: E402
import construir_corpus as CC  # noqa: E402

SEMILLA_PAGINAS = 88123
SEMILLA_DEGRADA = 91000
OTROS = ["g", "disco", "mov", "comb", "var"]
N_PAGINAS = 36


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--semilla", type=int, default=SEMILLA_PAGINAS, help="semilla de las paginas (88123 = banco del informe juezocr)")
    ap.add_argument("--prefijo", default="fr")
    ap.add_argument("--seis", action="store_true", help="las 36 paginas en PRUEBA, cada una con sac,g,disco,mov,comb,var (+ lim como control)")
    a = ap.parse_args()
    rng = random.Random(a.semilla)
    fuentes = CC._fuentes_disponibles()
    (a.salida / "ref").mkdir(parents=True, exist_ok=True)
    (a.salida / "gt").mkdir(exist_ok=True)
    banco = []
    for idx in range(N_PAGINAS):
        pid = f"{a.prefijo}_{idx:03d}"
        imagen, gt, meta = CC.generar_pagina_sintetica(rng, fuentes)
        g = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        gt_ruta = a.salida / "gt" / f"{pid}.txt"
        gt_ruta.write_text(gt, encoding="utf-8")
        g01 = g.astype(np.float32) / 255.0
        ref = cv2.resize(g01, None, fx=B.ESCALA, fy=B.ESCALA, interpolation=cv2.INTER_AREA)
        cv2.imencode(".png", np.round(ref * 255).astype(np.uint8))[1].tofile(str(a.salida / "ref" / f"{pid}.png"))
        conjunto = "ajuste" if idx % 3 == 0 else "prueba"
        conds = ["sac"] + [OTROS[(idx + j) % 5] for j in range(3)] + ["lim"]
        if a.seis:
            conjunto, conds = "prueba", ["sac", "g", "disco", "mov", "comb", "var", "lim"]
        for cond in conds:
            r = np.random.default_rng(zlib.crc32(f"{pid}{cond}".encode()) + SEMILLA_DEGRADA)
            out, k1, k2, par = BN.degradar(g01, cond, r)
            d = a.salida / cond
            d.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".png", out)[1].tofile(str(d / f"{pid}.png"))
            np.savez(d / f"{pid}.npz", k=np.stack([k1] + ([k2] if k2 is not None else [])))
            banco.append({"id": f"{pid}__{cond}", "cond": cond, "base": pid, "conjunto": "control" if (a.seis and cond == "lim") else conjunto, "img": str(d / f"{pid}.png"),
                          "ref": str(a.salida / "ref" / f"{pid}.png"), "npz": str(d / f"{pid}.npz"), "gt": str(gt_ruta),
                          "parametros": par, "fuente": meta.get("tipografia"), "cuerpo_px": meta.get("cuerpo_px")})
    (a.salida / "banco.json").write_text(json.dumps(banco), encoding="utf-8")
    print(len(banco), "imagenes;", sum(b["conjunto"] == "ajuste" for b in banco), "de ajuste")


if __name__ == "__main__":
    main()
