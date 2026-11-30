"""Ablacion del preprocesado sobre recibos: imagen -> ``pre.diagnosticar`` -> ``pre.corregir`` (con banderas apagadas) ->
detector -> reconocedor. Sin orientacion, tablas ni reintentos: aisla lo que hace ``pre`` a la lectura de valores.

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/pre_lab.py --raiz CARPETA \
        --salida CARPETA/res5 --bancos aj,pr --variantes todo,nada,sinfoto,sinilum,sinafilar [--rec CLAVE]

Variantes: ``todo`` (como el pipeline), ``nada`` (imagen original), ``sinX`` = banderas del diagnostico en False:
``sinfoto``, ``sinilum`` (iluminacion_desigual), ``sinafilar`` (borrosa), ``sinruido``, ``sinbc`` (bajo_contraste),
``sinoscura`` (oscura/lavada), ``leg`` (aplanado de fondo antiguo; ``rob``/``todo`` usan el robusto); se combinan con '+' (``sinilum+sinafilar``).
Salida compatible con ``puntuar.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detlab import bancos, leer, limite_pagina  # noqa: E402

BANDERAS = {"sinfoto": ("foto",), "sinilum": ("iluminacion_desigual",), "sinafilar": ("borrosa",),
            "sinruido": ("ruidosa",), "sinbc": ("bajo_contraste",), "sinoscura": ("oscura", "lavada"),
            "sintenue": ("tinta_tenue",)}
PARCHES = ("sinplano", "sinniv")     # sustituyen un paso de ``recetas`` por la identidad


def _corregir(pre, img, diag, partes, modelos_dir):
    from legereocr.pre import recetas
    guardado = (recetas.aplanar_fondo, recetas.niveles.niveles_tras_aplanado)
    env_antes = os.environ.get("LEGERE_APLANAR_ROBUSTO")
    try:
        os.environ["LEGERE_APLANAR_ROBUSTO"] = "0" if "leg" in partes else "1"   # robusto es opt-in desde el 23-oct
        if "sinreesc" in partes:
            os.environ["LEGERE_REESCALAR"] = "0"
        if "sinplano" in partes:
            recetas.aplanar_fondo = lambda x: x
        if "sinniv" in partes:
            recetas.niveles.niveles_tras_aplanado = lambda x: x
        return pre.corregir(img, diag, modelos_dir=modelos_dir)
    finally:
        os.environ.pop("LEGERE_REESCALAR", None)
        if env_antes is None:
            os.environ.pop("LEGERE_APLANAR_ROBUSTO", None)
        else:
            os.environ["LEGERE_APLANAR_ROBUSTO"] = env_antes
        recetas.aplanar_fondo, recetas.niveles.niveles_tras_aplanado = guardado


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--bancos", default="aj,pr")
    ap.add_argument("--variantes", required=True)
    ap.add_argument("--rec", default="")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    if a.rec:
        os.environ["LEGERE_REC_MODELO"] = a.rec
    from legereocr import Legere, pre
    from legereocr.motores.deteccion import ordenar_topdown

    nombres = a.variantes.split(",")
    sufijo = f"+{a.rec}" if a.rec else ""
    with Legere() as ocr:
        det, rec, _ = ocr._asegurar_motores()
        for b in a.bancos.split(","):
            for k, (_b, ident, f, _v) in enumerate(list(bancos(Path(a.raiz), [b]))[: a.n], 1):
                pend = [n for n in nombres if not (Path(a.salida) / f"pre_{n}{sufijo}_{b}" / f"{ident}.json").exists()]
                if not pend:
                    continue
                img = leer(f)
                diag0 = pre.diagnosticar(img, exif_camara=False, cjk=False)
                for n in pend:
                    t0 = time.perf_counter()
                    if n == "nada":
                        corr = img
                    else:
                        diag = dict(diag0)
                        partes = [] if n == "todo" else n.split("+")
                        for parte in partes:
                            for flag in BANDERAS.get(parte, ()):
                                diag[flag] = False
                        corr, _tr = _corregir(pre, img, diag, partes, ocr._modelos_dir)
                    lim = limite_pagina(ocr._perfil, *corr.shape[:2])
                    cajas = ordenar_topdown(det.detectar(corr, limite_lado=lim))
                    lr = rec.reconocer(corr, cajas) if cajas else []
                    seg = time.perf_counter() - t0
                    ls = [{"t": r.texto, "conf": round(float(r.confianza), 3)} for r in lr]
                    d = Path(a.salida) / f"pre_{n}{sufijo}_{b}"
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"{ident}.json").write_text(json.dumps(
                        {"plano": "\n".join(l["t"] for l in ls), "lineas": ls, "seg": seg,
                         "foto": bool(diag0.get("foto"))}, ensure_ascii=False), encoding="utf8")
                print(b, k, flush=True)


if __name__ == "__main__":
    main()
