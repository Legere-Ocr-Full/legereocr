"""Lee con el reconocedor las cajas que producen las VARIANTES de deteccion (``variantes.py``) y guarda una salida por
variante compatible con ``puntuar.py`` (``plano`` + ``lineas``). Reutiliza los mapas en cache (``d0_cache.py``) y un
cache de lectura por caja, asi que variar umbrales solo lee las cajas nuevas.

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/d_leer.py --raiz CARPETA \
        --cache CARPETA/mapas --salida CARPETA/res2 --bancos aj,pr --variantes base,u_0.15 [--rec rec_v6_small]

Salida: ``<salida>/<variante>[+<rec>]_<banco>/cordNNN.json``. Trabaja sobre la imagen ORIGINAL (sin preprocesado).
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
import variantes as V  # noqa: E402
from detlab import bancos, leer  # noqa: E402


def clave(caja: np.ndarray) -> tuple:
    return tuple(int(round(float(x))) for x in np.asarray(caja).ravel())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--bancos", default="aj,pr")
    ap.add_argument("--variantes", required=True)
    ap.add_argument("--rec", default="")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    if a.rec:
        os.environ["LEGERE_REC_MODELO"] = a.rec
    from legereocr import Legere
    from legereocr.motores.deteccion import ordenar_topdown

    nombres = a.variantes.split(",")
    sufijo = f"+{a.rec}" if a.rec else ""
    t_var = {n: 0.0 for n in nombres}
    with Legere() as ocr:
        det, rec, _ = ocr._asegurar_motores()
        ctx = V.Contexto(ocr, det, rec)
        cache_rec: dict[tuple, tuple] = {}
        for b in a.bancos.split(","):
            fs = list(bancos(Path(a.raiz), [b]))[: a.n]
            for ident_idx, (_b, ident, f, _v) in enumerate(fs):
                pend = [n for n in nombres
                        if not (Path(a.salida) / f"{n}{sufijo}_{b}" / f"{ident}.json").exists()]
                if not pend:
                    continue
                z = np.load(Path(a.cache) / f"{b}_{ident}.npz")
                img = leer(f)
                datos = V.Datos(img=img, mapa=z["mapa"].astype(np.float32), rx=float(z["rx"]), ry=float(z["ry"]),
                                lim=int(z["lim"]), forma=tuple(int(x) for x in z["forma"]))
                for n in pend:
                    t0 = time.perf_counter()
                    cajas = ordenar_topdown(V.generar(n, ctx, datos))
                    falt = [c for c in cajas if clave(c) not in cache_rec]
                    if falt:
                        for c, r in zip(falt, rec.reconocer(img, falt)):
                            cache_rec[clave(c)] = (r.texto, float(r.confianza))
                    # la cache de lectura es por imagen: limpiar al cambiar de imagen no hace falta (claves con coords),
                    # pero dos imagenes pueden compartir coords: la clave incluye el id
                    seg = time.perf_counter() - t0
                    t_var[n] += seg
                    ls = [{"t": cache_rec[clave(c)][0], "c": [round(float(x), 1) for x in (*c.min(0), *c.max(0))],
                           "conf": round(cache_rec[clave(c)][1], 3)} for c in cajas]
                    d = Path(a.salida) / f"{n}{sufijo}_{b}"
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"{ident}.json").write_text(json.dumps(
                        {"plano": "\n".join(l["t"] for l in ls), "lineas": ls, "seg": seg, "n_cajas": len(cajas)},
                        ensure_ascii=False), encoding="utf8")
                cache_rec.clear()          # las claves por coordenadas valen solo dentro de la imagen
                print(b, ident_idx + 1, "/", len(fs), flush=True)
    print({k: round(v, 1) for k, v in t_var.items()})


if __name__ == "__main__":
    main()
