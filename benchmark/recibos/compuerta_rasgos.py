"""Rasgos para la compuerta «ticket» ANTES del OCR (sin reconocer): imagen, diagnóstico y cajas de la detección reducida.

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/compuerta_rasgos.py \
        --lista LISTA.json --salida CARPETA

``LISTA.json`` = ``{banco: [[id, ruta], ...]}`` (rutas de la máquina, no se versionan). Por imagen deja
``CARPETA/<banco>/<id>.json`` con ``meta``, ``diag``, ``cajas`` (cuadriláteros en px de la imagen orientada) y
tiempos. Reanudable. Sin OCR: solo orientación, diagnóstico y detección reducida (lo que la compuerta tendría).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def _limpio(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[k] = v
        elif isinstance(v, (np.floating, np.integer, np.bool_)):
            out[k] = v.item()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lista", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--bancos", default="")
    ap.add_argument("--giro-verificado", action="store_true",
                    help="orienta como la API (decidir_orientacion con el reconocedor), no solo con el clasificador")
    ap.add_argument("--lados", default="", help="lados de detección adicionales (p. ej. 512,400): guarda cajas_<lado> y su tiempo")
    a = ap.parse_args()
    import legereocr
    from legereocr import Legere, pre
    from legereocr.ingesta.imagenes import _leer_imagen, tiene_exif_camara
    from legereocr.motores.giro import detectar_reducido

    print("legereocr desde", Path(legereocr.__file__).resolve().parents[1].name, flush=True)
    lista = json.loads(Path(a.lista).read_text(encoding="utf8"))
    elegidos = [b for b in a.bancos.split(",") if b] or list(lista)
    dest = Path(a.salida)
    with Legere() as ocr:
        detector, rec, orientacion = ocr._asegurar_motores()
        for banco in elegidos:
            (dest / banco).mkdir(parents=True, exist_ok=True)
            for i, (ident, ruta) in enumerate(lista[banco], 1):
                f = dest / banco / f"{ident}.json"
                if f.exists():
                    continue
                if a.giro_verificado:      # carga como la API (tope de lado de trabajo: la compuerta ve lo mismo)
                    from legereocr.ingesta import iterar_paginas
                    cruda = next(iter(iterar_paginas(ruta)))
                    img, exif = cruda.cargar_imagen(), bool(cruda.exif_camara)
                else:
                    img, _dpi, _tr = _leer_imagen(ruta)
                    exif = bool(tiene_exif_camara(ruta))
                t = time.perf_counter()
                if a.giro_verificado:
                    from legereocr.motores.giro import decidir_orientacion
                    ang, _g = decidir_orientacion(img, orientacion, lambda im: detectar_reducido(detector, im), rec)
                else:
                    ang = orientacion.pagina(img)
                if ang:
                    img = np.ascontiguousarray(np.rot90(img, k=ang // 90))
                t_or = time.perf_counter() - t
                t = time.perf_counter()
                diag = pre.diagnosticar(img, exif_camara=exif, cjk=False)
                t_dg = time.perf_counter() - t
                t = time.perf_counter()
                cajas = detectar_reducido(detector, img)
                t_det = time.perf_counter() - t
                extra, t_extra = {}, {}
                for lado in [int(x) for x in a.lados.split(",") if x]:
                    t = time.perf_counter()
                    cj = detectar_reducido(detector, img, lado)
                    t_extra[f"det_{lado}"] = time.perf_counter() - t
                    extra[f"cajas_{lado}"] = [np.round(np.asarray(c, dtype=np.float32).reshape(4, 2), 1).tolist() for c in cj]
                reg = {"meta": {"alto": int(img.shape[0]), "ancho": int(img.shape[1]), "exif": exif, "giro": int(ang)},
                       "diag": _limpio(diag),
                       "cajas": [np.round(np.asarray(c, dtype=np.float32).reshape(4, 2), 1).tolist() for c in cajas],
                       "seg": {"orient": t_or, "diag": t_dg, "det": t_det, **t_extra}, **extra}
                f.write_text(json.dumps(reg), encoding="utf8")
                if i % 25 == 0:
                    print(banco, i, "/", len(lista[banco]), flush=True)
    print("fin", flush=True)


if __name__ == "__main__":
    main()
