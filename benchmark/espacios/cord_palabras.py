"""Extensión de las cachés de glifos: extensión x (px normalizados del reconocedor) de cada palabra de la verdad.

Para cada línea de la caché (``cord_cache.py --modo gt``) calcula, con la misma homografía del recorte, el
intervalo [x0, x1] de cada caja de palabra de CORD en el gris normalizado (alto 48). Salida: lista por documento
de listas por línea de ``np.ndarray (n_palabras, 2)`` o None si la línea se tumbó (vertical).
  python -I -X utf8 benchmark/espacios/cord_palabras.py --parquet P --cache C.pkl --salida S.pkl
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "glifos"))
sys.path.insert(0, str(AQUI))
import comun  # noqa: E402,F401  (fija sys.path al repo)
import cord_cache  # noqa: E402

ALTO = 48


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    filas = pq.read_table(a.parquet).to_pylist()
    cache = pickle.load(open(a.cache, "rb"))
    out = []
    for d, f in zip(cache, filas):
        img = cv2.imdecode(np.frombuffer(f["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        meta = json.loads(f["ground_truth"])["meta"]["image_size"]
        esc = np.array([img.shape[1] / meta["width"], img.shape[0] / meta["height"]], np.float32)
        gt = cord_cache.lineas_gt(f["ground_truth"])
        # reconstruir el filtro de la caché: ok = alto,ancho >= 6 y texto no vacío
        ok = []
        for k, (caja, texto, ps) in enumerate(gt):
            c = caja * esc
            ancho = int(max(np.linalg.norm(c[0] - c[1]), np.linalg.norm(c[2] - c[3])))
            alto = int(max(np.linalg.norm(c[0] - c[3]), np.linalg.norm(c[1] - c[2])))
            ancho, alto = max(ancho, 1), max(alto, 1)
            rec_h, rec_w = alto, ancho
            if rec_h / max(rec_w, 1) >= 1.5:
                rec_h, rec_w = rec_w, rec_h
            if rec_h >= 6 and rec_w >= 6 and texto:
                ok.append((k, c, ancho, alto))
        assert len(ok) == len(d["lineas"]), (d["id"], len(ok), len(d["lineas"]))
        res = []
        for (k, c, ancho, alto), ln in zip(ok, d["lineas"]):
            ps = gt[k][2]
            if alto / max(ancho, 1) >= 1.5:
                res.append(None)
                continue
            dest = np.float32([[0, 0], [ancho, 0], [ancho, alto], [0, alto]])
            M = cv2.getPerspectiveTransform(c.astype(np.float32), dest)
            ancho_r = ln["gris"].shape[1]
            ext = []
            for _, _, pts in ps:
                q = cv2.perspectiveTransform((pts * esc).reshape(-1, 1, 2).astype(np.float32), M).reshape(-1, 2)
                ext.append((q[:, 0].min() * ancho_r / ancho, q[:, 0].max() * ancho_r / ancho))
            res.append(np.array(ext, np.float32))
        out.append(res)
    pickle.dump(out, open(a.salida, "wb"), protocol=4)
    print("ok", len(out))


if __name__ == "__main__":
    main()
