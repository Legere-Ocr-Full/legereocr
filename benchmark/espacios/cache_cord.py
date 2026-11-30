"""Caché de CORD con extensión x de cada palabra de la verdad (modos gt = cajas oráculo, det = cajas del detector).

Cada línea: texto greedy, probs CTC, gris normalizado (alto 48), gt (palabras por x unidas con espacio) y ext
(intervalos x de las palabras en px normalizados; None si el recorte se tumbó). No se versionan imágenes ni texto.
  python -I -X utf8 benchmark/espacios/cache_cord.py --parquet P --salida S.pkl --modo gt|det [--n 100]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "glifos"))
import comun  # noqa: E402
import cord_cache  # noqa: E402
from legereocr.motores.reconocimiento import recortar_caja  # noqa: E402


def extensiones(caja, pals, ancho_r):
    ancho = int(max(np.linalg.norm(caja[0] - caja[1]), np.linalg.norm(caja[2] - caja[3])))
    alto = int(max(np.linalg.norm(caja[0] - caja[3]), np.linalg.norm(caja[1] - caja[2])))
    ancho, alto = max(ancho, 1), max(alto, 1)
    if alto / ancho >= 1.5:
        return None
    dest = np.float32([[0, 0], [ancho, 0], [ancho, alto], [0, alto]])
    M = cv2.getPerspectiveTransform(caja.astype(np.float32), dest)
    out = []
    for pts in pals:
        q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), M).reshape(-1, 2)
        out.append((q[:, 0].min() * ancho_r / ancho, q[:, 0].max() * ancho_r / ancho))
    return np.array(out, np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--modo", default="gt", choices=["gt", "det"])
    a = ap.parse_args()
    import pyarrow.parquet as pq
    filas = pq.read_table(a.parquet).to_pylist()[:a.n]
    lg, rec = comun.crear_reconocedor()
    det = lg._asegurar_motores()[0] if a.modo == "det" else None
    docs = []
    for i, f in enumerate(filas):
        img = cv2.imdecode(np.frombuffer(f["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        meta = json.loads(f["ground_truth"])["meta"]["image_size"]
        esc = np.array([img.shape[1] / meta["width"], img.shape[0] / meta["height"]], np.float32)
        gt = cord_cache.lineas_gt(f["ground_truth"])
        cajas, textos, palabras = [], [], []
        if a.modo == "gt":
            for caja, texto, ps in gt:
                cajas.append(caja * esc)
                textos.append(texto)
                palabras.append([p[2] * esc for p in ps])
        else:
            for c in det.detectar(img, limite_lado=1536):
                poly = np.asarray(c, np.float32)
                ws = []
                for _, _, ps in gt:
                    for x, t, pts in ps:
                        m = (pts * esc).mean(0)
                        if cv2.pointPolygonTest(poly, (float(m[0]), float(m[1])), False) >= 0:
                            ws.append((float(m[0]), t, pts * esc))
                ws.sort(key=lambda w: w[0])
                cajas.append(poly)
                textos.append(" ".join(w[1] for w in ws))
                palabras.append([w[2] for w in ws])
        recortes = [recortar_caja(img, np.asarray(c, np.float32)) for c in cajas]
        ok = [k for k, r in enumerate(recortes) if r.shape[0] >= 6 and r.shape[1] >= 6 and textos[k]]
        lineas = comun.leer_lineas(rec, [recortes[k] for k in ok])
        for ln, k in zip(lineas, ok):
            ln["gt"] = textos[k]
            ln["caja"] = np.asarray(cajas[k], np.float32)
            ln["ext"] = extensiones(np.asarray(cajas[k], np.float32), palabras[k], ln["gris"].shape[1])
        docs.append({"id": f"cord{i:03d}", "lineas": lineas})
        print(i, len(lineas), f"cer={comun.cer_lineas([(l['gt'], l['texto']) for l in lineas]):.3f}", flush=True)
    comun.guardar(docs, Path(a.salida))


if __name__ == "__main__":
    main()
