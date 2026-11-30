"""Captura por línea para el estudio de vistas sobre CORD-v2 (fotos de tickets, CC-BY-4.0).

Para cada imagen: corre Legere por defecto (captura la primera llamada al reconocedor: imagen corregida, cajas y
recortes del pipeline), empareja cada caja detectada con una línea GT (IoU de envolventes >= 0.5, mutuo) y lee
cada línea emparejada con TODAS las vistas. Guarda por página un pickle comprimido (CTC disperso) en --salida.

    python -I -X utf8 benchmark/vistas/capturar_cord.py --parquet RUTA.parquet --tmp DIR --salida DIR [--desde 0 --hasta 100]
Variables: LEGERE_MODELOS (carpeta de modelos). Corridas pesadas bajo benchmark/con_tope.py --gb 8.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import vistas_lib as V  # noqa: E402
from legereocr import Legere  # noqa: E402
from legereocr.motores import reconocimiento as R  # noqa: E402


def palabras_gt(ground_truth: str):
    ps = []
    for bloque in json.loads(ground_truth)["valid_line"]:
        for p in bloque["words"]:
            q = p["quad"]
            xs = [q[f"x{k}"] for k in (1, 2, 3, 4)]
            ys = [q[f"y{k}"] for k in (1, 2, 3, 4)]
            ps.append(((min(xs), min(ys), max(xs), max(ys)), p["text"], p["row_id"]))
    return ps


def emparejar(cajas, palabras):
    """Cada caja detectada se empareja con las palabras GT que cubre (centro dentro y >= 70 % del area de la palabra
    dentro de la envolvente, misma fila, ninguna palabra a medio cubrir). Devuelve (indice caja, texto, n_palabras)."""
    pares = []
    for i, c in enumerate(cajas):
        e = (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())
        dentro, roto = [], False
        for bb, t, r in palabras:
            ix = max(0.0, min(e[2], bb[2]) - max(e[0], bb[0]))
            iy = max(0.0, min(e[3], bb[3]) - max(e[1], bb[1]))
            area = max((bb[2] - bb[0]) * (bb[3] - bb[1]), 1e-9)
            f = ix * iy / area
            cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            if e[0] <= cx <= e[2] and e[1] <= cy <= e[3]:
                if f < 0.6:
                    roto = True
                dentro.append((bb[0], t, r))
            elif f > 0.15:
                roto = True
        if roto or not dentro or len({r for _, _, r in dentro}) != 1:
            continue
        dentro.sort()
        pares.append((i, " ".join(t for _, t, _ in dentro), len(dentro)))
    return pares


def instalar_captura() -> dict:
    """Parchea Reconocedor.reconocer para guardar la PRIMERA llamada de cada analizar() en el dict devuelto."""
    cap: dict = {}
    orig = R.Reconocedor.reconocer

    def reconocer(self, img_bgr, cajas, recortes=None, devolver_logits=False):
        res = orig(self, img_bgr, cajas, recortes=recortes, devolver_logits=devolver_logits)
        if "img" not in cap and recortes is not None:
            cap.update(img=np.asarray(img_bgr).copy(), cajas=[np.asarray(c, np.float32).reshape(4, 2) for c in cajas],
                       recortes=[r.copy() for r in recortes],
                       lineas=[(l.texto, l.confianza) for l in res], rec=self)
        return res
    R.Reconocedor.reconocer = reconocer
    return cap



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--desde", type=int, default=0)
    ap.add_argument("--hasta", type=int, default=100)
    ap.add_argument("--vistas", default="")
    ap.add_argument("--completar", action="store_true", help="anade solo las vistas que faltan a las paginas ya capturadas")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    salida, tmp = Path(a.salida), Path(a.tmp)
    salida.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    nombres = [v for v in a.vistas.split(",") if v] or list(V.VISTAS)
    filas = pq.read_table(a.parquet).to_pylist()[a.desde:a.hasta]

    cap = instalar_captura()

    legere = Legere()
    for k, fila in enumerate(filas, a.desde):
        dest = salida / f"p{k:03d}.pkl.gz"
        previo = None
        if dest.exists():
            if not a.completar:
                continue
            with gzip.open(dest, "rb") as fh:
                previo = pickle.load(fh)
            if not previo["lineas"] or all(n in previo["lineas"][0]["vistas"] for n in nombres):
                continue
        t0 = time.perf_counter()
        datos = fila["image"]["bytes"]
        arch = tmp / f"{k:03d}{'.png' if datos[1:4] == b'PNG' else '.jpg'}"
        arch.write_bytes(datos)
        cap.clear()
        gt = palabras_gt(fila["ground_truth"])
        try:
            doc = legere.analizar(arch, relaciones=False)
        finally:
            arch.unlink()
        texto_doc = "\n".join(l.texto for l in doc.paginas[0].lineas)
        reg = {"i": k, "n_gt_palabras": len(gt), "gt_texto": " ".join(t for _, t, _ in gt), "texto_doc": texto_doc, "lineas": [], "forma": None}
        if previo is not None:
            img, rec = cap["img"], cap["rec"]
            faltan = [n for n in nombres if n not in previo["lineas"][0]["vistas"]]
            cj = [ln["caja"] for ln in previo["lineas"]]
            for nom in faltan:
                lec = V.leer_vistas(rec, img, cj, [V.crear_vista(nom, img, c) for c in cj])
                for ln, l in zip(previo["lineas"], lec):
                    ln["vistas"][nom] = l
            reg = previo
        elif "img" in cap:
            img, cajas, rec = cap["img"], cap["cajas"], cap["rec"]
            reg["forma"] = img.shape[:2]
            meta = json.loads(fila["ground_truth"])["meta"]["image_size"]
            sy, sx = img.shape[0] / meta["height"], img.shape[1] / meta["width"]
            reg["escala"] = (sx, sy)
            if abs(sx / sy - 1) > 0.04:      # recortada o girada: GT no transferible
                gt_e = []
            else:
                gt_e = [((b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy), t, r) for b, t, r in gt]
            pares = emparejar(cajas, gt_e)
            tabla = rec.tabla_ctc
            lect = {}
            if pares:
                idx = [i for i, _, _ in pares]
                lect["base"] = V.leer_vistas(rec, img, [cajas[i] for i in idx], [cap["recortes"][i] for i in idx])
                for nom in nombres:
                    crops = [V.crear_vista(nom, img, cajas[i]) for i in idx]
                    lect[nom] = V.leer_vistas(rec, img, [cajas[i] for i in idx], crops)
            for n, (i, txt, nw) in enumerate(pares):
                reg["lineas"].append({"caja": cajas[i], "gt": txt, "nw": nw, "base_txt": cap["lineas"][i][0],
                                      "base_conf": cap["lineas"][i][1],
                                      "vistas": {nom: lect[nom][n] for nom in lect}})
            reg["n_cajas"] = len(cajas)
        with gzip.open(dest, "wb", compresslevel=3) as f:
            pickle.dump(reg, f, protocol=4)
        print(f"[{k}] cajas={reg.get('n_cajas')} pares={len(reg['lineas'])} palabras={len(gt)} {time.perf_counter() - t0:.1f}s",
              flush=True)


if __name__ == "__main__":
    main()
