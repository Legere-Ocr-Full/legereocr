"""Métrica (2): lee con el reconocedor las cajas de la VERDAD de CORD (detección oráculo).

    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/oraculo_det.py \
        --banco CARPETA/aj --salida CARPETA/res/orac_aj [--pad 0.0] [--escala 1.0] [--rec-modelo CLAVE]

Cada valid_line de CORD (agrupada por row_id) se convierte en una caja (rectángulo mínimo de los quads de sus
palabras, con relleno opcional ``--pad`` de la altura) y se lee. Separa la pérdida de DETECCIÓN (real frente a
oráculo) de la del RECONOCEDOR (CER por línea de aquí). Lee la imagen original, sin el preprocesado de ``analizar``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa" / "vlm_api"))
sys.path.insert(0, str(RAIZ / "benchmark" / "recibos"))
import comun  # noqa: E402
import recetas  # noqa: E402


def caja_de(palabras: list[dict], pad: float) -> np.ndarray:
    pts = np.array([p["q"] for p in palabras], dtype=np.float32).reshape(-1, 2)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    if h > w:                                   # horizontal: el lado largo es el ancho
        w, h, ang = h, w, ang + 90
    h2 = h * (1 + 2 * pad)
    caja = cv2.boxPoints(((cx, cy), (w, h2), ang)).astype(np.float32)
    s = caja.sum(1)
    d = np.diff(caja, axis=1).ravel()
    return np.array([caja[np.argmin(s)], caja[np.argmin(d)], caja[np.argmax(s)], caja[np.argmax(d)]], np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--pad", type=float, default=0.0)
    ap.add_argument("--escala", type=float, default=1.0)
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--receta", default="ninguna", choices=sorted(recetas.RECETAS), help="receta de imagen previa (geometría intacta)")
    ap.add_argument("--volcar", help="carpeta donde guardar los recortes (para leerlos con otro motor)")
    a = ap.parse_args()
    from rapidfuzz.distance import Levenshtein

    from legereocr import Legere
    from legereocr.ingesta.imagenes import leer_imagen

    banco, dest = Path(a.banco), Path(a.salida)
    dest.mkdir(parents=True, exist_ok=True)
    with Legere(perfil=a.perfil) as ocr:
        _, rec, _ = ocr._asegurar_motores()
        for f in sorted((banco / "img").glob("cord*"))[: a.n]:
            d = dest / f"{f.stem}.json"
            if d.exists():
                continue
            v = json.loads((banco / "verdad" / f"{f.stem}.json").read_text(encoding="utf8"))
            img = np.ascontiguousarray(recetas.RECETAS[a.receta](np.ascontiguousarray(leer_imagen(f))))
            grupos = []
            for i, l in enumerate(v["lineas"]):
                por_fila: dict[int, list] = {}
                for p in l["p"]:
                    por_fila.setdefault(0, []).append(p)       # una valid_line = una caja
                for ps in por_fila.values():
                    ps = sorted(ps, key=lambda p: min(p["q"][0], p["q"][6]))
                    grupos.append(ps)
            cajas = [caja_de(g, a.pad) for g in grupos]
            if a.escala != 1.0:
                img = cv2.resize(img, None, fx=a.escala, fy=a.escala, interpolation=cv2.INTER_CUBIC)
                cajas = [c * a.escala for c in cajas]
            lr = rec.reconocer(img, cajas)
            if a.volcar:
                from legereocr.motores.reconocimiento import recortar_caja
                vd = Path(a.volcar)
                vd.mkdir(parents=True, exist_ok=True)
                for k, c in enumerate(cajas):
                    cv2.imencode(".png", recortar_caja(img, c))[1].tofile(str(vd / f"{f.stem}_{k:03d}.png"))
            ls, num, den = [], 0, 0
            for g, r in zip(grupos, lr):
                gt = " ".join(p["t"] for p in g)
                e = Levenshtein.distance(comun.norm_plano(gt), comun.norm_plano(r.texto))
                num += e
                den += len(comun.norm_plano(gt))
                ls.append({"t": r.texto, "gt": gt, "conf": round(float(r.confianza), 3), "err": e,
                           "alto": float(np.linalg.norm(cajas[len(ls)][0] - cajas[len(ls)][3]) / a.escala)})
            d.write_text(json.dumps({"plano": "\n".join(x["t"] for x in ls), "lineas": ls, "cer_num": num,
                                     "cer_den": den, "seg": 0.0}, ensure_ascii=False), encoding="utf8")
    print("listo")


if __name__ == "__main__":
    main()
