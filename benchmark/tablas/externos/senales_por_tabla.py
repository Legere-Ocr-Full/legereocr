"""Senales baratas (sin OCR) por tabla, para entrenar/evaluar selectores de estructura (SLANet vs SLANeXt).

Recorte = la imagen del banco (x2 si el lado mayor < 1100, como el arnes). Guarda: fondo, nitidez, ruido, tinta,
rulado (lineas largas), y para SLANet-plus y SLANeXt: dims, confianza media/minima de tokens, n de tokens.
Uso: python -I -X utf8 senales_por_tabla.py --ids-de a.jsonl [b.jsonl ...] --salida s.jsonl
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
MODELOS = Path(__file__).resolve().parents[3] / "modelos"
MUESTRAS = Path(os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "muestras"))


def senales_imagen(img):
    import cv2
    import numpy as np
    from legereocr.tablas.fondo import fondo_de_papel
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = float(fondo_de_papel(img))
    lap = cv2.Laplacian(gris, cv2.CV_32F)
    fondo_mask = gris > (np.percentile(gris, 60))
    alto_f = cv2.subtract(gris, cv2.GaussianBlur(gris, (0, 0), 1.5)).astype(np.float32)
    ruido = float(np.std(cv2.absdiff(gris, cv2.GaussianBlur(gris, (0, 0), 1.0))[fondo_mask])) if fondo_mask.any() else 0.0
    tinta = float(np.mean(gris < (f - 60)))
    h, w = gris.shape
    bin_ = (gris < (f - 60)).astype(np.uint8) * 255
    kh = cv2.morphologyEx(bin_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 8), 1)))
    kv = cv2.morphologyEx(bin_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 8))))
    return {"alto": h, "ancho": w, "fondo": f, "nitidez": float(lap.var()), "ruido": ruido, "tinta": tinta,
            "rul_h": float(np.mean(kh > 0)), "rul_v": float(np.mean(kv > 0)),
            "contraste": float(np.percentile(gris, 95) - np.percentile(gris, 5))}


def senales_rejilla(rej):
    confs = [c.confianza for c in rej.celdas] or [0.0]
    return {"f": rej.n_filas, "c": rej.n_columnas, "conf": rej.confianza, "min": float(min(confs)),
            "med": float(sorted(confs)[len(confs) // 2]), "ntok": len(rej.tokens), "nceld": len(rej.celdas)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-de", nargs="+", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    import cv2
    import numpy as np
    from legereocr.motores.descarga import ruta_modelo
    from legereocr.tablas.estructura import EstructuraSLANet, LADO_SLANEXT, VOCAB_SLANET
    s = EstructuraSLANet(ruta_modelo("tabla_slanet", MODELOS))
    x = EstructuraSLANet(ruta_modelo("tabla_slanext_wired", MODELOS), vocabulario=list(VOCAB_SLANET),
                         lado=LADO_SLANEXT, bbox_por_eje=True)
    claves = []
    for p in a.ids_de:
        for l in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            claves.append((r["banco"], r["id"]))
    hechos = set()
    if a.salida.exists():
        hechos = {(r["banco"], r["id"]) for r in map(json.loads, a.salida.read_text(encoding="utf-8").splitlines())}
    with a.salida.open("a", encoding="utf-8") as fh:
        for banco, id_ in claves:
            if (banco, id_) in hechos:
                continue
            img = cv2.imdecode(np.fromfile(str(MUESTRAS / banco / (id_ + ".png")), np.uint8), cv2.IMREAD_COLOR)
            if max(img.shape[:2]) < 1100:
                img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            r = {"banco": banco, "id": id_, "img": senales_imagen(img),
                 "s": senales_rejilla(s.rejilla(img)), "x": senales_rejilla(x.rejilla(img))}
            fh.write(json.dumps(r) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
