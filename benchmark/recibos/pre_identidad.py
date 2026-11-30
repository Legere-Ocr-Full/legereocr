"""Cuenta, por banco de imagenes, cuantas paginas salen de ``pre.corregir`` BIT A BIT iguales con el aplanado/diagnostico
antiguo (``LEGERE_APLANAR_ROBUSTO=0``) y con el nuevo (``=1``). Sin OCR: prueba barata de que un cambio de ``pre`` no toca un banco.

    python -I -X utf8 benchmark/recibos/pre_identidad.py NOMBRE=CARPETA_O_BANCO.json [...] [--max N]

Cada argumento es una carpeta de imagenes (png/jpg) o un JSON de ``benchmark/fotos/armar_banco.py`` (campo ``img``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def imagenes(origen: str) -> list[Path]:
    p = Path(origen)
    if p.suffix == ".json":
        return [Path(x["img"]) for x in json.loads(p.read_text(encoding="utf8"))]
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in (".png", ".jpg", ".jpeg"))


def corregida(img, clave: str):
    from legereocr import pre
    if clave == "antiguo":
        os.environ["LEGERE_APLANAR_ROBUSTO"] = "0"
    else:
        os.environ["LEGERE_APLANAR_ROBUSTO"] = "1"      # opt-in desde el 23-oct
    diag = pre.diagnosticar(img, exif_camara=False, cjk=False)
    out, _ = pre.corregir(img, dict(diag), modelos_dir=os.environ.get("LEGERE_MODELOS"))
    return out, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bancos", nargs="+")
    ap.add_argument("--max", type=int, default=100000)
    a = ap.parse_args()
    for arg in a.bancos:
        nombre, _, origen = arg.partition("=")
        fs = imagenes(origen)[: a.max]
        igual = distinta = 0
        cambia_bandera = 0
        for f in fs:
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            a1, d1 = corregida(img, "antiguo")
            a2, d2 = corregida(img, "nuevo")
            if a1.shape == a2.shape and np.array_equal(a1, a2):
                igual += 1
            else:
                distinta += 1
                cambia_bandera += d1["iluminacion_desigual"] != d2["iluminacion_desigual"]
        print(f"{nombre}: {len(fs)} imagenes, identicas {igual}, distintas {distinta} "
              f"(de ellas con otra bandera iluminacion_desigual {cambia_bandera})", flush=True)


if __name__ == "__main__":
    main()
