"""Detecta lineas de texto (Detector de Legere, det v6 tiny) en una carpeta de imagenes y las guarda como
{archivo: [[x0,y0,x1,y1], ...]} (solo cajas; el orden de lectura no necesita texto).
Uso: python -I orden_lineas.py CARPETA SALIDA.json [LIMITE_LADO=1600]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from legereocr.motores.deteccion import Detector  # noqa: E402

det = Detector(RAIZ / "modelos" / "PP-OCRv6_tiny_det.onnx")
lado = int(sys.argv[3]) if len(sys.argv) > 3 else 1600
salida = {}
for f in sorted(Path(sys.argv[1]).iterdir()):
    if f.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        continue
    img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
    cajas = det.detectar(img, limite_lado=lado)
    salida[f.name] = [[float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())]
                      for c in cajas]
Path(sys.argv[2]).write_text(json.dumps(salida), encoding="utf-8")
print(len(salida), "paginas;", sum(len(v) for v in salida.values()), "lineas")
