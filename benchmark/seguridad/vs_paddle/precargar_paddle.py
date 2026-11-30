"""Construcción de la imagen (CON red): instancia los pipelines por defecto y los corre sobre
una imagen sintética para que PaddleX descargue y deje en caché todos sus modelos."""

import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from paddleocr import PaddleOCR, PPStructureV3

with tempfile.TemporaryDirectory() as tmp:
    ruta = Path(tmp) / "prueba.png"
    img = Image.new("RGB", (640, 200), "white")
    ImageDraw.Draw(img).text((20, 80), "Prueba 202600000926", fill="black")
    img.save(ruta)
    list(PaddleOCR(engine="onnxruntime").predict(str(ruta)))
    list(PPStructureV3(engine="onnxruntime", use_formula_recognition=False).predict(str(ruta)))
print("modelos precargados")
