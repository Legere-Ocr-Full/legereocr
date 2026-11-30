"""Captura la ESTRUCTURA exacta del resultado de PaddleOCR 3.x (claves/tipos/shapes).

Se ejecuta con el venv hermano que SÍ tiene paddleocr real (este repo no depende
de paddle — esa es la gracia):

    .venv-paddle\\Scripts\\python.exe scripts\\capturar_estructura_paddle.py

Genera ``tests/datos/estructura_paddle_predict.json``: el espejo de referencia
contra el que ``tests/test_compat_paddle.py`` valida la fidelidad de forma del
adaptador ``legereocr.compat.paddle``. SOLO estructura (tipos, claves, dtypes,
ndim) — jamás contenido — sobre una imagen SINTÉTICA generada aquí mismo, así
que el JSON es versionable.

El descriptor es el COMPARTIDO de ``legereocr/compat/estructura.py`` (cargado
por ruta de archivo para no importar el paquete legereocr — onnxruntime no
existe en .venv-paddle): captura y test miden con la misma vara.

La instanciación replica EXACTAMENTE los kwargs del consumidor real
(configuración de referencia de Paddle): mobile det + latin rec,
sin oneDNN, sin clasificadores de orientación/unwarping.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

# Como en la configuración de referencia: DEBE ir antes de importar paddle (bug oneDNN del equipo).
os.environ.setdefault("FLAGS_use_mkldnn", "0")

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "tests" / "datos" / "estructura_paddle_predict.json"

# Texto sintético contractual (convención del repo: número SIEMPRE 202600000926).
LINEAS = [
    "ACTA DE INICIO DEL CONTRATO",
    "Contrato No. 202600000926 de 2020",
    "Valor del contrato: $25.000.000 de pesos",
]


def _cargar_describir():
    """Carga ``describir`` desde compat/estructura.py SIN importar legereocr."""
    ruta = RAIZ / "legereocr" / "compat" / "estructura.py"
    spec = importlib.util.spec_from_file_location("compat_estructura", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo.describir


def _imagen_sintetica(carpeta: str) -> str:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1400, 420), "white")
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 40)
    except OSError:
        fuente = ImageFont.load_default()
    for i, texto in enumerate(LINEAS):
        dibujo.text((70, 60 + i * 110), texto, fill="black", font=fuente)
    ruta = os.path.join(carpeta, "sintetica_compat.png")
    img.save(ruta, format="PNG")
    return ruta


def main() -> int:
    from paddleocr import PaddleOCR

    describir = _cargar_describir()
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="latin_PP-OCRv5_mobile_rec",
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    with tempfile.TemporaryDirectory(prefix="compat_paddle_") as carpeta:
        ruta = _imagen_sintetica(carpeta)
        res = ocr.predict(ruta)
        captura = {
            "paddleocr_version": getattr(
                __import__("paddleocr"), "__version__", "?"),
            "n_textos_detectados": len(res[0].get("rec_texts") or []),
            "resultado": describir(list(res)),
        }
        # El alias clásico .ocr() (deprecado en 3.x, delega en predict).
        try:
            res_ocr = ocr.ocr(ruta)
            captura["resultado_ocr"] = describir(list(res_ocr))
        except Exception as exc:  # noqa: BLE001 — informativo, no bloquea
            captura["resultado_ocr"] = {"error": f"{type(exc).__name__}: {exc}"}
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(captura, indent=2, ensure_ascii=False),
                      encoding="utf-8")
    print(f"OK estructura -> {SALIDA}")
    print(f"   paginas={captura['resultado']['n']} "
          f"textos={captura['n_textos_detectados']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
