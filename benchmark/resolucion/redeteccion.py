r"""Experimento: volver a detectar de forma adaptativa cuando hay pocas cajas para la tinta que muestra la página.

Indicador ``huerfana``: fracción de la tinta (máscara local, cerrada en bloques de línea) que queda FUERA de toda caja
detectada. Si supera ``UMBRAL`` se detecta otra vez (a otro lado o con ``det_v6_medium``) y se queda con el resultado
que deja menos tinta huérfana. ``instalar(spec)`` parchea ``Detector.detectar`` (solo para el experimento).
spec: ``log`` (solo mide) | ``<lado>`` (mismo detector a ese lado) | ``medium`` | ``medium@<lado>``, y ``:T=0.3`` al final.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ESTADO: dict = {}
UMBRAL = 0.30
RAIZ = Path(__file__).resolve().parents[2]


def huerfana(img: np.ndarray, cajas, lado: int = 1000) -> tuple[float, float]:
    """``(fracción de tinta fuera de cajas, tinta total como fracción de la página)`` sobre una copia reducida."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = min(1.0, lado / max(g.shape))
    if f < 1.0:
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    g = cv2.medianBlur(g, 3)
    tinta = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8)
    tinta = cv2.morphologyEx(tinta, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)))
    n, et, est, _ = cv2.connectedComponentsWithStats(tinta, connectivity=8)
    area_min = max(12, int(1.5e-5 * g.shape[0] * g.shape[1] * 4))
    util = np.zeros(n, bool)
    util[1:] = est[1:, cv2.CC_STAT_AREA] >= area_min
    mascara = util[et]
    cubierto = np.zeros(g.shape, np.uint8)
    for c in cajas:
        cv2.fillPoly(cubierto, [np.round(np.asarray(c) * f).astype(np.int32)], 255)
    cubierto = cv2.dilate(cubierto, np.ones((5, 5), np.uint8))
    total = float(mascara.sum())
    if total == 0:
        return 0.0, 0.0
    return float((mascara & (cubierto == 0)).sum()) / total, total / mascara.size


def instalar(spec: str) -> None:
    from dataclasses import replace

    from legereocr.motores import deteccion
    from legereocr.motores.descarga import ruta_modelo  # noqa: F401  (ruta de modelos)

    original = deteccion.Detector.detectar
    umbral = UMBRAL
    if ":T=" in spec:
        spec, t = spec.split(":T=")
        umbral = float(t)
    medium = {}
    forzar = spec.endswith("!")      # cota superior: siempre se usa la segunda detección
    spec = spec.rstrip("!")

    def alterno(self, img, limite):
        if spec == "log":
            return None
        modelo, _, lado = spec.partition("@")
        if modelo.isdigit():
            return original(self, img, limite_lado=int(modelo))
        if "m" not in medium:
            medium["m"] = deteccion.Detector(
                RAIZ / "modelos" / "PP-OCRv6_medium_det.onnx", self._perfil)
        return original(medium["m"], img, limite_lado=int(lado) if lado else limite)

    def detectar(self, img_bgr, limite_lado=None):
        cajas = original(self, img_bgr, limite_lado=limite_lado)
        img = deteccion.asegurar_bgr(np.asarray(img_bgr))
        h, tinta = huerfana(img, cajas)
        ESTADO.update(huerfana=round(h, 3), tinta=round(tinta, 4), n=len(cajas), re=False)
        if spec == "log" or h <= umbral:
            return cajas
        otras = alterno(self, img, int(limite_lado or self._limite))
        h2, _ = huerfana(img, otras)
        ESTADO.update(re=True, huerfana2=round(h2, 3), n2=len(otras))
        return otras if (forzar or h2 < h) else cajas

    deteccion.Detector.detectar = detectar
