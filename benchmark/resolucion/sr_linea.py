r"""Superresolución por línea (experimento): ampliadores x2 para el re-OCR de las dudosas.

Cada ampliador recibe el recorte BGR uint8 de una línea y devuelve el recorte BGR uint8 ampliado 2x.
Los modelos se cargan de ``<descargas>\`` (descargados, escaneados y con sha256 en
``RESULTADOS-SR.md``); nada de esto vive en ``legereocr/``.
"""
from __future__ import annotations

import sys
import os
import time
from pathlib import Path

import cv2
import numpy as np

DESCARGAS = Path(os.environ.get("LEGERE_SR_DIR", (os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados)."))))
RUTAS = {"esrgan": DESCARGAS / "sr_realesrgan" / "real_esrgan_x2.onnx",
         "swin": DESCARGAS / "sr_swin2sr" / "model.onnx"}
_sesiones: dict = {}
SEGUNDOS = {"n": 0, "t": 0.0}


def lanczos(rec: np.ndarray) -> np.ndarray:
    return cv2.resize(rec, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)


def unsharp(rec: np.ndarray, sigma: float = 1.0, cantidad: float = 0.6) -> np.ndarray:
    g = lanczos(rec)
    borroso = cv2.GaussianBlur(g, (0, 0), sigma)
    return cv2.addWeighted(g, 1.0 + cantidad, borroso, -cantidad, 0)


def _sesion(clave: str):
    if clave not in _sesiones:
        import onnxruntime as ort
        op = ort.SessionOptions()
        op.intra_op_num_threads = int(os.environ.get("LEGERE_SR_HILOS", "4"))
        op.enable_mem_pattern = False
        _sesiones[clave] = ort.InferenceSession(str(RUTAS[clave]), op, providers=["CPUExecutionProvider"])
    return _sesiones[clave]


def _modelo(rec: np.ndarray, clave: str, multiplo: int) -> np.ndarray:
    t0 = time.perf_counter()
    alto, ancho = rec.shape[:2]
    pa, pb = (-alto) % multiplo, (-ancho) % multiplo
    x = cv2.copyMakeBorder(rec, 0, pa, 0, pb, cv2.BORDER_REPLICATE) if pa or pb else rec
    x = np.ascontiguousarray(x[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    s = _sesion(clave)
    y = s.run(None, {s.get_inputs()[0].name: x})[0][0]
    y = (np.clip(y, 0, 1) * 255.0 + 0.5).astype(np.uint8).transpose(1, 2, 0)[:, :, ::-1]
    SEGUNDOS["n"] += 1
    SEGUNDOS["t"] += time.perf_counter() - t0
    return np.ascontiguousarray(y[: alto * 2, : ancho * 2])


def esrgan(rec: np.ndarray) -> np.ndarray:
    return _modelo(rec, "esrgan", 2)


def swin(rec: np.ndarray) -> np.ndarray:
    return _modelo(rec, "swin", 8)


AMPLIADORES = {"lanczos": lanczos, "unsharp": unsharp, "esrgan": esrgan, "swin": swin}


class ProxyCv2:
    """Sustituye ``api.cv2`` solo para el ``resize`` del re-OCR (Lanczos, fx=2, sin dsize)."""

    def __init__(self, ampliar):
        self._ampliar = ampliar

    def resize(self, src, dsize=None, fx=0, fy=0, interpolation=None, **kw):
        if dsize is None and fx == 2.0 and fy == 2.0 and interpolation == cv2.INTER_LANCZOS4:
            return self._ampliar(src)
        return cv2.resize(src, dsize, fx=fx, fy=fy, interpolation=interpolation, **kw)

    def __getattr__(self, nombre):
        return getattr(cv2, nombre)


def instalar(nombre: str) -> None:
    """Hace que el re-OCR de ``legereocr.api`` use el ampliador ``nombre``."""
    from legereocr import api
    if nombre != "lanczos":
        api.cv2 = ProxyCv2(AMPLIADORES[nombre])
