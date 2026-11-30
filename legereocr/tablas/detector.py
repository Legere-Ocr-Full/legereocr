"""Detección de regiones de tabla con PP-DocLayout-S (PicoDet-S, 23 clases) sobre ONNX.

Pre/post-proceso verificado contra las fuentes primarias (jun 2026):

* ``inference.yml`` oficial de PP-DocLayout-S (HuggingFace PaddlePaddle/PP-DocLayout-S):
  Resize fijo a 480x480 (``keep_ratio: false``, ``interp: 2`` = INTER_CUBIC) +
  NormalizeImage ImageNet (``is_scale: true``) + Permute. El predictor de
  PaddleX lee la imagen en **RGB** (``ReadImage(format="RGB")`` en
  ``paddlex/inference/models/object_detection/predictor.py``) — al revés que
  los modelos PaddleOCR del pipeline (BGR): aquí SÍ se invierte el orden de
  canales.
* El grafo exportado lleva el postproceso (MultiClassNMS) DENTRO: entradas
  ``image`` [1,3,480,480] y ``scale_factor`` [1,2] (convención PaddleDetection:
  ``[escala_y, escala_x]`` = [480/alto, 480/ancho]); salidas ``[N,6]`` con
  ``(clase, score, x0, y0, x1, y1)`` ya reescaladas a píxeles ORIGINALES y el
  número de cajas válidas. Verificado empíricamente: una tabla dibujada en
  (160,600)-(1580,950) sale como clase 8 a ±8 px.

El módulo es agnóstico al contenido: detecta las 23 clases del modelo y
``regiones_tabla`` filtra solo la clase ``table`` (índice 8 del label_list
oficial). La sesión ONNX se carga PEREZOSA (primera inferencia).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from legereocr.motores.sesiones import crear_sesion

_log = logging.getLogger("legereocr.tablas.detector")

# label_list oficial de PP-DocLayout-S (inference.yml, 23 clases, orden = id).
CLASES_LAYOUT = (
    "paragraph_title", "image", "text", "number", "abstract", "content",
    "figure_title", "formula", "table", "table_title", "reference",
    "doc_title", "footnote", "header", "algorithm", "footer", "seal",
    "chart_title", "chart", "formula_number", "header_image", "footer_image",
    "aside_text",
)
CLASE_TABLA = CLASES_LAYOUT.index("table")          # 8
# Clases de CONTENIDO GRÁFICO (no texto ni tabla): se recortan y se reinsertan
# como imagen en el PDF transcrito. Excluye los rótulos ``*_title`` (son TEXTO)
# y, por supuesto, table/text/paragraph/formula. Decisión del usuario (jun 2026):
# "todo lo gráfico menos fondos" — fotos, gráficos, sellos/firmas y membretes.
CLASES_FIGURA = frozenset({"image", "chart", "seal", "header_image",
                           "footer_image"})
# Clases de TEXTO (todo lo que el modelo lee como texto, no gráfico). Sirven de
# árbitro: una "figura" mayormente cubierta por una región de texto MÁS confiable
# es en realidad texto mal etiquetado (el NMS de PP-DocLayout es por-clase y no
# resuelve esa competencia). ``table`` NO va aquí: lo dirime la capa de tablas.
CLASES_TEXTO = frozenset({
    "paragraph_title", "text", "number", "abstract", "content", "figure_title",
    "formula", "table_title", "reference", "doc_title", "footnote", "header",
    "algorithm", "footer", "chart_title", "formula_number", "aside_text",
})
# draw_threshold oficial del inference.yml; por debajo el modelo emite mucho
# candidato débil (su score_threshold interno del NMS es 0.3).
UMBRAL_REGION_DEFECTO = 0.5
_LADO_ENTRADA = 480

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class RegionLayout:
    """Región detectada por el modelo de layout, en píxeles de la imagen dada."""

    clase: str                                   # nombre del label_list
    clase_id: int
    confianza: float
    caja: tuple[float, float, float, float]      # x0, y0, x1, y1


class DetectorLayout:
    """PP-DocLayout-S: regiones de layout de una página (la sesión carga perezosa)."""

    def __init__(self, ruta_onnx: str | Path, perfil=None):
        self._ruta = Path(ruta_onnx)
        self._perfil = perfil
        self._candado = threading.Lock()
        self._sesion = None

    def _asegurar_sesion(self):
        if self._sesion is None:
            with self._candado:
                if self._sesion is None:
                    self._sesion = crear_sesion(self._ruta, self._perfil)
        return self._sesion

    def regiones(self, img_bgr: np.ndarray,
                 umbral: float = UMBRAL_REGION_DEFECTO) -> list[RegionLayout]:
        """Todas las regiones con score >= ``umbral``, en píxeles de ``img_bgr``."""
        if img_bgr is None or img_bgr.size == 0:
            return []
        if img_bgr.ndim == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        alto, ancho = img_bgr.shape[:2]

        # RGB (convención PaddleX/PaddleDetection — NO la BGR de PaddleOCR).
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        redim = cv2.resize(rgb, (_LADO_ENTRADA, _LADO_ENTRADA),
                           interpolation=cv2.INTER_CUBIC)
        norm = (redim.astype(np.float32) / 255.0 - _MEAN) / _STD
        tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[np.newaxis, ...])
        # [escala_y, escala_x]: el NMS interno divide por estos factores y las
        # cajas salen ya en píxeles de la imagen original.
        escala = np.array([[_LADO_ENTRADA / alto, _LADO_ENTRADA / ancho]],
                          dtype=np.float32)

        sesion = self._asegurar_sesion()
        cajas, _n = sesion.run(None, {"image": tensor, "scale_factor": escala})

        regiones: list[RegionLayout] = []
        for fila in np.asarray(cajas).reshape(-1, 6):
            clase_id, score = int(fila[0]), float(fila[1])
            if score < umbral or clase_id < 0:
                continue
            x0 = float(np.clip(fila[2], 0, ancho))
            y0 = float(np.clip(fila[3], 0, alto))
            x1 = float(np.clip(fila[4], 0, ancho))
            y1 = float(np.clip(fila[5], 0, alto))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            nombre = (CLASES_LAYOUT[clase_id] if clase_id < len(CLASES_LAYOUT)
                      else f"clase_{clase_id}")
            regiones.append(RegionLayout(nombre, clase_id, score, (x0, y0, x1, y1)))
        regiones.sort(key=lambda r: (r.caja[1], r.caja[0]))
        return regiones

    def regiones_tabla(self, img_bgr: np.ndarray,
                       umbral: float = UMBRAL_REGION_DEFECTO) -> list[RegionLayout]:
        """Solo las regiones de la clase ``table``, en orden de lectura (y, x)."""
        return [r for r in self.regiones(img_bgr, umbral)
                if r.clase == "table"]

    def regiones_figura(self, img_bgr: np.ndarray,
                        umbral: float = UMBRAL_REGION_DEFECTO) -> list[RegionLayout]:
        """Regiones de CONTENIDO GRÁFICO (``CLASES_FIGURA``), en orden (y, x)."""
        return [r for r in self.regiones(img_bgr, umbral)
                if r.clase in CLASES_FIGURA]


# label_list oficial de PP-DocLayout_plus-L (inference.yml, 20 clases, orden = id).
CLASES_LAYOUT_L = (
    "paragraph_title", "image", "text", "number", "abstract", "content",
    "figure_title", "formula", "table", "reference", "doc_title", "footnote",
    "header", "algorithm", "footer", "seal", "chart", "formula_number",
    "aside_text", "reference_content",
)
_LADO_ENTRADA_DETR = 800


class DetectorLayoutDETR(DetectorLayout):
    """PP-DocLayout_plus-L (RT-DETR, 800x800, RGB sin normalizar), mismas regiones que ``DetectorLayout``.

    Entradas del grafo ONNX oficial: ``image`` [1,3,800,800], ``im_shape`` y ``scale_factor``; salida
    ``[N,6+]`` con ``(clase, score, x0, y0, x1, y1)`` en píxeles de la imagen original. Las clases se
    devuelven con su nombre; ``clase_id`` es el índice de ``CLASES_LAYOUT`` (-1 si el modelo tiene una
    clase que S no conoce), de modo que el resto del módulo trata igual a S y a L.
    """

    def __init__(self, ruta_onnx: str | Path, perfil=None, clases: tuple[str, ...] = CLASES_LAYOUT_L,
                 fuente=None):
        super().__init__(ruta_onnx, perfil)
        self._clases = clases
        self._fuente = fuente      # LayoutV3 compartida: da las filas ya inferidas (sin sesión propia)

    def regiones(self, img_bgr: np.ndarray,
                 umbral: float = UMBRAL_REGION_DEFECTO) -> list[RegionLayout]:
        if img_bgr is None or img_bgr.size == 0:
            return []
        if img_bgr.ndim == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        alto, ancho = img_bgr.shape[:2]
        if self._fuente is not None:
            cajas = self._fuente.filas(img_bgr)
        else:
            lado = _LADO_ENTRADA_DETR
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            redim = cv2.resize(rgb, (lado, lado), interpolation=cv2.INTER_CUBIC)
            tensor = np.ascontiguousarray((redim.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...])
            sesion = self._asegurar_sesion()
            entradas = {"image": tensor,
                        "im_shape": np.array([[lado, lado]], dtype=np.float32),
                        "scale_factor": np.array([[lado / alto, lado / ancho]], dtype=np.float32)}
            nombres = {i.name for i in sesion.get_inputs()}
            cajas = sesion.run(None, {k: v for k, v in entradas.items() if k in nombres})[0]
        regiones: list[RegionLayout] = []
        filas = np.asarray(cajas)
        for fila in (filas.reshape(len(filas), -1) if filas.size else ()):   # página sin tinta: 0 filas
            clase_id, score = int(fila[0]), float(fila[1])
            if score < umbral or not 0 <= clase_id < len(self._clases):
                continue
            x0, y0 = float(np.clip(fila[2], 0, ancho)), float(np.clip(fila[3], 0, alto))
            x1, y1 = float(np.clip(fila[4], 0, ancho)), float(np.clip(fila[5], 0, alto))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            nombre = self._clases[clase_id]
            canon = CLASES_LAYOUT.index(nombre) if nombre in CLASES_LAYOUT else -1
            regiones.append(RegionLayout(nombre, canon, score, (x0, y0, x1, y1)))
        regiones.sort(key=lambda r: (r.caja[1], r.caja[0]))
        return regiones


class DetectorLayoutUnion:
    """Une las regiones de varios detectores (S ∪ L); el consumidor deduplica por IoU."""

    def __init__(self, detectores: list):
        self._detectores = detectores

    def regiones(self, img_bgr: np.ndarray, umbral: float = UMBRAL_REGION_DEFECTO) -> list[RegionLayout]:
        todas = [r for d in self._detectores for r in d.regiones(img_bgr, umbral)]
        todas.sort(key=lambda r: (r.caja[1], r.caja[0]))
        return todas

    def regiones_tabla(self, img_bgr: np.ndarray, umbral: float = UMBRAL_REGION_DEFECTO) -> list[RegionLayout]:
        return [r for r in self.regiones(img_bgr, umbral) if r.clase == "table"]

    def regiones_figura(self, img_bgr: np.ndarray, umbral: float = UMBRAL_REGION_DEFECTO) -> list[RegionLayout]:
        return [r for r in self.regiones(img_bgr, umbral) if r.clase in CLASES_FIGURA]
