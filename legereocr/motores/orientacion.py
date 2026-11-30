"""Clasificadores de orientación: página (doc_ori 0/90/180/270) y línea (0/180).

Preproceso verificado contra fuentes primarias y empíricamente (jun-2026):

* **doc_ori** (PP-LCNet_x1_0_doc_ori, inference.yml oficial de PaddleX):
  resize del lado corto a 256, crop central 224, ``x/255`` y normalización
  ImageNet, NCHW; etiquetas ``['0','90','180','270']``. PaddleClas entrena en
  RGB (``to_rgb``), así que aquí se invierte el BGR del pipeline; sobre
  documentos (cuasi grises) ambas órdenes dan probabilidades idénticas.
* **textline_ori** (ch_PP-LCNet_x0_25, RapidOCR text_cls.py para PPOCRV5):
  shape fija [3, 80, 160], resize a alto 80 conservando ratio con tope 160,
  ``(x/255 - 0.5)/0.5`` en BGR y padding de ceros; etiquetas ``['0','180']``.

Semántica (verificada rotando texto sintético): la etiqueta son los grados que
la imagen está rotada EN SENTIDO HORARIO respecto a su posición correcta; la
corrección es ``np.rot90(img, k=angulo // 90)`` (antihorario) o, en horario,
rotar ``(360 - angulo) % 360`` grados. Ambos modelos emiten probabilidades.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path

import cv2
import numpy as np

from .deteccion import asegurar_bgr
from .reconocimiento import softmax_si_hace_falta
from .sesiones import crear_sesion

UMBRAL_CONFIANZA = 0.6
ETIQUETAS_PAGINA = (0, 90, 180, 270)
ETIQUETAS_LINEA = (0, 180)
_LADO_CORTO_PAGINA = 256
_CROP_PAGINA = 224
_ALTO_LINEA = 80
_ANCHO_LINEA = 160
_LOTE_LINEAS = 16
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preparar_pagina(img_bgr: np.ndarray) -> np.ndarray:
    """BGR → tensor [1,3,224,224]: lado corto 256, RGB, crop central, ImageNet.

    El resize va ANTES del cambio de canales: invertir primero crea una vista
    con stride negativo que el binding de OpenCV copia entera a memoria contigua
    (~25 MB por página carta a 300 DPI, ~32 ms); sobre la imagen ya reducida el
    ``cvtColor`` cuesta microsegundos y el tensor resultante es bit-idéntico
    (resize e intercambio de canales conmutan: operan por canal).
    """
    bgr = asegurar_bgr(np.asarray(img_bgr))
    alto, ancho = bgr.shape[:2]
    escala = _LADO_CORTO_PAGINA / max(min(alto, ancho), 1)
    redim = cv2.resize(bgr, (max(int(round(ancho * escala)), _CROP_PAGINA),
                             max(int(round(alto * escala)), _CROP_PAGINA)))
    redim = cv2.cvtColor(redim, cv2.COLOR_BGR2RGB)
    alto_r, ancho_r = redim.shape[:2]
    y0 = (alto_r - _CROP_PAGINA) // 2
    x0 = (ancho_r - _CROP_PAGINA) // 2
    recorte = redim[y0:y0 + _CROP_PAGINA, x0:x0 + _CROP_PAGINA].astype(np.float32)
    norm = (recorte / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(norm.transpose(2, 0, 1)[np.newaxis, ...])


def preparar_linea(crop_bgr: np.ndarray) -> np.ndarray:
    """BGR → tensor [3,80,160]: alto 80 con ratio, tope 160, (x/255-0.5)/0.5, pad 0."""
    img = asegurar_bgr(np.asarray(crop_bgr))
    alto, ancho = img.shape[:2]
    ancho_r = max(1, min(_ANCHO_LINEA,
                         int(math.ceil(_ALTO_LINEA * ancho / max(alto, 1)))))
    redim = cv2.resize(img, (ancho_r, _ALTO_LINEA),
                       interpolation=cv2.INTER_LINEAR).astype(np.float32)
    redim = (redim.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    lienzo = np.zeros((3, _ALTO_LINEA, _ANCHO_LINEA), dtype=np.float32)
    lienzo[:, :, :ancho_r] = redim
    return lienzo


class Orientacion:
    """Orientación de página y de línea con carga perezosa y sesiones compartidas.

    Si la confianza del clasificador queda por debajo de 0.6 se devuelve 0
    (mejor no rotar que rotar mal). Los métodos ``*_confianza`` exponen el
    ángulo crudo y su probabilidad para quien necesite decidir distinto.
    """

    def __init__(self, ruta_doc_ori: str | Path, ruta_textline_ori: str | Path,
                 perfil=None):
        self._ruta_pagina = Path(ruta_doc_ori)
        self._ruta_linea = Path(ruta_textline_ori)
        self._perfil = perfil
        self._candado = threading.Lock()
        self._sesion_pagina = None
        self._sesion_linea = None
        self._entrada_pagina: str | None = None
        self._entrada_linea: str | None = None
        self._cerrado = False

    def _exigir_abierto(self) -> None:
        # Fuera Y dentro del candado: una precarga que esperaba el candado mientras
        # ``_cerrar`` soltaba la sesión no debe resucitarla después.
        if self._cerrado:
            raise RuntimeError("Orientacion cerrada: las sesiones ONNX ya se "
                               "liberaron (no reutilizar tras Legere.cerrar())")

    def _asegurar_pagina(self):
        self._exigir_abierto()
        if self._sesion_pagina is None:
            with self._candado:
                self._exigir_abierto()
                if self._sesion_pagina is None:
                    sesion = crear_sesion(self._ruta_pagina, self._perfil)
                    self._entrada_pagina = sesion.get_inputs()[0].name
                    self._sesion_pagina = sesion
        return self._sesion_pagina

    def _asegurar_linea(self):
        self._exigir_abierto()
        if self._sesion_linea is None:
            with self._candado:
                self._exigir_abierto()
                if self._sesion_linea is None:
                    sesion = crear_sesion(self._ruta_linea, self._perfil)
                    self._entrada_linea = sesion.get_inputs()[0].name
                    self._sesion_linea = sesion
        return self._sesion_linea

    def _cerrar(self) -> None:
        """Libera ambas sesiones ONNX (página y línea) soltando sus referencias.

        Idempotente y marca ``_cerrado``: cualquier clasificación posterior
        levanta ``RuntimeError`` claro en vez de un crash nativo. El llamador
        garantiza que no hay inferencias en vuelo.
        """
        with self._candado:
            self._cerrado = True
            self._sesion_pagina = None
            self._sesion_linea = None

    def pagina_probs(self, img: np.ndarray) -> np.ndarray:
        """Probabilidades de ``ETIQUETAS_PAGINA`` (0/90/180/270) para la página."""
        sesion = self._asegurar_pagina()
        salida = sesion.run(None, {self._entrada_pagina: preparar_pagina(img)})[0]
        return softmax_si_hace_falta(salida)[0]

    def pagina_confianza(self, img: np.ndarray) -> tuple[int, float]:
        """(ángulo crudo 0/90/180/270, probabilidad) sin aplicar el umbral."""
        probs = self.pagina_probs(img)
        indice = int(probs.argmax())
        return ETIQUETAS_PAGINA[indice], float(probs[indice])

    def pagina(self, img: np.ndarray) -> int:
        """Rotación horaria que presenta la página; 0 si la confianza < 0.6."""
        angulo, confianza = self.pagina_confianza(img)
        return angulo if confianza >= UMBRAL_CONFIANZA else 0

    def linea_confianza(self, crop: np.ndarray) -> tuple[int, float]:
        """(ángulo crudo 0/180, probabilidad) sin aplicar el umbral."""
        sesion = self._asegurar_linea()
        tensor = preparar_linea(crop)[np.newaxis, ...]
        salida = sesion.run(None, {self._entrada_linea: tensor})[0]
        probs = softmax_si_hace_falta(salida)[0]
        indice = int(probs.argmax())
        return ETIQUETAS_LINEA[indice], float(probs[indice])

    def linea(self, crop: np.ndarray) -> int:
        """Rotación (0/180) que presenta el recorte; 0 si la confianza < 0.6."""
        angulo, confianza = self.linea_confianza(crop)
        return angulo if confianza >= UMBRAL_CONFIANZA else 0

    def lineas(self, crops: list[np.ndarray],
               umbral: float = UMBRAL_CONFIANZA) -> list[int]:
        """Versión por lotes de ``linea`` (misma regla de umbral), en orden.

        ``umbral`` permite endurecer la regla: el pipeline integrado usa 0.9
        para voltear líneas 180 (criterio de RapidOCR: solo girar sobre seguro).
        """
        return self.lineas_p180(crops, umbral)[0]

    def lineas_p180(self, crops: list[np.ndarray],
                    umbral: float = UMBRAL_CONFIANZA) -> tuple[list[int], list[float]]:
        """Como ``lineas``, y además la probabilidad de 180 de cada recorte (sin costo extra)."""
        if not crops:
            return [], []
        sesion = self._asegurar_linea()
        angulos: list[int] = []
        p180: list[float] = []
        i180 = ETIQUETAS_LINEA.index(180)
        for inicio in range(0, len(crops), _LOTE_LINEAS):
            tensor = np.stack([preparar_linea(c)
                               for c in crops[inicio:inicio + _LOTE_LINEAS]])
            salida = sesion.run(None, {self._entrada_linea: tensor})[0]
            probs = softmax_si_hace_falta(salida)
            for fila in probs:
                indice = int(fila.argmax())
                angulos.append(ETIQUETAS_LINEA[indice]
                               if float(fila[indice]) >= umbral else 0)
                p180.append(float(fila[i180]))
        return angulos, p180
