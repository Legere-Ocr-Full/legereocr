"""Una sola sesión y una sola inferencia de PP-DocLayoutV3 por página, compartidas.

El orden de lectura (``post.orden_red``), el detector de región de tablas (``tablas.detector``) y el
Markdown por regiones consumen la MISMA salida cruda de la red: ``[N, 7] = (clase, score, x0, y0, x1, y1,
orden)``. Aquí vive la sesión (carga perezosa, con candado) y un caché LRU por contenido de la imagen:
quien llegue primero corre la red; los demás, aunque sean otros hilos del mismo ``Legere``, esperan ese
resultado en lugar de repetir la inferencia (un solo vuelo por página).

Cada consumidor filtra por su propio umbral sobre las filas guardadas (piso ``PISO_SCORE``), así que el
resultado es idéntico al de correr la red por separado.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

_log = logging.getLogger("legereocr.motores.layout_v3")
CLAVE_MODELO = "layout_v3"
PISO_SCORE = 0.05            # filas por debajo no las usa nadie
TAM_ENTRADA = 800
PAGINAS_EN_CACHE = 8

_contador_lock = threading.Lock()
_inferencias = 0
_segundos = 0.0


def inferencias_totales() -> int:
    """Cuántas inferencias de la red se han corrido en este proceso (para medir y probar)."""
    return _inferencias


def segundos_totales() -> float:
    """Tiempo de pared acumulado dentro de la red (suma de hilos)."""
    return _segundos


class LayoutV3:
    """Sesión de PP-DocLayoutV3 + caché por página. ``filas(img)`` es seguro entre hilos."""

    def __init__(self, modelos_dir: str | Path, perfil=None, *, sesion=None, avisar: bool = False):
        self._modelos_dir = Path(modelos_dir)
        self._perfil = perfil
        self._avisar = avisar
        self._sesion = sesion
        self._sesion_lista = sesion is not None
        self._candado_sesion = threading.Lock()
        self._candado = threading.Lock()
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._en_vuelo: dict[tuple, threading.Event] = {}
        self._cerrada = False

    # ---- sesión ----
    def disponible(self) -> bool:
        """¿Hay sesión utilizable? (abre el modelo si aún no; ``False`` si falta o está alterado)."""
        return self._asegurar_sesion() is not None

    def _asegurar_sesion(self):
        if not self._sesion_lista:
            with self._candado_sesion:
                if not self._sesion_lista:
                    from legereocr.post.orden_red import abrir_sesion

                    self._sesion = abrir_sesion(self._modelos_dir, self._perfil, avisar=self._avisar)
                    self._sesion_lista = True
        return self._sesion

    # ---- inferencia compartida ----
    @staticmethod
    def _clave(img_bgr: np.ndarray) -> tuple:
        digest = hashlib.blake2b(np.ascontiguousarray(img_bgr).data, digest_size=16).digest()
        return (img_bgr.shape, str(img_bgr.dtype), digest)

    def _correr(self, img_bgr: np.ndarray) -> np.ndarray:
        import cv2

        global _inferencias, _segundos
        sesion = self._asegurar_sesion()
        if sesion is None:
            raise RuntimeError("PP-DocLayoutV3 no está disponible")
        if img_bgr.ndim == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        alto, ancho = img_bgr.shape[:2]
        x = cv2.resize(img_bgr, (TAM_ENTRADA, TAM_ENTRADA), interpolation=cv2.INTER_CUBIC)
        x = np.ascontiguousarray(x[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
        entradas = {
            "im_shape": np.array([[TAM_ENTRADA, TAM_ENTRADA]], np.float32),
            "image": x,
            "scale_factor": np.array([[TAM_ENTRADA / alto, TAM_ENTRADA / ancho]], np.float32),
        }
        nombres = {i.name for i in sesion.get_inputs()} if hasattr(sesion, "get_inputs") else None
        if nombres is not None:
            entradas = {k: v for k, v in entradas.items() if k in nombres}
        t0 = time.perf_counter()
        filas = np.asarray(sesion.run(None, entradas)[0])
        dt = time.perf_counter() - t0
        filas = filas.reshape(len(filas), -1)
        with _contador_lock:
            _inferencias += 1
            _segundos += dt
        return np.ascontiguousarray(filas[filas[:, 1] >= PISO_SCORE]).copy()

    def filas(self, img_bgr: np.ndarray) -> np.ndarray:
        """Filas crudas ``(clase, score, x0, y0, x1, y1, orden, ...)`` con score >= ``PISO_SCORE``.

        Cachea por contenido de la imagen; las llamadas simultáneas sobre la misma página comparten UNA
        inferencia. El arreglo devuelto es de solo lectura (compartido).
        """
        if img_bgr is None or img_bgr.size == 0:
            return np.zeros((0, 7), np.float32)
        clave = self._clave(img_bgr)
        while True:
            with self._candado:
                if clave in self._cache:
                    self._cache.move_to_end(clave)
                    return self._cache[clave]
                espera = self._en_vuelo.get(clave)
                if espera is None:
                    self._en_vuelo[clave] = threading.Event()
                    break
            espera.wait()        # otro hilo corre esta página; al terminar, se relee el caché
        try:
            filas = self._correr(img_bgr)
            filas.flags.writeable = False
            with self._candado:
                if not self._cerrada:
                    self._cache[clave] = filas
                    while len(self._cache) > PAGINAS_EN_CACHE:
                        self._cache.popitem(last=False)
            return filas
        finally:
            with self._candado:
                self._en_vuelo.pop(clave).set()

    def regiones(self, img_bgr: np.ndarray, umbral: float | None = None):
        """``list[orden_red.Region]`` ordenadas por su índice de lectura (misma cuenta que ``detectar_regiones``)."""
        from legereocr.post.orden_red import regiones_de_filas

        return regiones_de_filas(self.filas(img_bgr), umbral)

    def cerrar(self) -> None:
        with self._candado:
            self._cerrada = True
            self._cache.clear()
        self._sesion = None


# ---- registro compartido: una instancia por (carpeta de modelos, perfil) ----

_candado_registro = threading.Lock()
_registro: dict[tuple, LayoutV3] = {}


def obtener(modelos_dir: str | Path, perfil=None, *, avisar: bool = False) -> LayoutV3:
    """La ``LayoutV3`` compartida de esa carpeta de modelos y ese perfil (se crea una vez)."""
    clave = (str(Path(modelos_dir).resolve()), id(perfil) if perfil else None)
    v3 = _registro.get(clave)
    if v3 is None:
        with _candado_registro:
            v3 = _registro.get(clave)
            if v3 is None:
                v3 = LayoutV3(modelos_dir, perfil, avisar=avisar)
                _registro[clave] = v3
    return v3


def soltar(id_perfil: int | None) -> int:
    """Quita del registro las instancias de ese perfil (lo llama ``Legere.cerrar``). Sin candado: ver
    ``tablas._soltar_extractores`` (corre desde finalizadores del gc)."""
    claves = [c for c in list(_registro) if c[1] == id_perfil]
    for clave in claves:
        v3 = _registro.pop(clave, None)
        if v3 is not None:
            v3.cerrar()
    return len(claves)
