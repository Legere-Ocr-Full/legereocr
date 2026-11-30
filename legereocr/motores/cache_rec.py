"""Caché EXACTA de la salida del reconocedor del motor Tesela (no repetir trabajo).

La salida del rec para una línea es función pura de (modelo, tensor de entrada); el tensor lo es de (recorte, ancho del
lienzo, versión de OpenCV). Una línea idéntica bit a bit (membrete, pie, encabezado de tabla, rótulo de formulario)
repetida en otra página del mismo proceso reutiliza la salida ya calculada: acierto = exactamente lo mismo que sin
caché, porque se devuelve el mismo arreglo que el motor entregó.

Clave: blake2b-128 de (sha256 del modelo, versión del esquema, versión de OpenCV, ancho, forma y bytes del recorte).
Alcance: el proceso (una sola caché compartida por todos los ``Reconocedor``; la clave lleva el modelo). Tope de memoria
en bytes con descarte del menos usado (LRU): ``LEGERE_CACHE_REC_MB`` (0 = apagada). Los arreglos guardados son de solo
lectura. Nada va a disco.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import cv2
import numpy as np

from .. import _entorno

VERSION_ESQUEMA = 1
MB_DEFECTO = 0


class CacheRec:
    """LRU por bytes, segura entre hilos. ``tope_bytes <= 0`` la apaga (``obtener`` siempre falla, ``poner`` no guarda)."""

    def __init__(self, tope_bytes: int):
        self.tope = max(0, int(tope_bytes))
        self._datos: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._candado = threading.Lock()
        self.aciertos = 0
        self.fallos = 0
        self.descartes = 0

    @property
    def activa(self) -> bool:
        return self.tope > 0

    @property
    def bytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._datos)

    def obtener(self, clave: bytes) -> np.ndarray | None:
        with self._candado:
            v = self._datos.get(clave)
            if v is None:
                self.fallos += 1
                return None
            self._datos.move_to_end(clave)
            self.aciertos += 1
            return v

    def poner(self, clave: bytes, salida: np.ndarray) -> None:
        n = int(salida.nbytes)
        if self.tope <= 0 or n > self.tope:
            return
        guardada = np.array(salida, copy=True, order="C")     # copia propia: el llamador puede reciclar la suya
        guardada.flags.writeable = False
        with self._candado:
            previa = self._datos.pop(clave, None)
            if previa is not None:
                self._bytes -= int(previa.nbytes)
            self._datos[clave] = guardada
            self._bytes += n
            while self._bytes > self.tope and self._datos:
                _, viejo = self._datos.popitem(last=False)
                self._bytes -= int(viejo.nbytes)
                self.descartes += 1

    def vaciar(self) -> None:
        with self._candado:
            self._datos.clear()
            self._bytes = 0

    def estadisticas(self) -> dict:
        return {"entradas": len(self._datos), "bytes": self._bytes, "tope": self.tope,
                "aciertos": self.aciertos, "fallos": self.fallos, "descartes": self.descartes}


def clave_linea(sha_modelo: str, recorte: np.ndarray, ancho: int) -> bytes:
    """Clave de una línea: todo lo que determina el tensor de entrada y el modelo que lo lee."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"rec{VERSION_ESQUEMA}|{sha_modelo}|cv{cv2.__version__}|w{int(ancho)}|{recorte.shape}|{recorte.dtype.str}".encode())
    h.update(np.ascontiguousarray(recorte).data)
    return h.digest()


_GLOBAL: CacheRec | None = None
_CERROJO_GLOBAL = threading.Lock()


def cache_global() -> CacheRec:
    """La caché del proceso; se crea con ``LEGERE_CACHE_REC_MB`` la primera vez que se pide."""
    global _GLOBAL
    if _GLOBAL is None:
        with _CERROJO_GLOBAL:
            if _GLOBAL is None:
                mb = _entorno.entero("LEGERE_CACHE_REC_MB", MB_DEFECTO, minimo=0, maximo=4096)
                _GLOBAL = CacheRec(mb * 1024 * 1024)
    return _GLOBAL


def reiniciar_global() -> None:
    """Descarta la caché del proceso (la próxima petición relee el tope del entorno). Para pruebas y A/B."""
    global _GLOBAL
    with _CERROJO_GLOBAL:
        _GLOBAL = None
