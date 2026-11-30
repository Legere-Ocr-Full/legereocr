"""Páginas grises guardadas como BGR (B == G == R): trabajar UN canal y replicarlo da el MISMO resultado bit a bit.

Los núcleos de cv2 que usa el preproceso (``warpAffine``, ``resize``, ``medianBlur``…) tratan cada canal por separado, y
las operaciones elementales de numpy también; con tres canales idénticos el resultado de los tres es idéntico, así que
basta calcular uno y replicarlo con ``cv2.merge``: un tercio del trabajo y de la memoria temporal. NO sirve para lo que
mezcla canales (bilateral, conversiones de color, CLAHE en LAB): ahí se queda el camino de tres canales.
"""
from __future__ import annotations

import weakref
from typing import Callable

import cv2
import numpy as np

_TROZO = 64          # filas por muestra del descarte rápido
_MIN_PIXELES = 400_000   # por debajo de ~0.4 MPx comprobar y replicar cuesta más de lo que ahorra


# Arreglos que ya se sabe grises (por su origen o por una comprobación previa): id -> referencia débil. La bandera vale
# por OBJETO; una copia, una vista o el resultado de una operación de color no están aquí y se vuelven a comprobar.
# Nadie debe modificar en sitio un arreglo marcado de forma que rompa B == G == R.
_ACTIVO = True       # interruptores internos (solo para medir A-B)
_CACHE = True
_CONOCIDAS: dict[int, "weakref.ref[np.ndarray]"] = {}


def marcar_gris(img: np.ndarray) -> np.ndarray:
    """Declara que ``img`` (BGR uint8 contiguo) es gris por construcción; devuelve la misma ``img``."""
    if img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8 and img.shape[0] * img.shape[1] >= _MIN_PIXELES:
        clave = id(img)
        try:
            _CONOCIDAS[clave] = weakref.ref(img, lambda _r, k=clave: _CONOCIDAS.pop(k, None))
        except TypeError:
            pass
    return img


def _marcada(img: np.ndarray) -> bool:
    ref = _CONOCIDAS.get(id(img))
    return ref is not None and ref() is img


def gris_por_cabecera(datos: np.ndarray) -> bool:
    """``True`` si la CABECERA del archivo (PNG de tipo de color 0/4, JPEG de un componente) garantiza una imagen gris.

    ``IMREAD_COLOR`` de una imagen así replica el gris en los tres canales (sin ICC ni gamma), luego B == G == R.
    """
    n = int(datos.size)
    if n > 26 and bytes(datos[:8]) == bytes((0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A)):
        return int(datos[25]) in (0, 4)
    if n > 4 and datos[0] == 0xFF and datos[1] == 0xD8:
        i = 2
        while i + 9 < n:
            if datos[i] != 0xFF:
                return False
            m = int(datos[i + 1])
            if m == 0xFF:
                i += 1
                continue
            if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                return int(datos[i + 9]) == 1
            if m == 0xDA:
                return False
            i += 2 + (int(datos[i + 2]) << 8 | int(datos[i + 3]))
    return False


def es_gris_bgr(img: np.ndarray) -> bool:
    """``True`` si ``img`` es uint8 de 3 canales con B == G == R en TODOS los píxeles (exacto, sin muestreo).

    Descarte rápido: unas cuantas franjas repartidas por la página (una página en color casi nunca pasa de ahí);
    solo si todas son grises se recorre la imagen entera (~17 ms en 8 MPx).
    """
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        return False
    alto, ancho = img.shape[:2]
    if alto * ancho < _MIN_PIXELES:
        return False
    if _CACHE and _marcada(img):
        return True
    for y in np.linspace(0, max(alto - _TROZO, 0), 8).astype(int):
        if not _canales_iguales(img[y:y + _TROZO]):
            return False
    if _canales_iguales(img):
        marcar_gris(img)
        return True
    return False


def _canales_iguales(img: np.ndarray) -> bool:
    plano = np.ascontiguousarray(img).reshape(img.shape[0], -1) if not img.flags.c_contiguous else img.reshape(img.shape[0], -1)
    return bool(np.array_equal(plano[:, 0::3], plano[:, 1::3]) and np.array_equal(plano[:, 1::3], plano[:, 2::3]))


def replicar(canal: np.ndarray) -> np.ndarray:
    """Un canal uint8 → BGR contiguo con los tres iguales."""
    return marcar_gris(cv2.merge((canal, canal, canal)))


def en_un_canal(funcion: Callable[[np.ndarray], np.ndarray], img: np.ndarray) -> np.ndarray:
    """``funcion(img)``; si ``img`` es gris en BGR y ``funcion`` actúa por canal, la calcula sobre uno y replica.

    El llamador garantiza que ``funcion`` es independiente por canal y que devuelve uint8 de un canal con uno de entrada.
    """
    if es_gris_bgr(img):
        uno = funcion(np.ascontiguousarray(img[:, :, 0]))
        if uno.ndim == 2 and uno.dtype == np.uint8:
            return replicar(uno)
    return funcion(img)


def borde_uniforme(valor) -> float | None:
    """Valor escalar de ``borderValue`` si sus tres primeros componentes coinciden (si no, ``None``)."""
    if np.isscalar(valor):
        return float(valor)
    v = tuple(valor)
    if len(v) >= 3 and v[0] == v[1] == v[2]:
        return float(v[0])
    return None
