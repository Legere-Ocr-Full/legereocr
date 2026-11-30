"""Niveles de tinta y papel: fotometría extrema (página lavada, zonas oscuras, poca luz).

Es la versión cerrada de lo que hace a mano quien rescata una foto con el editor del celular («sube el negro, baja
las sombras, sube los blancos» y repite): en cada zona se estima el nivel local del papel ``P`` y el de la tinta ``T``
y se estira ``(I - T) / (P - T)`` a [0, 255]; el papel queda blanco y la tinta negra aunque en esa zona hubiera
sombra o el papel estuviera lavado.

Tres piezas, todas puras (imagen → imagen) y conservadoras: la entrada que ya es buena sale IDÉNTICA.

- ``niveles_por_zona``: sobre la página, por bloques suavizados (percentiles). Equivale a aplanar el fondo y
  volver a subir el negro en un solo paso, sin la alternancia a ciegas.
- ``niveles_tras_aplanado``: tras ``aplanar_fondo``, vuelve a subir la tinta solo si quedó tenue.

El estirado por línea y el ensayo y error con variantes por línea se midieron sin ganancia y se retiraron
(``benchmark/restauracion/RESULTADOS.md`` «Fotometría 2»).
"""

from __future__ import annotations

import cv2
import numpy as np
from ..gris_bgr import es_gris_bgr, replicar
from ..percentil import percentil

_LADO_ZONAS = 1024          # las estadísticas se miden a este lado como máximo
_CELDA_PX = 96              # celda gruesa (razón tinta/papel), en la imagen reducida
_CELDA_PAPEL_PX = 32        # celda fina del papel
_PCT_PAPEL = 90.0
_PCT_TINTA = 1.5
_RANGO_MIN = 6.0            # rango papel-tinta global por debajo: no hay tinta que realzar
_CAMBIO_MIN = 6.0           # cambio máximo (niveles) por debajo del cual se devuelve la entrada tal cual

TINTA_TENUE_MAX = 100.0     # tras aplanar el fondo: tinta mediana más clara = el aplanado la dejó sin contraste (corpus con sombra: <= 82)
RAZON_TINTA_FOTO = 0.7      # en FOTOS la tinta tenue exige además tinta/papel >= esto (UVDoc: 0.2-0.68; tinta lavada medida: 0.73-0.87)



def _gris(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _percentil_por_celdas(plano: np.ndarray, celda: int, pct: float) -> np.ndarray:
    """Percentil ``pct`` de cada celda (``celda`` px de lado; los bordes sobrantes se recortan)."""
    h, w = plano.shape
    gy, gx = max(1, h // celda), max(1, w // celda)
    ys = np.linspace(0, h, gy + 1).astype(int)
    xs = np.linspace(0, w, gx + 1).astype(int)
    salida = np.empty((gy, gx), np.float32)
    for i in range(gy):
        for j in range(gx):
            salida[i, j] = percentil(plano[ys[i]:ys[i + 1], xs[j]:xs[j + 1]], pct)
    return salida


_FRANJA_FILAS = 256


def mapas_papel_tinta(img: np.ndarray, pct_tinta: float = _PCT_TINTA) -> tuple[np.ndarray, np.ndarray] | None:
    """Mapas suaves (tamaño de ``img``) de nivel de papel y de tinta; ``None`` si no hay tinta que realzar.

    El papel se mide en celdas finas (sigue manchas de sombra); la tinta en celdas gruesas y como RAZÓN tinta/papel
    (la luz es multiplicativa: la razón es casi constante), así que la tinta hereda la resolución del papel y los
    bloques sin tinta no amplifican su ruido. ``pct_tinta``: percentil del mínimo local que fija la tinta (el calco usa uno
    más bajo: ver ``_calco.PCT_TINTA_CALCO``).
    """
    gris = _gris(img)
    alto, ancho = gris.shape
    escala = min(1.0, _LADO_ZONAS / max(alto, ancho))
    # la erosión previa conserva el trazo fino que la reducción aclararía (como en el diagnóstico)
    minimo = cv2.erode(gris, np.ones((3, 3), np.uint8))
    if escala < 1.0:
        tam = (max(1, int(ancho * escala)), max(1, int(alto * escala)))
        gris_r = cv2.resize(gris, tam, interpolation=cv2.INTER_AREA)
        minimo_r = cv2.resize(minimo, tam, interpolation=cv2.INTER_AREA)
    else:
        gris_r, minimo_r = gris, minimo
    papel_c = _percentil_por_celdas(gris_r, _CELDA_PAPEL_PX, _PCT_PAPEL)
    papel_g = _percentil_por_celdas(gris_r, _CELDA_PX, _PCT_PAPEL)
    tinta_g = _percentil_por_celdas(minimo_r, _CELDA_PX, pct_tinta)
    rango = papel_g - tinta_g
    validas = rango >= max(0.6 * float(np.percentile(rango, 75.0)), _RANGO_MIN)
    if not validas.any() or float(np.median(rango[validas])) < _RANGO_MIN:
        return None
    razon = np.clip(tinta_g / np.maximum(papel_g, 1.0), 0.0, 0.98)
    razon = np.where(validas, razon, float(np.median(razon[validas]))).astype(np.float32)
    razon = cv2.blur(razon, (3, 3), borderType=cv2.BORDER_REPLICATE)
    papel_c = cv2.blur(papel_c, (3, 3), borderType=cv2.BORDER_REPLICATE)
    papel = np.maximum(cv2.resize(papel_c, (ancho, alto), interpolation=cv2.INTER_LINEAR), 1.0)
    razon_m = cv2.resize(razon, (ancho, alto), interpolation=cv2.INTER_LINEAR)
    razon_m *= papel          # en sitio: tinta = papel * razon (producto conmutativo, idéntico); sin un tercer mapa de página entera
    return papel, razon_m


def niveles_por_zona(img: np.ndarray, mapas: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Estira por zona ``(I - tinta) / (papel - tinta)``; devuelve la MISMA ``img`` si el cambio es despreciable.

    En color aplica el mismo mapa a los tres canales (conserva el tono). Siempre devuelve una imagen nueva o la
    original sin tocar, nunca una vista modificada.
    """
    if mapas is None:
        mapas = mapas_papel_tinta(img)
    if mapas is None:
        return img
    papel, tinta = mapas
    # cambio máximo que produciría el estiramiento en papel y tinta (255 y 0 de destino)
    if max(float(np.max(np.abs(255.0 - papel))), float(np.max(tinta))) < _CAMBIO_MIN:
        return img
    papel -= tinta                                # el mapa de papel ya no hace falta: se reutiliza para la escala
    np.maximum(papel, np.float32(1.0), out=papel)
    escala = np.divide(np.float32(255.0), papel, out=papel)
    gris_bgr = es_gris_bgr(img)               # tres canales idénticos: se calcula UNO y se replica (idéntico bit a bit)
    canales = [img] if img.ndim == 2 else ([np.ascontiguousarray(img[:, :, 0])] if gris_bgr else cv2.split(img))
    salida = []
    for canal in canales:                       # por canal: temporales de un solo plano (más rápido que difundir en 3D)
        sal = np.empty(canal.shape, np.uint8)
        for y in range(0, canal.shape[0], _FRANJA_FILAS):     # por franjas: operación píxel a píxel (idéntico) sin un plano float32 entero
            f = canal[y:y + _FRANJA_FILAS].astype(np.float32)
            f -= tinta[y:y + _FRANJA_FILAS]
            f *= escala[y:y + _FRANJA_FILAS]
            np.clip(f, 0.0, 255.0, out=f)
            sal[y:y + _FRANJA_FILAS] = f
        salida.append(sal)
    if gris_bgr:
        return replicar(salida[0])
    return salida[0] if img.ndim == 2 else cv2.merge(salida)


def niveles_tras_aplanado(img: np.ndarray, tinta_max: float = TINTA_TENUE_MAX, razon_min: float | None = None) -> np.ndarray:
    """Segunda mano de ``niveles_por_zona`` solo si el aplanado de fondo dejó la tinta tenue.

    El aplanado quita la sombra pero conserva la razón tinta/papel: con tinta lavada (razón > 0.7) queda un contraste de
    ~25 niveles que el detector no ve (medido: CER 0.026 frente a 0.007 sin tocar). Si la tinta mediana sigue más clara que
    ``tinta_max`` se estira por zona; con tinta oscura (la página sana) devuelve la MISMA ``img``.

    ``razon_min`` (solo fotos): además la tinta mediana debe ser >= ``razon_min`` x el papel mediano. En una foto el desenfoque y
    el JPEG suben la «tinta» local a 100-155 sobre papel 250 (razón 0.2-0.68) sin que la tinta esté lavada, y estirar por zona
    empeoraba el CER (UVDoc 0.081 a 0.089).
    """
    mapas = mapas_papel_tinta(img)
    if mapas is None:
        return img
    tinta = float(np.median(mapas[1]))
    if tinta <= tinta_max:
        return img
    if razon_min is not None and tinta < razon_min * float(np.median(mapas[0])):
        return img
    return niveles_por_zona(img, mapas)
