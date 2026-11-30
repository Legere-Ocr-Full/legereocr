"""Elegir entre dos rejillas candidatas por cuánto EXPLICAN el texto de la página (geometría pura, sin dominio).

Dos motores de estructura dan una rejilla cada uno (el del defecto y TableFormer). Un selector aprendido sobre rasgos de
la imagen no superó a «TableFormer siempre» (``benchmark/tablas/RESULTADOS-tableformer-onnx-oct23.md``); aquí se mira
cada rejilla CONTRA las palabras del OCR, que no mienten sobre dónde hay texto:

* una palabra cortada por una frontera de celda es una frontera falsa;
* una palabra fuera de toda celda cae en un hueco de la rejilla;
* una celda con renglones que en las demás columnas son filas = filas de menos (``ajuste.fusiones``);
* muchas filas de la rejilla sin ninguna palabra (celdas vacías) o muchas menos filas que renglones de texto
  distintos delatan filas perdidas.

``rasgos_ajuste`` devuelve las componentes (para medirlas y calibrar los pesos) y ``puntaje`` las resume en un número
[0, 1]. ``elegir`` se queda con la candidata del defecto salvo que la otra gane por ``margen``.
"""

from __future__ import annotations
from .. import _entorno

import os

import numpy as np

from . import ajuste as _ajuste
from . import bandas as _bandas

# Pesos del puntaje (calibrados con las tablas de AJUSTE; ver ``RESULTADOS-tfselector-oct23.md``).
# Reglas horizontales como máximo para que una tabla DIGITAL pase a TableFormer (FinTabNet, sin rejilla: 0-1; el estilo
# «tres reglas» de PubTabNet: 3).
MAX_REGLAS = 1
# Qué hacer con un escaneo o una foto: ``perezoso`` (TableFormer primero, que ahí es más barato que SLANeXt, y el defecto
# solo si TableFormer ajusta mal), ``defecto`` (SLANeXt), ``tf`` (TableFormer) o ``ajuste`` (los dos siempre).
ESCANEO = "perezoso"
# Tabla digital que el defecto ya leyó con más filas que esto: no se prueba TableFormer (cuesta 2-3x y el tope de 1024
# etiquetas lo corta; medido con tablas de 60 a 400 filas).
MAX_FILAS = 120
# Una tabla digital con rejilla dibujada pasa a TableFormer solo si el defecto ajusta peor que esto.
UMBRAL_DEFECTO = 0.7
# En escaneo, TableFormer se acepta sin correr el defecto si ajusta al menos así de bien.
UMBRAL_ESCANEO = 0.8
PESOS = {"huecos": 1.0, "partidas65": 1.0, "filas_menos": 1.0, "filas_vacias": 1.0}
CLAVES = ("huecos", "partidas", "partidas50", "partidas65", "filas_menos", "vacias", "filas_vacias", "bandas")
# Veto de contenido perdido: TableFormer no gana si deja fuera de toda celda más de esta fracción de palabras MÁS que el
# defecto (los paneles de fotos mostraron filas de texto sin celda); lo perdido pesa más que unos puntos de TEDS.
TOL_HUECOS = 0.06
# La candidata alternativa (TableFormer) debe superar a la del defecto por al menos esto.
MARGEN = 0.0
# Fracción mínima de una palabra que debe caer en una celda para decir que cabe «entera».
_ENTERA_MIN = 0.8


def max_reglas() -> int:
    try:
        return _entorno.entero("LEGERE_TABLAS_TF_REGLAS", MAX_REGLAS)
    except ValueError:
        return MAX_REGLAS


def modo_escaneo() -> str:
    v = os.environ.get("LEGERE_TABLAS_TF_ESCANEO", "").strip().lower() or ESCANEO
    return v if v in ("defecto", "tf", "ajuste", "perezoso") else ESCANEO


def margen_escaneo() -> float:
    return 0.03


def margen() -> float:
    try:
        return _entorno.real("LEGERE_TABLAS_TF_MARGEN", MARGEN)
    except ValueError:
        return MARGEN


def _centro(c: tuple) -> tuple[float, float]:
    return (c[0] + c[2]) / 2.0, (c[1] + c[3]) / 2.0


def rasgos_ajuste(celdas, cajas_palabras: list[tuple], cajas_lineas: list[tuple], n_filas: int) -> dict:
    """Componentes del ajuste de la rejilla ``celdas`` (objetos con ``caja``, ``fila``, ``rowspan``, ``texto``) a las
    palabras y líneas del OCR. Todas en [0, 1] salvo ``n_filas``/``n_bandas``; 0 = sin problema."""
    celdas = list(celdas)
    if not celdas or not cajas_palabras:
        return {k: 1.0 for k in CLAVES} | {"n_filas": n_filas, "n_bandas": 0}
    cajas_c = np.asarray([c.caja for c in celdas], dtype=float)
    pal = np.asarray(cajas_palabras, dtype=float)
    cx = (pal[:, 0] + pal[:, 2]) / 2.0
    cy = (pal[:, 1] + pal[:, 3]) / 2.0
    en_celda = ((cx[:, None] >= cajas_c[None, :, 0]) & (cx[:, None] <= cajas_c[None, :, 2])
                & (cy[:, None] >= cajas_c[None, :, 1]) & (cy[:, None] <= cajas_c[None, :, 3]))
    huecos = float((~en_celda.any(axis=1)).mean())
    # fracción de cada palabra dentro de su mejor celda
    ix = np.minimum(pal[:, None, 2], cajas_c[None, :, 2]) - np.maximum(pal[:, None, 0], cajas_c[None, :, 0])
    iy = np.minimum(pal[:, None, 3], cajas_c[None, :, 3]) - np.maximum(pal[:, None, 1], cajas_c[None, :, 1])
    area = np.maximum(1e-6, (pal[:, 2] - pal[:, 0]) * (pal[:, 3] - pal[:, 1]))
    mejor = (np.maximum(0, ix) * np.maximum(0, iy) / area[:, None]).max(axis=1)
    partidas = float((mejor < _ENTERA_MIN).mean())
    partidas50 = float((mejor < 0.5).mean())
    partidas65 = float((mejor < 0.65).mean())
    # filas de menos: lo mide ``ajuste.fusiones`` sobre las LÍNEAS del OCR
    cl = [tuple(c) for c in cajas_lineas] or [tuple(c) for c in cajas_palabras]
    n_alturas = max(1, len(_ajuste._grupos_de_altura(cl)))
    menos, columnas = _ajuste.fusiones(celdas, cl)
    filas_menos = min(1.0, menos / n_alturas)
    vacias = sum(1 for c in celdas if not _ajuste._texto(c).strip()) / len(celdas)
    n_bandas = len(_bandas.renglones([tuple(c) for c in cajas_palabras]))
    # filas de menos respecto de los renglones de texto (un renglón puede ser media fila, pero no al revés a lo grande)
    bandas = max(0.0, 1.0 - n_filas / max(1, n_bandas)) if n_bandas else 0.0
    con_texto = np.zeros(max(1, n_filas), bool)
    for c in celdas:
        if _ajuste._texto(c).strip():
            con_texto[max(0, c.fila):max(0, c.fila) + max(1, c.rowspan)] = True
    filas_vacias = float(1.0 - con_texto.mean())
    return {"filas_vacias": filas_vacias, "huecos": huecos, "partidas": partidas, "partidas50": partidas50, "partidas65": partidas65,
            "filas_menos": filas_menos, "vacias": vacias, "bandas": bandas, "columnas": columnas / len(celdas), "n_filas": n_filas, "n_bandas": n_bandas}


def puntaje(rasgos: dict, pesos: dict | None = None) -> float:
    pesos = pesos or PESOS
    p = 1.0 - sum(pesos.get(k, 0.0) * rasgos.get(k, 0.0) for k in CLAVES)
    return max(0.0, min(1.0, p))


def elegir(rasgos_defecto: dict, rasgos_alterna: dict, pesos: dict | None = None, margen_min: float | None = None) -> bool:
    """``True`` si la candidata alterna (TableFormer) gana por margen a la del defecto y no pierde palabras (veto)."""
    m = margen() if margen_min is None else margen_min
    if rasgos_alterna.get("huecos", 0.0) > rasgos_defecto.get("huecos", 0.0) + TOL_HUECOS:
        return False
    return puntaje(rasgos_alterna, pesos) >= puntaje(rasgos_defecto, pesos) + m


# --- compuerta barata por diagnóstico (H2) ---------------------------------------------------------------------
def reglas_horizontales(recorte_bgr: np.ndarray) -> dict:
    """Reglas horizontales del recorte de una tabla: ``{"total": n, "internas": n, "frac_alto": f}``.

    Una regla es una banda de píxeles oscuros que cubre >= 60 % del ancho. Las dos de los bordes (en el 6 % superior e
    inferior) no cuentan como internas. Barata: una binarización y una apertura horizontal."""
    import cv2

    if recorte_bgr is None or recorte_bgr.size == 0:
        return {"total": 0, "internas": 0, "frac_alto": 0.0}
    gris = recorte_bgr if recorte_bgr.ndim == 2 else cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2GRAY)
    alto, ancho = gris.shape[:2]
    escala = min(1.0, 600.0 / max(1, ancho))
    if escala < 1.0:
        gris = cv2.resize(gris, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        alto, ancho = gris.shape[:2]
    _, bina = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = max(10, int(0.6 * ancho))
    h = cv2.morphologyEx(bina, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    filas = np.flatnonzero(h.any(axis=1))
    reglas: list[float] = []
    if filas.size:
        ini = prev = filas[0]
        for y in filas[1:]:
            if y - prev > 2:
                reglas.append((ini + prev) / 2.0)
                ini = y
            prev = y
        reglas.append((ini + prev) / 2.0)
    internas = [y for y in reglas if 0.06 * alto < y < 0.94 * alto]
    return {"total": len(reglas), "internas": len(internas), "frac_alto": round(len(internas) / max(1.0, alto / 40.0), 3)}
