"""Orden de lectura guiado por la red de layout PP-DocLayoutV3.

La red (ONNX oficial de PaddlePaddle, Apache-2.0, 130 MB, ~0.5-1.5 s por página en
CPU) devuelve regiones con clase, confianza, caja y un índice de lectura. Este
módulo NO descarga ni localiza el modelo: recibe una sesión ya abierta.

* ``detectar_regiones(imagen_bgr, sesion)``: preproceso (RGB, 800x800, /255) y
  lectura de las salidas ``[N, 7] = (clase, score, x0, y0, x1, y1, orden)``.
* ``ordenar_por_regiones(lineas, regiones, alto)``: cada línea va a la región
  que más la cubre (o a la más cercana), las regiones se recorren por el orden
  de la red y dentro de cada una manda el XY-cut de ``post.orden``. Las
  regiones gráficas (imagen, gráfico, sello) no reciben líneas por sí mismas.
Sin regiones se devuelve el orden heurístico de ``post.orden.ordenar``.
* Modo ``auto`` (``merece_red`` + ``ordenar_auto``): la red solo corre si la geometría de las
  líneas insinúa columnas de texto (``columnas_por_geometria`` >= 2, microsegundos) y su orden
  solo se usa si ella misma confirma >= 2 parejas de regiones de texto lado a lado
  (``hay_columnas``); si no, manda la heurística. Medido: OmniDocBench ED
  0.370 -> 0.216 (la red siempre: 0.190), compuerta GT y XFUND idénticas a la heurística; la red
  corre en ~7 % de las páginas de formularios/cartas y en ~50 % de las de revista o artículo.

``modo_orden(perfil)`` resuelve ``LEGERE_ORDEN`` (``auto``/``red``/``heuristica``). La red
siempre (``red``) sigue siendo opt-in: en el corpus GT de formularios parte los formularios en
regiones y empeora el CER (0.0477 -> 0.0565; ``limpia`` 0.026 -> 0.040). ``abrir_sesion``
crea la sesión (el SHA-256 del ONNX se verifica en ``crear_sesion``).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from legereocr.post.orden import _xy_cut, buscar_lomo, ordenar
from legereocr.tipos import Linea

CLASES_V3 = (
    "abstract", "algorithm", "aside_text", "chart", "content", "display_formula",
    "doc_title", "figure_title", "footer", "footer_image", "footnote",
    "formula_number", "header", "header_image", "image", "inline_formula",
    "number", "paragraph_title", "reference", "reference_content", "seal",
    "table", "text", "vertical_text", "vision_footnote",
)
_log = logging.getLogger("legereocr.post.orden_red")
CLAVE_MODELO = "layout_v3"
VAR_ORDEN = "LEGERE_ORDEN"
MODOS_ORDEN = ("red", "heuristica", "auto")
MODO_POR_DEFECTO = "auto"
PERFILES_ORDEN_RED: frozenset[str] = frozenset()   # perfiles con la red por defecto (ninguno: ver arriba)
CLASES_FORMULA = frozenset({"display_formula", "inline_formula", "formula_number"})
_TAM_ENTRADA = 800
_UMBRAL_REGION = 0.4
_CLASES_GRAFICAS = frozenset({"image", "chart", "seal", "header_image", "footer_image"})
_COBERTURA_MIN = 0.3  # fracción de la línea dentro de una región para asignarla
# Modo "auto": la red solo manda en páginas con columnas de texto corrido confirmadas por ella misma.
_CLASES_TEXTO_CORRIDO = frozenset({"text", "abstract", "content", "reference", "reference_content"})
_CLASES_COLUMNA = _CLASES_TEXTO_CORRIDO | {"paragraph_title", "doc_title"}
_MIN_LINEAS_COLUMNA = 1       # líneas que debe tener cada región de una pareja de columnas
_MIN_LINEAS_PAREJA = 1        # líneas de la mayor de la pareja
_MIN_PAREJAS = 2
_SOLAPE_VERTICAL_COLUMNAS = 0.5
# Preselector barato (sin red): grupos de líneas de texto con el mismo centro X (columnas)
_MIN_LINEAS_GRUPO = 8
_ANCHO_MIN_ALTURAS = 6.0
_ANCHO_MAX_PAGINA = 0.55
# Segunda señal del preselector: una calle vertical vacía entre dos bloques de líneas (columnas que la agrupación
# por centros no ve: anchos irregulares, revistas, fotos entre columnas). Medido en benchmark/markdown/RESULTADOS-orden-columnas-oct23.md.
VAR_CANAL = "LEGERE_ORDEN_CANAL"
CANAL_POR_DEFECTO = False   # opt-in: la mejora no fue significativa en la prueba fresca (RESULTADOS-orden-columnas-oct23.md)
_CANAL_ANCHO_MIN_ALTURAS = 4.0   # solo cuentan líneas de texto (no rótulos ni celdas)
_CANAL_GAP_ALTURAS = 0.6         # ancho mínimo de la calle, en alturas de línea
_CANAL_MIN_LINEAS_LADO = 6
_CANAL_TOLERANCIA = 0.03         # fracción de líneas que pueden cruzar la calle
_CANAL_MARGEN = 0.12             # la calle no puede estar en el borde de la extensión del texto
_CANAL_SOLAPE = 0.5              # los dos lados deben convivir en vertical
_CANAL_CELDAS = 400


@dataclass(frozen=True)
class Region:
    clase: str
    confianza: float
    caja: tuple[float, float, float, float]
    orden: float


def regiones_de_filas(filas, umbral: float | None = None) -> list[Region]:
    """Filas crudas de la red ``(clase, score, x0, y0, x1, y1, orden)`` -> regiones con score >= ``umbral``."""
    umbral = _UMBRAL_REGION if umbral is None else umbral
    regiones = []
    for fila in filas:
        clase = int(fila[0])
        if fila[1] < umbral or not 0 <= clase < len(CLASES_V3):
            continue
        regiones.append(Region(CLASES_V3[clase], float(fila[1]),
                               (float(fila[2]), float(fila[3]), float(fila[4]), float(fila[5])),
                               float(fila[6])))
    return sorted(regiones, key=lambda r: r.orden)


def detectar_regiones(imagen_bgr: np.ndarray, sesion, umbral: float = _UMBRAL_REGION) -> list[Region]:
    """Regiones de layout de PP-DocLayoutV3 ordenadas por su índice de lectura.

    ``sesion`` es la ``LayoutV3`` compartida (``motores.layout_v3``: una inferencia por página para
    todos los consumidores) o una sesión ONNX cruda (corre la red aquí)."""
    if hasattr(sesion, "filas"):
        return regiones_de_filas(sesion.filas(imagen_bgr), umbral)
    import cv2

    alto, ancho = imagen_bgr.shape[:2]
    x = cv2.resize(imagen_bgr, (_TAM_ENTRADA, _TAM_ENTRADA), interpolation=cv2.INTER_CUBIC)
    x = np.ascontiguousarray(x[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
    salidas = sesion.run(None, {
        "im_shape": np.array([[_TAM_ENTRADA, _TAM_ENTRADA]], np.float32),
        "image": x,
        "scale_factor": np.array([[_TAM_ENTRADA / alto, _TAM_ENTRADA / ancho]], np.float32),
    })
    return regiones_de_filas(salidas[0], umbral)


def _region_de(linea: Linea, regiones: list[Region]) -> int:
    x0, y0, x1, y1 = linea.caja
    area = max(1e-6, (x1 - x0) * (y1 - y0))
    mejor, cobertura = -1, 0.0
    for k, r in enumerate(regiones):
        ancho = min(x1, r.caja[2]) - max(x0, r.caja[0])
        alto = min(y1, r.caja[3]) - max(y0, r.caja[1])
        if ancho > 0 and alto > 0 and ancho * alto / area > cobertura:
            mejor, cobertura = k, ancho * alto / area
    if cobertura >= _COBERTURA_MIN:
        return mejor
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    mejor, distancia = 0, float("inf")
    for k, r in enumerate(regiones):
        dx = max(r.caja[0] - cx, 0.0, cx - r.caja[2])
        dy = max(r.caja[1] - cy, 0.0, cy - r.caja[3])
        if dx * dx + dy * dy < distancia:
            mejor, distancia = k, dx * dx + dy * dy
    return mejor


def ordenar_por_regiones(lineas: list[Linea], regiones: list[Region], ancho: int, alto: int) -> list[Linea]:
    """Orden de lectura según las regiones de la red; ``.orden`` 0..n-1 sin mutar la entrada."""
    utiles = [r for r in regiones if r.clase not in _CLASES_GRAFICAS]
    validas = [l for l in lineas if l.caja[2] - l.caja[0] > 0 and l.caja[3] - l.caja[1] > 0]
    if not utiles or len(validas) < 2:
        return ordenar(lineas, ancho, alto)
    utiles.sort(key=lambda r: r.orden)
    grupos = _asignar(validas, utiles)
    resultado: list[Linea] = []
    claves = sorted(grupos)
    lomo = buscar_lomo(validas, ancho, alto)
    if lomo is not None:   # doble página: la mitad izquierda entera antes que la derecha (cada una, en el orden de la red)
        claves.sort(key=lambda k: (0 if (utiles[k].caja[0] + utiles[k].caja[2]) / 2 < lomo else 1, k))
    for k in claves:
        resultado.extend(_xy_cut(grupos[k], alto))
    degeneradas = [l for l in lineas if l not in validas]
    return [replace(l, orden=i) for i, l in enumerate(resultado + degeneradas)]


def _asignar(validas: list[Linea], utiles: list[Region]) -> dict[int, list[Linea]]:
    grupos: dict[int, list[Linea]] = {}
    for linea in validas:
        grupos.setdefault(_region_de(linea, utiles), []).append(linea)
    return grupos


def hay_columnas(lineas: list[Linea], regiones: list[Region]) -> bool:
    """¿La red ve al menos dos regiones de texto lado a lado, cada una con líneas de verdad?

    Es la guarda del modo ``auto``: donde la red NO confirma columnas (formularios, cartas,
    tablas, una sola columna) manda la heurística, que ahí mide mejor; donde sí, el orden
    aprendido de la red vence al XY-cut (OmniDocBench: 0.370 -> ~0.20).
    """
    utiles = [r for r in regiones if r.clase not in _CLASES_GRAFICAS]
    validas = [l for l in lineas if l.caja[2] - l.caja[0] > 0 and l.caja[3] - l.caja[1] > 0]
    if len(utiles) < 2 or len(validas) < 2:
        return False
    cuenta = {k: len(v) for k, v in _asignar(validas, utiles).items()}
    cols = [(r, cuenta.get(k, 0)) for k, r in enumerate(utiles)
            if r.clase in _CLASES_COLUMNA and cuenta.get(k, 0) >= _MIN_LINEAS_COLUMNA]
    parejas = 0
    for i, (a, na) in enumerate(cols):
        for b, nb in cols[i + 1:]:
            if max(na, nb) < _MIN_LINEAS_PAREJA:
                continue
            solape = min(a.caja[3], b.caja[3]) - max(a.caja[1], b.caja[1])
            corto = min(a.caja[3] - a.caja[1], b.caja[3] - b.caja[1])
            if solape > _SOLAPE_VERTICAL_COLUMNAS * corto and (a.caja[2] <= b.caja[0] or b.caja[2] <= a.caja[0]):
                parejas += 1
                if parejas >= _MIN_PAREJAS:
                    return True
    return False


def ordenar_auto(lineas: list[Linea], regiones: list[Region], ancho: int, alto: int) -> list[Linea]:
    """Orden de la red si confirma columnas; si no, la heurística (``post.orden.ordenar``)."""
    if hay_columnas(lineas, regiones):
        return ordenar_por_regiones(lineas, regiones, ancho, alto)
    return ordenar(lineas, ancho, alto)


def reordenar_pagina(pagina, modo: str = "auto") -> bool:
    """Reordena ``pagina.lineas`` con las regiones que la red YA entregó (``pagina.regiones``), sin inferencia extra.

    El preselector geométrico (``merece_red``) existe para no pagar la red; cuando la pasada ya corrió (Markdown,
    tablas, fórmulas, gráficos) no hay nada que ahorrar y las páginas que el preselector dejó pasar (columnas
    que la geometría no insinúa) se leen en el orden de la heurística. Se aplica la misma guarda de siempre:
    solo manda la red si ``hay_columnas`` la confirma. Las dudosas siguen al final. ``modo="heuristica"`` no
    toca nada. Devuelve ``True`` si cambió el orden."""
    regiones = getattr(pagina, "regiones", None)
    if modo == "heuristica" or not regiones or pagina.origen_texto == "nativo":
        return False
    n_dudosas = int(pagina.diagnostico.get("n_dudosas", 0) or 0)
    buenas = pagina.lineas[:len(pagina.lineas) - n_dudosas] if n_dudosas else list(pagina.lineas)
    if len(buenas) < 2 or not hay_columnas(buenas, regiones):
        return False
    nuevas = ordenar_por_regiones(buenas, regiones, pagina.ancho, pagina.alto)
    if [id(l) for l in nuevas] == [id(l) for l in buenas] or [l.texto for l in nuevas] == [l.texto for l in buenas]:
        return False
    resto = [replace(l, orden=len(nuevas) + i) for i, l in enumerate(pagina.lineas[len(buenas):])]
    pagina.lineas = nuevas + resto
    return True


def columnas_por_geometria(lineas: list[Linea]) -> int:
    """Cuántas columnas de texto corrido insinúan las cajas (sin red; microsegundos).

    Cuenta los grupos de centros X con >= ``_MIN_LINEAS_GRUPO`` líneas "de texto": ni más
    angostas que ``_ANCHO_MIN_ALTURAS`` alturas (rótulos, celdas) ni más anchas que
    ``_ANCHO_MAX_PAGINA`` de la extensión de la página (renglones que la cruzan).
    """
    cajas = [l.caja for l in lineas if l.caja[2] > l.caja[0] and l.caja[3] > l.caja[1]]
    if len(cajas) < _MIN_LINEAS_GRUPO:
        return 0
    alturas = sorted(c[3] - c[1] for c in cajas)
    altura = alturas[len(alturas) // 2]
    xs0 = sorted(c[0] for c in cajas)
    xs1 = sorted(c[2] for c in cajas)
    extension = max(xs1[int(0.98 * (len(xs1) - 1))] - xs0[int(0.02 * (len(xs0) - 1))], 1.0)
    texto = [c for c in cajas
             if _ANCHO_MIN_ALTURAS * altura <= c[2] - c[0] <= _ANCHO_MAX_PAGINA * extension]
    if len(texto) < _MIN_LINEAS_GRUPO:
        return 0
    anchos = sorted(c[2] - c[0] for c in texto)
    separacion = 0.5 * anchos[len(anchos) // 2]
    centros = sorted((c[0] + c[2]) / 2 for c in texto)
    grupos = [1]
    for anterior, actual in zip(centros, centros[1:]):
        if actual - anterior > separacion:
            grupos.append(1)
        else:
            grupos[-1] += 1
    return sum(1 for n in grupos if n >= _MIN_LINEAS_GRUPO)


def canal_vertical(lineas: list[Linea]) -> bool:
    """¿Hay una calle vertical vacía con texto a ambos lados (columnas), aunque los centros no se agrupen?

    Proyecta sobre X las líneas de texto (>= ``_CANAL_ANCHO_MIN_ALTURAS`` alturas de ancho) y busca un tramo cubierto
    por <= ``_CANAL_TOLERANCIA`` de ellas, de ancho >= ``_CANAL_GAP_ALTURAS`` alturas, lejos de los bordes, con
    >= ``_CANAL_MIN_LINEAS_LADO`` líneas enteras a cada lado y esos lados solapados en vertical. Microsegundos."""
    cajas = [l.caja for l in lineas if l.caja[2] > l.caja[0] and l.caja[3] > l.caja[1]]
    if len(cajas) < 2 * _CANAL_MIN_LINEAS_LADO:
        return False
    a = np.asarray(cajas, dtype=float)
    altura = float(np.median(a[:, 3] - a[:, 1]))
    lo, hi = float(np.percentile(a[:, 0], 2)), float(np.percentile(a[:, 2], 98))
    extension = hi - lo
    if extension <= 0 or altura <= 0:
        return False
    texto = a[(a[:, 2] - a[:, 0]) >= _CANAL_ANCHO_MIN_ALTURAS * altura]
    if len(texto) < 2 * _CANAL_MIN_LINEAS_LADO:
        return False
    bordes = np.linspace(lo, hi, _CANAL_CELDAS + 1)
    i0 = np.clip(np.searchsorted(bordes, texto[:, 0], "right") - 1, 0, _CANAL_CELDAS - 1)
    i1 = np.maximum(np.clip(np.searchsorted(bordes, texto[:, 2], "left"), 0, _CANAL_CELDAS), i0 + 1)
    delta = np.zeros(_CANAL_CELDAS + 1, dtype=int)
    np.add.at(delta, i0, 1)
    np.add.at(delta, i1, -1)
    vacia = np.cumsum(delta)[:_CANAL_CELDAS] <= int(_CANAL_TOLERANCIA * len(texto))
    i = 0
    while i < _CANAL_CELDAS:
        if not vacia[i]:
            i += 1
            continue
        j = i
        while j < _CANAL_CELDAS and vacia[j]:
            j += 1
        x_a, x_b = bordes[i], bordes[j]
        if (x_b - x_a >= _CANAL_GAP_ALTURAS * altura and x_a >= lo + _CANAL_MARGEN * extension
                and x_b <= hi - _CANAL_MARGEN * extension):
            izq = texto[texto[:, 2] <= x_a + 0.5 * altura]
            der = texto[texto[:, 0] >= x_b - 0.5 * altura]
            if len(izq) >= _CANAL_MIN_LINEAS_LADO and len(der) >= _CANAL_MIN_LINEAS_LADO:
                solape = min(izq[:, 3].max(), der[:, 3].max()) - max(izq[:, 1].min(), der[:, 1].min())
                corto = min(izq[:, 3].max() - izq[:, 1].min(), der[:, 3].max() - der[:, 1].min())
                if solape > _CANAL_SOLAPE * corto:
                    return True
        i = j
    return False


def canal_activo() -> bool:
    """``LEGERE_ORDEN_CANAL`` (``1``/``0``) manda; si no, ``CANAL_POR_DEFECTO``."""
    crudo = os.environ.get(VAR_CANAL, "").strip().lower()
    if crudo in ("1", "true", "si", "sí", "on"):
        return True
    if crudo in ("0", "false", "no", "off"):
        return False
    return CANAL_POR_DEFECTO


def merece_red(lineas: list[Linea]) -> bool:
    """¿Hay indicios geométricos de columnas como para pagar la red en el modo ``auto``?

    Dos señales sin red: grupos de líneas con el mismo centro X y, si ``canal_activo()``, una calle vertical vacía."""
    return columnas_por_geometria(lineas) >= 2 or (canal_activo() and canal_vertical(lineas))


def modo_orden(perfil) -> str:
    """``"auto"``, ``"red"`` o ``"heuristica"``: ``LEGERE_ORDEN`` manda; si no, ``MODO_POR_DEFECTO``
    (``"red"`` en los perfiles de ``PERFILES_ORDEN_RED``)."""
    crudo = os.environ.get(VAR_ORDEN, "").strip().lower()
    if crudo in MODOS_ORDEN:
        return crudo
    if crudo:
        _log.warning("%s=%r ignorada (valores: %s)", VAR_ORDEN, crudo, "/".join(MODOS_ORDEN))
    return "red" if getattr(perfil, "nombre", "") in PERFILES_ORDEN_RED else MODO_POR_DEFECTO


def abrir_sesion(modelos_dir: str | Path, perfil=None, avisar: bool = True):
    """Sesión ONNX de PP-DocLayoutV3 o ``None`` (con aviso) si el modelo no está o no carga.

    ``avisar=False`` (modo ``auto`` por defecto, el usuario no pidió la red): la falta del modelo
    opcional se anota solo en DEBUG.

    Un modelo alterado (SHA-256 distinto del fijado en código) NO se carga: se avisa y la
    lectura cae a la heurística.
    """
    from legereocr.motores.descarga import ruta_modelo
    from legereocr.motores.sesiones import crear_sesion

    ruta = ruta_modelo(CLAVE_MODELO, modelos_dir)
    if not ruta.is_file():
        (_log.warning if avisar else _log.debug)(
            "orden de lectura por red: falta %s (python -m legereocr.motores.descarga %s); "
            "se usa la heurística", ruta, CLAVE_MODELO)
        return None
    try:
        return crear_sesion(ruta, perfil)
    except Exception as exc:
        _log.warning("orden de lectura por red: no se pudo abrir %s (%s: %s); se usa la heurística",
                     ruta.name, type(exc).__name__, exc)
        return None
