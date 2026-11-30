"""Modo híbrido OPT-IN de gráficos: F2 y, donde F2 no basta, PP-Chart2Table.

* F2 (lector clásico, sin modelos) se queda con el gráfico cuando está en su alcance (barras y sectores) y su
  resultado pasa la PUERTA: al menos ``min_ok`` valores no dudosos, confianza global >= ``min_conf`` y a lo sumo
  ``max_dud`` de valores dudosos.
* En cualquier otro caso (líneas, tipos fuera de alcance, F2 vacío o dudoso) lee el modelo. Lo que sale del modelo
  lleva ``origen="modelo"`` en cada valor y en el ``Grafico``, y como confianza la MÍNIMA probabilidad de las fichas
  de su número; un valor con confianza < ``umbral`` sale ``dudoso`` y no entra en ``Grafico.tabla()``.
* Si el modelo no devuelve ninguna celda, se entrega el resultado de F2 (aunque sea vacío) con un aviso.
* PUERTA DE ANCLAJE (``puerta.py``): el modelo devuelve una tabla también para una foto o un párrafo. Su lectura solo
  se entrega si las etiquetas que emite están impresas en el OCR del propio recorte; si no (o el recorte es
  minúsculo, o su texto es prosa) sale F2 con un aviso ``modelo: descartado, ...``.

La puerta y el umbral se afinaron en AJUSTE (``benchmark/graficos/RESULTADOS-g4-oct22.md``).
"""
from __future__ import annotations

import time

import numpy as np

from .chart2table import LectorModelo, celdas_de_texto, grafico_de_celdas
from .lector import leer_grafico
from .modelo import Grafico
from .puerta import Regla, juzgar, medir_anclaje

# (min_ok, min_conf, max_dudosos); ver RESULTADOS-g4-oct22.md
PUERTA_F2 = (1, 0.0, 0.5)
UMBRAL_MODELO = 0.0
REGLA_ANCLAJE = Regla()     # puerta de anclaje de la lectura del modelo; ``None`` la apaga


def f2_basta(n_ok: int, n_todo: int, conf: float, puerta=PUERTA_F2) -> bool:
    """¿Pasa la lectura de F2 la puerta? (``n_ok`` valores no dudosos de ``n_todo`` emitidos)."""
    min_ok, min_conf, max_dud = puerta
    dud = 1.0 - n_ok / n_todo if n_todo else 1.0
    return n_ok >= min_ok and conf >= min_conf and dud <= max_dud


def resumen_f2(g: Grafico) -> tuple[int, int, float]:
    return len(g.tabla()), len(g.tabla(True)), g.confianza


def recortar(img: np.ndarray, caja) -> np.ndarray:
    """El recorte de ``caja`` (x0, y0, x1, y1), acotado a la imagen; sin ``caja``, la imagen entera."""
    if caja is None:
        return img
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(round(c)) for c in caja)
    return img[min(max(0, y0), h):min(max(0, y1), h), min(max(0, x0), w):min(max(0, x1), w)]


def _textos_del_recorte(lineas, caja) -> list[str]:
    """Textos del OCR que caen dentro de ``caja`` (sin ``caja``, todos): el OCR suele venir ya del recorte."""
    if caja is None:
        return [ln.texto for ln in lineas]
    x0, y0, x1, y1 = caja
    return [ln.texto for ln in lineas
            if x0 <= (ln.caja[0] + ln.caja[2]) / 2 <= x1 and y0 <= (ln.caja[1] + ln.caja[3]) / 2 <= y1]


def leer_hibrido(img_bgr: np.ndarray, lineas, lector: LectorModelo, caja=None, *, puerta=PUERTA_F2,
                 umbral: float = UMBRAL_MODELO, tope_fichas: int = 500, tope_segundos: float = 120.0,
                 forzar_modelo: bool = False, regla: Regla | None = REGLA_ANCLAJE) -> Grafico:
    """F2 y, si no basta, el modelo. Nunca lanza por una imagen rara (el error del modelo queda en ``avisos``)."""
    t0 = time.perf_counter()
    g = leer_grafico(img_bgr, lineas, caja)
    n_ok, n_todo, conf = resumen_f2(g)
    if not forzar_modelo and g.tipo != "desconocido" and f2_basta(n_ok, n_todo, conf, puerta):
        return g
    recorte = recortar(img_bgr, caja)
    if regla is not None and min(recorte.shape[:2], default=0) < regla.lado_min:
        g.avisos.append(f"modelo: omitido, el recorte mide {recorte.shape[1]}x{recorte.shape[0]} px "
                        f"(lado menor < {regla.lado_min})")
        g.segundos = time.perf_counter() - t0
        return g
    try:
        gen = lector.generar(recorte, tope_fichas=tope_fichas, tope_segundos=tope_segundos)
    except Exception as exc:  # noqa: BLE001 - un fallo del modelo no tumba la página: queda F2
        g.avisos.append(f"modelo: fallo {type(exc).__name__}: {exc}")
        if "allocate" in str(exc).lower() or isinstance(exc, MemoryError):
            g.avisos.append("modelo: memoria insuficiente (una instancia ocupa ~4.4 GB; con dos instancias en un "
                            "proceso hace falta más del tope); se entrega la lectura de F2")
        g.segundos = time.perf_counter() - t0
        return g
    celdas = celdas_de_texto(gen.texto, gen.prob_caracter)
    if not celdas:
        g.avisos.append(f"modelo: sin tabla ({gen.motivo}, {gen.fichas} fichas)")
        g.segundos = time.perf_counter() - t0
        return g
    anclaje = ""
    if regla is not None:
        a = medir_anclaje(celdas, _textos_del_recorte(lineas, caja), tolerancia_anios=regla.tolerancia_anios)
        motivo = juzgar(a, regla)
        if motivo:
            g.avisos.append(f"modelo: descartado, {motivo}; no parece un gráfico ({gen.motivo}, {gen.fichas} fichas)")
            g.segundos = time.perf_counter() - t0
            return g
        anclaje = f"anclaje: {a.n_ancladas}/{a.n_etiquetas} etiquetas impresas en el recorte"
    h, w = recorte.shape[:2]
    gm = grafico_de_celdas(celdas, (0.0, 0.0, float(w), float(h)), umbral=umbral, segundos=time.perf_counter() - t0,
                           avisos=[f"modelo: {gen.motivo}, {gen.fichas} fichas", f"f2: {g.tipo}, {n_ok}/{n_todo} valores",
                           *([anclaje] if anclaje else [])])
    return gm
