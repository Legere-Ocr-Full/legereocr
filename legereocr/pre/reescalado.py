"""Reescalado automático por altura de letra (entradas de baja resolución).

Un render a ~72 dpi (recortes de tablas de artículos, capturas de pantalla, PDF rasterizados a baja
resolución) deja el texto en pocos píxeles: DBNet no ve la línea o el reconocedor lee glifos de 6-8 px
borrosos. Aquí se mide la altura típica del texto con un estimador clásico (componentes conexos de la
tinta, sin modelos) y, SOLO si queda por debajo de ``UMBRAL_ALTO_PX``, se amplía la página (INTER_CUBIC)
hasta ``OBJETIVO_ALTO_PX``. Una página de 300 dpi sale INTACTA (el tope de lado no deja llegar a
``ESCALA_MIN``); a 200 dpi la letra de cuerpo suele medir 12-21 px y la mayoría de páginas se amplía
×1.37, sin efecto medible en CER (±0.001) y con ~12 % más de tiempo. El umbral se midió bajándolo
(oct-2026): por debajo de 16 px se pierde la ganancia en escaneos degradados de 100-150 dpi sin ganar
nada en los limpios, así que se queda en 18 (``benchmark/resolucion/RESULTADOS-REESCALADO.md``).

El factor viaja en ``Transformacion.escala`` (px corregidos = px de entrada × escala), de modo que las
salidas que invierten la corrección (PDF buscable) siguen anclando las cajas al original. Orden del
pipeline: rotación → escala → deskew.

Tope del factor: ×4 (``ESCALA_MAX``). ``LEGERE_REESCALA_MAX`` lo baja o sube (opt-in). Bajarlo a ×2 se probó y se
REVIRTIÓ (oct-2026): la ganancia de olmOCR ``long_tiny_text`` a 150 dpi era del subconjunto leído (con las 62 páginas
+1.6 puntos, ns; las páginas nuevas -1.9), a 100 dpi pierde (-3.4, p=0.06) y el sintético pierde en xh4-5. Medición:
``benchmark/resolucion/RESULTADOS-diminuta-oct23.md`` §«Verificación independiente».

Re-diagnóstico (opt-in, ``LEGERE_REESCALA_DIAG``): el diagnóstico se mide sobre la imagen diminuta, donde los glifos inflan
``ruido`` (mediana 3x3 sobre la página ya ampliada) y una imagen ampliada nunca sale ``borrosa``. Con ``LEGERE_REESCALA_DIAG=1``
y ``LEGERE_REESCALA_MAX=2`` baja el CER a 30-50 dpi, pero pierde en regímenes sintéticos de cámara/móvil borrosos y en GT
``fuerte`` a 200 dpi, así que no es el defecto: ``benchmark/resolucion/RESULTADOS-reescala-diag-oct23.md``.

Kill-switch: ``LEGERE_REESCALAR=0``. Topes: lado largo ``LEGERE_MAX_LADO_IMG`` (o ``ESCALA_MAX``) y
``limites.max_pixeles()``; si el tope impide llegar al umbral, se amplía lo que quepa o nada.
"""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np

_log = logging.getLogger("legereocr.pre.reescalado")

__all__ = ["VAR_REDIAG", "VAR_ESCALA_MAX", "modo_rediagnostico", "rediagnosticar", "VAR_REESCALAR", "activo", "escala_max", "alto_texto", "factor_reescalado", "reescalar"]

VAR_REESCALAR = "LEGERE_REESCALAR"

# Alturas en px del estimador ``alto_texto`` (ver su docstring).
UMBRAL_ALTO_PX = 18.0      # por debajo: el texto es demasiado pequeño → se amplía
OBJETIVO_ALTO_PX = 26.0    # altura a la que se lleva
ESCALA_MIN = 1.2           # ampliar menos que esto no aporta (y toca la imagen)
ESCALA_MAX = 4.0           # tope del factor (×2 se probó y se revirtió: ver el docstring del módulo)
VAR_ESCALA_MAX = "LEGERE_REESCALA_MAX"
VAR_REDIAG = "LEGERE_REESCALA_DIAG"
# banderas cuyo valor cambia con la escala de la imagen (modo "2")
_CLAVES_ESCALA = ("nitidez", "ruido", "borrosa", "ruidosa")
UMBRAL_RUIDO_FONDO = 0.5   # modo 5: ruido de fondo (diferencia con la mediana 3x3) desde el que la página es «ruidosa»
_MODO_DEFECTO = "0"       # LEGERE_REESCALA_DIAG: ver ``modo_rediagnostico``
_MIN_COMPONENTES = 40      # menos «letras» que esto: no hay base estadística → intacta


def activo() -> bool:
    """``LEGERE_REESCALAR=0`` (o ``off``/``false``) apaga el reescalado."""
    return os.environ.get(VAR_REESCALAR, "1").strip().lower() not in ("0", "off", "false", "no")


def escala_max() -> float:
    """Tope del factor de ampliación: ``LEGERE_REESCALA_MAX`` (>= 1) o ``ESCALA_MAX``. Un valor inválido se ignora."""
    crudo = os.environ.get(VAR_ESCALA_MAX, "").strip()
    if crudo:
        try:
            valor = float(crudo)
            if 1.0 <= valor < float("inf"):
                return valor
        except ValueError:
            pass
        _log.warning("%s=%r inválido: se usa %.1f", VAR_ESCALA_MAX, crudo, ESCALA_MAX)
    return ESCALA_MAX


def _tinta(img: np.ndarray) -> np.ndarray:
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gris = cv2.GaussianBlur(gris, (3, 3), 0)
    _, bw = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # la «tinta» ocupa más de la mitad: fondo oscuro, se invierte. Igual que ``bw.mean() > 127`` (la
    # suma de 0/255 es exacta en float64), sin recorrer 8 MPx para promediar.
    if (255 * cv2.countNonZero(bw)) / bw.size > 127:
        bw = cv2.bitwise_not(bw)
    return bw


def alto_texto(img: np.ndarray) -> float | None:
    """Altura típica (px) de las letras de cuerpo; ``None`` si no hay base estadística.

    Mediana de la altura de los componentes conexos de tinta con tamaño de glifo, restringida a los
    «altos» (por encima de la mitad del percentil 90) para que los puntos y tildes no arrastren la
    mediana. Cerca de la altura de caja de una línea de texto sin interlineado.
    """
    bw = _tinta(img)
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        return None
    alto_img, ancho_img = bw.shape[:2]
    h = st[1:, cv2.CC_STAT_HEIGHT]
    w = st[1:, cv2.CC_STAT_WIDTH]
    a = st[1:, cv2.CC_STAT_AREA]
    ok = (h >= 2) & (h <= 0.1 * alto_img) & (w <= 0.2 * ancho_img) & (a >= 3)
    if int(ok.sum()) < _MIN_COMPONENTES:
        return None
    h = h[ok].astype(np.float64)
    altos = h[h >= 0.5 * np.percentile(h, 90)]
    return float(np.median(altos))


def factor_reescalado(alto_px: float | None, alto_img: int, ancho_img: int) -> float:
    """Factor de ampliación (1.0 = no tocar) para un texto de ``alto_px`` en una página dada."""
    if alto_px is None or alto_px <= 0 or alto_px >= UMBRAL_ALTO_PX:
        return 1.0
    factor = min(OBJETIVO_ALTO_PX / alto_px, escala_max())
    lado = max(alto_img, ancho_img)
    from ..ingesta import imagenes          # import tardío: evita ciclo con ingesta.pdf
    from .. import limites
    tope_lado = imagenes.max_lado_trabajo()
    if tope_lado > 0:
        factor = min(factor, tope_lado / lado)
    tope_px = limites.max_pixeles()
    if tope_px > 0:
        factor = min(factor, (tope_px / (alto_img * ancho_img)) ** 0.5)
    return factor if factor >= ESCALA_MIN else 1.0


def reescalar(img: np.ndarray, diag: dict | None = None) -> tuple[np.ndarray, float]:
    """``(imagen, escala)``: amplía si el texto es pequeño; si no, devuelve ``img`` tal cual y 1.0.

    Deja en ``diag`` (si se pasa) ``alto_texto_px`` (siempre que se pudo medir) y ``reescalado``
    (el factor, solo si se aplicó).
    """
    if not activo():
        return img, 1.0
    alto = alto_texto(img)
    if diag is not None and alto is not None:
        diag["alto_texto_px"] = round(alto, 1)
    alto_img, ancho_img = img.shape[:2]
    factor = factor_reescalado(alto, alto_img, ancho_img)
    if factor == 1.0:
        return img, 1.0
    nuevo = (max(1, round(ancho_img * factor)), max(1, round(alto_img * factor)))
    salida = cv2.resize(img, nuevo, interpolation=cv2.INTER_CUBIC)
    # escala REAL aplicada (el redondeo de dimensiones la desvía una fracción de px)
    escala = nuevo[0] / ancho_img
    _log.debug("reescalado ×%.2f (alto de letra %.1f px → ~%.1f)", escala, alto, alto * escala)
    if diag is not None:
        diag["reescalado"] = round(escala, 3)
    return salida, escala


def modo_rediagnostico() -> str:
    """``LEGERE_REESCALA_DIAG``: ``0`` no re-diagnostica tras ampliar; ``1`` re-diagnóstico completo; ``2`` solo las
    banderas que dependen de la escala (nitidez, ruido, borrosa, ruidosa); ``3`` solo nitidez/borrosa; ``4`` solo ruido/ruidosa; ``5`` completo pero ``ruidosa`` sale
    del ruido del FONDO de la imagen original (los glifos diminutos inflan el ruido global; el ruido real se ve en el fondo)."""
    v = os.environ.get(VAR_REDIAG, _MODO_DEFECTO).strip().lower()
    return v if v in ("1", "2", "3", "4", "5") else "0"


def rediagnosticar(img: np.ndarray, diag: dict, original: np.ndarray | None = None) -> dict:
    """Copia de ``diag`` con las banderas medidas de nuevo sobre la imagen ya ampliada (según el modo).
    ``original`` (la imagen antes de ampliar) solo hace falta en el modo ``5``."""
    from . import diagnostico                 # import tardío: diagnostico no depende de este módulo
    modo = modo_rediagnostico()
    nuevo = diagnostico.diagnosticar(img, cjk=bool(diag.get("cjk")))
    if modo == "5":
        for k in [k for k in nuevo if k.startswith("foto")]:
            nuevo[k] = diag.get(k, nuevo[k])
        if original is not None:
            fondo = diagnostico.ruido_fondo_imagen(original)
            nuevo["ruido_fondo"] = fondo
            nuevo["ruidosa"] = fondo >= UMBRAL_RUIDO_FONDO
        return {**diag, **nuevo}
    if modo == "1":
        # la bandera de foto se decidió con la imagen entera y no cambia con la escala
        for k in [k for k in nuevo if k.startswith("foto")]:
            nuevo[k] = diag.get(k, nuevo[k])
        return {**diag, **nuevo}
    claves = {"2": _CLAVES_ESCALA, "3": ("nitidez", "borrosa"), "4": ("ruido", "ruidosa")}[modo]
    return {**diag, **{k: nuevo[k] for k in claves}}
