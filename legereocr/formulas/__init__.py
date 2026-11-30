"""Lectura de fórmulas matemáticas a LaTeX (módulo opcional, opt-in).

Solo se reconocen las regiones que el layout (PP-DocLayout-S, clase ``formula``) marca como
fórmula en bloque: una página sin ellas cuesta una pasada del layout (~decenas de ms) y NADA más
(el reconocedor ni se carga). Modelo: Pix2Text-MFR (MIT) sobre ONNX Runtime, sin PyTorch.

Uso::

    from legereocr.formulas import ExtractorFormulas
    ext = ExtractorFormulas("modelos")            # carga perezosa
    ext.adjuntar(pagina, imagen_corregida_bgr)    # rellena pagina.formulas

``salidas.markdown`` imprime cada fórmula como ``$$ ... $$`` y ``salidas.estructura`` la incluye.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np

from legereocr.tipos import Formula, Pagina

from .modelo import (FORMULANET, SHA256_VOCAB_FORMULANET, ModeloFormulasError, carpeta_modelo,
                     formulanet_disponible, modelo_disponible, verificar_modelo)
from .reconocedor import ReconocedorFormulas

_log = logging.getLogger("legereocr.formulas")

UMBRAL_REGION_DEFECTO = 0.5     # score mínimo de la región "formula" del layout S
UMBRAL_V3_DEFECTO = 0.4         # score mínimo de "display_formula" de PP-DocLayoutV3
UMBRAL_COMPUERTA = 0.1          # PP-DocLayout-S barato: si no ve ninguna "formula" >= esto, no se corre V3
VAR_LAYOUT = "LEGERE_FORMULAS_LAYOUT"
LAYOUTS = ("auto", "v3", "s")
MARGEN_DEFECTO = 0.03           # holgura del recorte (fracción del lado) para no cortar subíndices
MAX_FORMULAS_PAGINA = 40        # tope duro: un layout alucinado no puede disparar el costo
MIN_LADO_PX = 10                # regiones más chicas no son una fórmula legible

__all__ = ["ExtractorFormulas", "modelo_disponible", "formulanet_disponible", "modelo_elegido",
           "ReconocedorFormulas", "extraer_formulas"]


def extraer_formulas(imagen_bgr: np.ndarray, detector, reconocedor: ReconocedorFormulas, *,
                     umbral: float = UMBRAL_REGION_DEFECTO, margen: float = MARGEN_DEFECTO,
                     conf_min: float = 0.0, clase: str = "formula") -> list[Formula]:
    """Fórmulas de una página: las regiones ``formula`` del layout, reconocidas a LaTeX.

    ``detector``: objeto con ``regiones(imagen, umbral)`` que devuelva elementos con ``clase`` y
    ``caja`` (``tablas.detector.DetectorLayout`` o ``motores.layout_v3.LayoutV3``; en esta última la clase de
    la fórmula en bloque es ``display_formula``). Sin regiones no toca el reconocedor.
    Ordenadas por lectura (y, x). Una fórmula que sale vacía o bajo ``conf_min`` se descarta.
    """
    regiones = [r for r in detector.regiones(imagen_bgr, umbral) if r.clase == clase]
    if not regiones:
        return []
    alto, ancho = imagen_bgr.shape[:2]
    cajas, recortes = [], []
    for r in sorted(regiones, key=lambda r: (r.caja[1], r.caja[0]))[:MAX_FORMULAS_PAGINA]:
        x0, y0, x1, y1 = r.caja
        if x1 - x0 < MIN_LADO_PX or y1 - y0 < MIN_LADO_PX:
            continue
        mx, my = (x1 - x0) * margen, (y1 - y0) * margen
        cajas.append((float(x0), float(y0), float(x1), float(y1)))
        recortes.append(imagen_bgr[max(0, int(y0 - my)):min(alto, int(y1 + my) + 1),
                                   max(0, int(x0 - mx)):min(ancho, int(x1 + mx) + 1)])
    lote = getattr(reconocedor, "reconocer_lote", None)   # FormulaNet: varias fórmulas por llamada
    lecturas = lote(recortes) if lote is not None else [reconocedor.reconocer(rc) for rc in recortes]
    salida: list[Formula] = []
    for caja, (latex, conf) in zip(cajas, lecturas):
        if latex and conf >= conf_min:
            salida.append(Formula(latex=latex, caja=caja, confianza=round(conf, 4)))
    return salida


def modelo_elegido(modelo: str | None = None) -> str:
    """``pix2text`` (defecto) o ``formulanet_s|m|l``: el argumento manda sobre ``LEGERE_FORMULAS_MODELO``."""
    elegido = (modelo or os.environ.get("LEGERE_FORMULAS_MODELO") or "pix2text").strip().lower()
    if elegido != "pix2text" and not (elegido.startswith("formulanet_") and elegido[11:] in FORMULANET):
        raise ValueError(f"modelo de fórmulas desconocido: {elegido!r} "
                         "(pix2text, formulanet_s, formulanet_m o formulanet_l)")
    return elegido


class _CompuertaV3:
    """PP-DocLayout-S (decenas de ms) decide si la página puede tener fórmulas; solo entonces corre V3 (~2.4 s)."""

    def __init__(self, s, v3):
        self._s, self._v3 = s, v3

    def regiones(self, imagen_bgr, umbral):
        if not any(r.clase == "formula" for r in self._s.regiones(imagen_bgr, UMBRAL_COMPUERTA)):
            return []
        return self._v3.regiones(imagen_bgr, umbral)


def layout_elegido(layout: str | None = None) -> str:
    """``auto`` (defecto: PP-DocLayoutV3 con PP-DocLayout-S de compuerta si V3 está; si no, solo S), ``v3``
    (V3 siempre, sin compuerta) o ``s``; manda el argumento sobre ``LEGERE_FORMULAS_LAYOUT``."""
    elegido = (layout or os.environ.get(VAR_LAYOUT) or "auto").strip().lower()
    if elegido not in LAYOUTS:
        raise ValueError(f"layout de fórmulas desconocido: {elegido!r} (auto, v3 o s)")
    return elegido


class ExtractorFormulas:
    """Layout + reconocedor con carga perezosa y segura entre hilos."""

    def __init__(self, modelos_dir: str | Path = "modelos", *, hilos: int = 0,
                 umbral: float | None = None, conf_min: float = 0.0, modelo: str | None = None,
                 layout: str | None = None, perfil=None):
        self._modelo = modelo_elegido(modelo)
        self._layout = layout_elegido(layout)
        self._perfil = perfil
        self._clase = "formula"
        self._dir = Path(modelos_dir)
        self._hilos = hilos
        self._umbral = umbral
        self._conf_min = conf_min
        self._candado = threading.Lock()
        self._detector = None
        self._reconocedor = None

    def disponible(self) -> bool:
        if self._modelo == "pix2text":
            return modelo_disponible(self._dir)
        return formulanet_disponible(self._modelo[11:], self._dir)

    def _asegurar(self):
        if self._reconocedor is None:
            with self._candado:
                if self._reconocedor is None:
                    from legereocr.tablas.detector import DetectorLayout

                    if self._modelo == "pix2text":
                        verificar_modelo(carpeta_modelo(self._dir))
                        reconocedor = ReconocedorFormulas(carpeta_modelo(self._dir), hilos=self._hilos)
                    else:
                        if not formulanet_disponible(self._modelo[11:], self._dir):
                            raise ModeloFormulasError(
                                f"falta {self._modelo}: expórtelo con benchmark/formulas/exportar_formulanet.py "
                                f"a {self._dir / FORMULANET[self._modelo[11:]]['carpeta']}")
                        from .formulanet import ReconocedorFormulaNet

                        info = FORMULANET[self._modelo[11:]]
                        reconocedor = ReconocedorFormulaNet(
                            self._dir / info["carpeta"], hilos=self._hilos,
                            sha256_onnx=info["sha256_onnx"], sha256_vocab=SHA256_VOCAB_FORMULANET)
                    self._detector = self._abrir_layout(DetectorLayout)
                    self._reconocedor = reconocedor
        return self._detector, self._reconocedor

    def _abrir_layout(self, detector_s):
        """PP-DocLayoutV3 (compartido por página con el orden y el Markdown) o PP-DocLayout-S según ``layout``."""
        if self._layout != "s":
            from legereocr.motores import layout_v3

            v3 = layout_v3.obtener(self._dir, self._perfil)
            if v3.disponible():
                self._clase = "display_formula"
                if self._umbral is None:
                    self._umbral = UMBRAL_V3_DEFECTO
                if self._layout == "v3":
                    return v3
                return _CompuertaV3(detector_s(self._dir / "pp_doclayout_s.onnx"), v3)
            if self._layout == "v3":
                raise ModeloFormulasError("falta PP-DocLayoutV3 (layout='v3' / LEGERE_FORMULAS_LAYOUT=v3): "
                                          "python -m legereocr.motores.descarga layout_v3")
        if self._umbral is None:
            self._umbral = UMBRAL_REGION_DEFECTO
        return detector_s(self._dir / "pp_doclayout_s.onnx")

    def extraer(self, imagen_bgr: np.ndarray) -> list[Formula]:
        detector, reconocedor = self._asegurar()
        return extraer_formulas(imagen_bgr, detector, reconocedor, umbral=self._umbral,
                                conf_min=self._conf_min, clase=self._clase)

    def adjuntar(self, pagina: Pagina, imagen_bgr: np.ndarray) -> None:
        """Rellena ``pagina.formulas``. Un fallo queda en ``diagnostico["formulas_error"]`` (no tumba la página)."""
        try:
            pagina.formulas = self.extraer(imagen_bgr)
        except Exception as exc:  # noqa: BLE001 - el OCR de la página ya está hecho
            _log.warning("página %d: lectura de fórmulas fallida: %s", pagina.indice, exc)
            pagina.diagnostico["formulas_error"] = f"{type(exc).__name__}: {exc}"
