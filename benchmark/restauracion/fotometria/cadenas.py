"""Operaciones fotométricas elementales y utilidades de lectura para los experimentos de iteración y de búsqueda guiada.

Todas son imagen -> imagen (uint8, gris o BGR) y devuelven una imagen nueva. ``OPS`` es el catálogo que explora
``busqueda.py`` (aplanar, niveles, gamma, CLAHE, afilado, ruido, curvas de tono); ``FORMULAS`` son las que ``iterar.py``
repite sobre su propia salida.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))

from legereocr.pre import niveles as _niv          # noqa: E402
from legereocr.pre import recetas as _rec          # noqa: E402


def _gris(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def niveles(img):
    return _niv.niveles_por_zona(img).copy()


def aplanar(img):
    return _rec.aplanar_fondo(img)


def aplanar_holgura(img, holgura=1.2):
    """Como ``aplanar_fondo`` pero con holgura: el papel queda en 255/holgura y la sobreestimación local no recorta la tinta."""
    from legereocr.pre import geometria
    alto, ancho = img.shape[:2]
    chico = cv2.dilate(geometria.reducir_lado(img, 256), np.ones((3, 3), np.uint8), iterations=2)
    fondo = cv2.resize(cv2.GaussianBlur(chico, (0, 0), max(chico.shape[:2]) / 12.0), (ancho, alto), interpolation=cv2.INTER_LINEAR)
    plano = img.astype(np.float32) * (255.0 / (np.maximum(fondo.astype(np.float32), 1.0) * holgura))
    return np.clip(plano, 0.0, 255.0).astype(np.uint8)


def aplanar_niveles(img):
    return _niv.niveles_por_zona(_rec.aplanar_fondo(img)).copy()


def autoniveles(img, bajo=0.5, alto=99.5):
    """Estirado global: percentil ``bajo`` a 0 y ``alto`` a 255 (los «niveles» del editor del celular)."""
    g = _gris(img)
    lo, hi = np.percentile(g, (bajo, alto))
    if hi - lo < 4:
        return img.copy()
    lut = np.clip((np.arange(256, dtype=np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def gamma(img, g):
    lut = (np.clip((np.arange(256, dtype=np.float32) / 255.0) ** g, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    return cv2.LUT(img, lut)


def curva_s(img, fuerza=0.6):
    """Curva de tono en S centrada en el punto medio entre el papel (p90) y la tinta (p2) de la página."""
    g = _gris(img)
    t, p = (float(v) for v in np.percentile(g, (2.0, 90.0)))
    if p - t < 6:
        return img.copy()
    x = np.clip((np.arange(256, dtype=np.float32) - t) / (p - t), 0, 1)
    s = x * x * (3 - 2 * x)                                           # smoothstep
    lut = np.clip(((1 - fuerza) * x + fuerza * s) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def clahe(img, clip):
    return _rec.clahe(img, clip)


def afilar(img, c):
    return _rec.afilar(img, c)


def ruido(img, n):
    return _rec.quitar_ruido(img, n)


def sombras(img, cantidad=0.5):
    """«Subir sombras»: levanta los grises oscuros sin tocar blancos ni negros extremos (gamma local sobre el tercio bajo)."""
    x = np.arange(256, dtype=np.float32) / 255.0
    y = x + cantidad * (1 - x) * x * (1 - x) * 4 * (x < 0.5)
    return cv2.LUT(img, np.clip(y * 255.0, 0, 255).astype(np.uint8))


def nlm(img, h=12):
    """Quitar ruido de sensor con medias no locales (más fuerte que la mediana + bilateral de la receta)."""
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, h, 7, 21)
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def suavizar(img, sigma=1.0):
    return cv2.GaussianBlur(img, (0, 0), sigma)


OPS = {
    "apl": aplanar,
    "niv": niveles,
    "aplh": aplanar_holgura,
    "aniv": aplanar_niveles,
    "glob": autoniveles,
    "glob5": lambda i: autoniveles(i, 2.0, 98.0),
    "g05": lambda i: gamma(i, 0.5),
    "g07": lambda i: gamma(i, 0.7),
    "g14": lambda i: gamma(i, 1.4),
    "g20": lambda i: gamma(i, 2.0),
    "cl2": lambda i: clahe(i, 2.0),
    "cl4": lambda i: clahe(i, 4.0),
    "af05": lambda i: afilar(i, 0.5),
    "af10": lambda i: afilar(i, 1.0),
    "ru1": lambda i: ruido(i, 1),
    "ru2": lambda i: ruido(i, 2),
    "s6": lambda i: curva_s(i, 0.6),
    "s10": lambda i: curva_s(i, 1.0),
    "som": sombras,
    "nlm": nlm,
    "gau": suavizar,
}

def niveles_denoise(img, h=12, gain_min=3.0):
    """Niveles por zona y, si el estiramiento amplificó mucho (ganancia mediana >= ``gain_min``), medias no locales."""
    mapas = _niv.mapas_papel_tinta(img)
    salida = _niv.niveles_por_zona(img).copy()
    if mapas is None:
        return salida
    ganancia = 255.0 / max(float(np.median(mapas[0] - mapas[1])), 1.0)
    return nlm(salida, h) if ganancia >= gain_min else salida


FORMULAS = {
    "nivd8": lambda i: niveles_denoise(i, 8.0),
    "nivd14": lambda i: niveles_denoise(i, 14.0),
    "niv": niveles,
    "aniv": aplanar_niveles,
    "tono": lambda i: curva_s(autoniveles(i), 0.6),
    "glob": autoniveles,
}


def aplicar(img, cadena):
    """``cadena``: lista de nombres de ``OPS``."""
    for nombre in cadena:
        img = OPS[nombre](img)
    return img


# --- lectura con confianza -------------------------------------------------------------------------------------

class Lector:
    """Envoltorio de ``Legere.analizar`` sobre arrays: devuelve texto, CER contra la verdad y señales de confianza."""

    def __init__(self, pre: bool = False):
        import os
        os.environ["LEGERE_ARENA"] = "0"
        os.environ["LEGERE_PRE"] = "1" if pre else "0"
        from legereocr import Legere
        from legereocr.post import lineas_confiables
        self._confiables = lineas_confiables
        self.legere = Legere(perfil="auto", modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
        self._dir = Path(tempfile.mkdtemp(prefix="lector_"))
        self._n = 0
        import metricas
        from rapidfuzz.distance import Levenshtein
        self._norm, self._lev = metricas.normalizar, Levenshtein.distance
        self._gts: dict[str, str] = {}

    def gt(self, ruta):
        if ruta not in self._gts:
            self._gts[ruta] = self._norm(Path(ruta).read_text(encoding="utf-8-sig"))
        return self._gts[ruta]

    def leer(self, img, gt_ruta=None):
        ruta = self._dir / f"x{self._n % 4}.png"
        self._n += 1
        cv2.imencode(".png", img)[1].tofile(str(ruta))
        p = self.legere.analizar(ruta).paginas[0]
        texto = "\n".join(l.texto for l in self._confiables(p) if l.texto)
        lin = [l for l in p.lineas if l.texto]
        n = sum(len(l.texto) for l in lin)
        suma = sum(len(l.texto) * l.confianza for l in lin)
        reg = {"conf": round(suma / n, 4) if n else 0.0, "nchar": n, "sumconf": round(suma, 1),
               "nlin": len(lin), "texto": texto}
        if gt_ruta:
            gt = self.gt(gt_ruta)
            reg["dist"] = self._lev(gt, self._norm(texto))
            reg["n"] = max(len(gt), 1)
            reg["cer"] = round(reg["dist"] / reg["n"], 5)
        return reg


def cargar(ruta):
    return cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)
