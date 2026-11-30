"""Desbloqueo de páginas con JPEG muy comprimido (compuerta por blocosidad).

Un JPEG de calidad baja deja una rejilla de bloques de 8x8: los saltos de brillo en las fronteras de la rejilla superan
a los de cualquier otra posición. El detector y el reconocedor leen esa rejilla como trazo (en ``j4`` el detector pequeño
emitía ~1000 renglones de basura) y las recetas de contraste (niveles, CLAHE, afilado) la amplifican. La medida es la
clásica de blocosidad: razón entre la media del salto (recortado a ``TOPE_SALTO``) en las fronteras ``x % 8 == 7`` y en las
demás posiciones, en el mayor de los dos ejes. La tinta cae igual en todas las posiciones, así que no la mueve: páginas
limpias o de JPEG normal dan 1.0-1.9; calidad 15 da ~2.2, calidad 8 ~3.2 y calidad 4 más de 10 (banco duro; en tinta de mucho contraste la razón baja).

Solo si la razón supera ``UMBRAL_BLOCOSIDAD`` se suaviza la página (por defecto, filtro de borde 8x8; gauss de ``SIGMA_DESBLOQUEO`` en el modo ``g:S``) ANTES de todo lo demás,
a la resolución de entrada (la rejilla vive en la geometría nativa; reescalar la mezcla). Una página que no la supera
sale INTACTA (mismo array) y solo paga la medida (~5 ms por página). Encendido por defecto; ``LEGERE_JPEG=0`` lo apaga.
Medición: ``benchmark/restauracion/fotometria/RESULTADOS-jpeg-oct28.md``, ``RESULTADOS-jpeg2-oct28.md`` y ``VERIFICACION-jpeg-oct28.md``.
"""

from __future__ import annotations
from .. import _entorno

import functools
import logging
import math
import os

import cv2
import numpy as np

UMBRAL_BLOCOSIDAD = 3.0
SIGMA_DESBLOQUEO = 1.5
TOPE_SALTO = 20.0           # los saltos mayores son borde de tinta (caen igual en toda posición): se recortan
LADO_MUESTRA = 640          # filas (columnas) máximas muestreadas por eje: acota el costo en páginas grandes
LADO_MINIMO = 64            # una imagen menor no tiene rejilla que medir


def activo() -> bool:
    """Por DEFECTO ENCENDIDO (verificación independiente del 28-oct, ``VERIFICACION-jpeg-oct28.md``); ``LEGERE_JPEG=0`` lo apaga."""
    return _entorno.booleano("LEGERE_JPEG", True)


_EXACTO_F32 = 1 << 24       # una suma entera por debajo de esto es exacta en float32 (cualquier orden de suma)


def _media_f32(suma: int, n: int) -> float:
    """La ``mean`` de numpy sobre float32 (suma float32 / n, vía float64 y de vuelta a float32) para una suma entera exacta."""
    return float(np.float32(np.float32(suma) / np.intp(n)))


def _eje(g: np.ndarray, columnas: bool = False) -> float:
    """Razón frontera/resto de los saltos entre columnas vecinas de ``g`` (filas muestreadas).

    ``columnas=True`` mide los saltos entre filas vecinas (columnas muestreadas): es ``_eje(g.T)`` sin materializar la traspuesta.
    Los saltos son enteros pequeños (|a-b| acotado a ``TOPE_SALTO``): se calculan en uint8 y sus sumas son exactas, así que la razón
    es la misma, al bit, que la de promediar en float32 (``_eje_referencia``) mientras la suma quepa en float32 (si no, ese camino)."""
    alto, ancho = g.shape
    if columnas:
        m = g[:, ::max(1, ancho // LADO_MUESTRA)]
        a, b, eje = m[1:], m[:-1], 0
    else:
        m = g[::max(1, alto // LADO_MUESTRA)]
        a, b, eje = m[:, 1:], m[:, :-1], 1
    n_saltos = a.shape[eje]
    if n_saltos < 8:
        return 1.0
    d = cv2.absdiff(a, b)
    np.minimum(d, np.uint8(TOPE_SALTO), out=d)
    frontera = d[7::8] if eje == 0 else d[:, 7::8]
    total_f, total = int(frontera.sum(dtype=np.int64)), int(d.sum(dtype=np.int64))
    if total >= _EXACTO_F32:
        return _eje_referencia(g.T if columnas else g)
    n_f = frontera.size
    dentro = _media_f32(total - total_f, d.size - n_f)
    return _media_f32(total_f, n_f) / max(dentro, 1e-6)


def _eje_referencia(g: np.ndarray) -> float:
    """Definición original (float32 de numpy): referencia de las pruebas y camino de las sumas que no caben en float32."""
    alto, ancho = g.shape
    paso = max(1, alto // LADO_MUESTRA)
    m = g[::paso].astype(np.float32)
    d = np.minimum(np.abs(np.diff(m, axis=1)), np.float32(TOPE_SALTO))
    frontera = (np.arange(d.shape[1]) % 8) == 7
    if not frontera.any() or frontera.all():
        return 1.0
    dentro = float(d[:, ~frontera].mean())
    return float(d[:, frontera].mean()) / max(dentro, 1e-6)


def blocosidad(img: np.ndarray) -> float:
    """Blocosidad JPEG de una imagen BGR/gris uint8 en su rejilla nativa (1.0 = sin rejilla)."""
    if img.ndim == 3:
        g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        g = img
    if min(g.shape[:2]) < LADO_MINIMO or g.dtype != np.uint8:
        return 1.0
    return max(_eje(g), _eje(g, columnas=True))


def alto_letra(img: np.ndarray) -> float:
    """Alto mediano (px) de los componentes de tinta: estima el tamaño de la letra (0.0 si no hay tinta)."""
    g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    escala = max(1, max(g.shape) // 1600)
    if escala > 1:
        g = g[::escala, ::escala]
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    alto = st[1:, cv2.CC_STAT_HEIGHT]
    area = st[1:, cv2.CC_STAT_AREA]
    ok = (alto >= 3) & (alto <= 80 // escala + 10) & (area >= 6)
    if ok.sum() < 20:
        return 0.0
    return float(np.median(alto[ok])) * escala


def _borde_eje(f: np.ndarray, alpha: float, beta: float, tc: float) -> None:
    """Desbloqueo de BORDE (estilo H.264) sobre las fronteras de columna 8k de ``f`` (H, W, C) float32, en sitio."""
    cols = np.arange(8, f.shape[1] - 2, 8)
    if cols.size == 0:
        return
    y = f.mean(axis=2)
    p0, p1, p2 = y[:, cols - 1], y[:, cols - 2], y[:, cols - 3]
    q0, q1, q2 = y[:, cols], y[:, cols + 1], y[:, cols + 2]
    m = (np.abs(p0 - q0) < alpha) & (np.abs(p1 - p0) < beta) & (np.abs(q1 - q0) < beta)
    d = np.clip(((q0 - p0) * 4 + (p1 - q1)) / 8, -tc, tc) * m          # (H, nc)
    mp = m & (np.abs(p2 - p0) < beta)
    mq = m & (np.abs(q2 - q0) < beta)
    dp1 = np.clip((p2 + (p0 + q0) / 2 - 2 * p1) / 2, -tc / 2, tc / 2) * mp
    dq1 = np.clip((q2 + (p0 + q0) / 2 - 2 * q1) / 2, -tc / 2, tc / 2) * mq
    f[:, cols - 1] += d[:, :, None]
    f[:, cols] -= d[:, :, None]
    f[:, cols - 2] += dp1[:, :, None]
    f[:, cols + 1] += dq1[:, :, None]


_HALO_FRANJA = 16           # filas de más a cada lado de una franja (múltiplo de 8): una frontera ausente corrompe 2 filas
_PX_FRANJA = 4_000_000      # píxeles por franja en el camino por franjas


def desbloqueo_borde(img: np.ndarray, alpha: float = 40.0, beta: float = 14.0, tc: float = 12.0, pasadas: int = 2) -> np.ndarray:
    """Suaviza SOLO las discontinuidades de las fronteras de 8x8 (no el interior del bloque): respeta la letra fina.

    Por encima de ``foto.lado_maximo_pre()`` (llamador directo con una imagen enorme; la ingesta deja la de trabajo en 3200 px)
    corre por franjas de filas y da los mismos bytes: a 150 Mpx la copia float32 entera y sus traspuestas pedían 7.3 GB (D4-9)."""
    from legereocr.pre.foto import lado_maximo_pre

    if max(img.shape[:2]) > lado_maximo_pre():
        return _desbloqueo_por_franjas(img, alpha, beta, tc, pasadas)
    return _desbloqueo_entero(img, alpha, beta, tc, pasadas)


def _desbloqueo_por_franjas(img: np.ndarray, alpha: float, beta: float, tc: float, pasadas: int) -> np.ndarray:
    """Franjas que empiezan en múltiplo de 8 con ``_HALO_FRANJA`` filas de margen: las fronteras de fila son las mismas que en
    la imagen entera y las que faltan en el borde de una franja solo tocan filas del margen (el paso de columnas no mezcla filas)."""
    alto, ancho = img.shape[:2]
    filas = max(64, (_PX_FRANJA // max(ancho, 1)) // 8 * 8)
    out = np.empty_like(img)
    for a in range(0, alto, filas):
        b = min(alto, a + filas)
        s, e = max(0, a - _HALO_FRANJA), min(alto, b + _HALO_FRANJA)
        out[a:b] = _desbloqueo_entero(img[s:e], alpha, beta, tc, pasadas)[a - s:b - s]
    return out


def _desbloqueo_entero(img: np.ndarray, alpha: float, beta: float, tc: float, pasadas: int) -> np.ndarray:
    f = (img[:, :, None] if img.ndim == 2 else img).astype(np.float32)
    for _ in range(int(pasadas)):
        _borde_eje(f, alpha, beta, tc)
        ft = np.ascontiguousarray(f.transpose(1, 0, 2))
        _borde_eje(ft, alpha, beta, tc)
        f = np.ascontiguousarray(ft.transpose(1, 0, 2))
    out = np.clip(f + 0.5, 0, 255).astype(np.uint8)
    return out[:, :, 0] if img.ndim == 2 else out


def _modo() -> str:
    return os.environ.get("LEGERE_JPEG_MODO", "borde").strip()


def sigma_para(b: float, h: float, modo: str) -> float:
    """Sigma del gauss según el modo experimental: ``g:S`` fijo, ``prop:A,LO,HI`` por blocosidad, ``letra:H0,H1,HI,LO`` por tamaño de letra."""
    tipo, _, args = modo.partition(":")
    v = [float(x) for x in args.split(",") if x] if args else []
    if tipo == "g":
        return v[0] if v else SIGMA_DESBLOQUEO
    if tipo == "prop":
        a, lo, hi = (v + [0.5, 0.4, 1.5][len(v):])[:3]
        return float(np.clip(a * (b - 2.0), lo, hi))
    if tipo == "letra":
        h0, h1, hi, lo = (v + [8.0, 14.0, 1.5, 0.0][len(v):])[:4]
        if h <= 0:
            return hi
        return float(lo + (hi - lo) * np.clip((h - h0) / max(h1 - h0, 1e-6), 0, 1))
    if tipo == "pl":                                       # proporcional a la blocosidad Y a la letra
        a, lo, hi, h0, h1 = (v + [0.5, 0.4, 1.5, 8.0, 14.0][len(v):])[:5]
        sb = float(np.clip(a * (b - 2.0), lo, hi))
        k = 1.0 if h <= 0 else float(np.clip((h - h0) / max(h1 - h0, 1e-6), 0, 1))
        return sb * k
    raise ValueError(modo)


def desbloquear(img: np.ndarray, b: float = 0.0) -> np.ndarray:
    """Desbloquea según el modo (experimental: ``LEGERE_JPEG_MODO``); misma forma y tipo."""
    modo = _modo()
    if modo.startswith("borde"):
        v = [float(x) for x in modo.partition(":")[2].split(",") if x]
        return desbloqueo_borde(img, *v)
    if modo.startswith("bg"):                              # borde y luego gauss suave
        v = [float(x) for x in modo.partition(":")[2].split(",") if x]
        s = v[0] if v else 0.7
        return cv2.GaussianBlur(desbloqueo_borde(img), (0, 0), s)
    h = alto_letra(img) if modo.startswith(("letra", "pl")) else 0.0
    s = sigma_para(b, h, modo)
    if s <= 0.05:
        return img
    return cv2.GaussianBlur(img, (0, 0), s)


@functools.lru_cache(maxsize=8)
def _umbral_env(crudo: str) -> float:
    """``LEGERE_JPEG_UMBRAL`` como número finito; una errata (``abc``, ``nan``, ``inf``) avisa UNA vez y rige el default."""
    if not crudo:
        return UMBRAL_BLOCOSIDAD
    try:
        valor = float(crudo)
    except ValueError:
        valor = math.nan
    if not math.isfinite(valor):
        logging.getLogger("legereocr.pre.jpeg").warning(
            "LEGERE_JPEG_UMBRAL=%r ignorada (no es un número finito): rige %s", crudo, UMBRAL_BLOCOSIDAD)
        return UMBRAL_BLOCOSIDAD
    return valor


def aplicar(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Mide la blocosidad y desbloquea solo si pasa el umbral. Devuelve ``(imagen, info)``.

    ``info`` (va al diagnóstico como ``jpeg``): ``blocosidad`` y ``desbloqueada``. Apagado (``LEGERE_JPEG=0``) devuelve la
    imagen y ``{}``. Si no pasa el umbral la imagen es el MISMO array de entrada.
    """
    if not activo():
        return img, {}
    b = blocosidad(img)
    umbral = _umbral_env(os.environ.get("LEGERE_JPEG_UMBRAL", "").strip())
    if b <= umbral:
        return img, {"blocosidad": round(b, 2), "desbloqueada": False}
    return desbloquear(img, b), {"blocosidad": round(b, 2), "desbloqueada": True}


def rec2_modo() -> tuple[float, float] | None:
    """Lectura escalonada (``LEGERE_JPEG_REC2``): ``None`` = apagada; ``(margen, tau)``: el medium relee los renglones con
    confianza < ``tau`` y reemplaza si su confianza + ``margen`` >= la del latino. Formato ``conf[:margen[:tau]]`` o ``medium``."""
    v = os.environ.get("LEGERE_JPEG_REC2", "").strip().lower()
    if not v or v in ("0", "off", "no"):
        return None
    if v == "medium":
        return 1e9, 1e9
    partes = v.split(":")
    margen = float(partes[1]) if len(partes) > 1 else 0.0
    tau = float(partes[2]) if len(partes) > 2 else 1.01
    return margen, tau


def sin_pre() -> bool:
    """Experimental (``LEGERE_JPEG_PRE=0``): en la página bloqueada se salta la corrección de recetas."""
    return (not _entorno.booleano("LEGERE_JPEG_PRE", True))
