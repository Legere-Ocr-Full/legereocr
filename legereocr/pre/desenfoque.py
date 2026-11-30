"""Deshacer el desenfoque (foco o movimiento) del texto: PRIMER paso del preprocesado, opt-in ``LEGERE_DESENFOQUE=1``.

Tres piezas separadas y reutilizables (el calco vectorial usará la PSF):

* ``medir_borrosidad(gris) -> dict``: ``medios`` (fracción de tonos intermedios junto a los bordes; lo nítido es bimodal)
  y ``ancho_borde`` (px). Compuerta: ``medios > MEDIOS_UMBRAL`` = borrosa (ROC en ``benchmark/restauracion/desenfoque``:
  AUC 1.0 y 0 falsos positivos en 7 clases de nítidas, incl. letra fina, negrita, 150 dpi, térmica y tinta pálida).
* ``estimar_psf(gris) -> (kernel | None, info)``: PSF CIEGA propia del texto. ``kernel`` float32 41x41 que suma 1, o ``None``
  si la página es nítida. ``info``: ``tipo`` (``gauss``/``mov``/``nitida``), ``sigma_esp``, ``mov_largo``, ``mov_ang``.
  Foco -> gaussiana por la caída del espectro de potencia respecto del texto limpio; movimiento -> largo y ángulo por
  cepstrum + anisotropía. La calibración vale para letra de hasta ~45 px de alto.
* ``deconvolucionar(gris, kernel) -> gris_u8``: prior L0 de intensidad y gradiente (Pan et al. 2014, HQS) en FFT,
  sobre densidad de tinta y recortada a [tinta, papel] (sin halos). Aplana antes el fondo si hay sombra.

``aplicar(img, diag)`` encadena todo con las compuertas. Una página nítida, de poca luz (papel < 100: el aplanado
amplifica el ruido, medido) o con letra fuera de calibración sale INTACTA.
"""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np

_log = logging.getLogger("legereocr.pre.desenfoque")

__all__ = ["es_borrosa", "VAR_DESENFOQUE", "MEDIOS_UMBRAL", "activo", "medir_borrosidad", "estimar_psf", "deconvolucionar", "aplicar"]

VAR_DESENFOQUE = "LEGERE_DESENFOQUE"
DEFECTO = "juezl0"             # valor por defecto (decima vuelta): juez OCR + L0 con compuerta por diagnostico; ``LEGERE_DESENFOQUE=0`` lo apaga
MEDIOS_UMBRAL = 0.476
PAPEL_MIN = 100.0          # brillo del papel bajo el cual no se toca (poca luz: gana "recetas y luego deconvolución"; el rango
#                            papel-tinta no sirve: una página muy borrosa también lo pierde)
ALTO_LETRA_MAX = 45.0      # letra más alta que esto: fuera de la calibración espectral (el estimador de altura es errático en las muy movidas, solo se usa el tope)
MAX_PIXELES = 16_000_000
LADO_REF = 1980.0          # lado largo de la página de calibración (px): A4 a ~170 dpi
_REF_B3 = 6.554            # log10 potencia 0.11-0.14 ciclos/px del texto limpio (recortes de 256 px)
_MOV_ANISO, _MOV_FZ = 0.68, 3.5
_MOV_FZ_RAPIDO = 3.3        # la version rapida elige los recortes a media resolucion y su fz sale ~0.1 mas baja: umbral algo mas bajo (sensibilidad 116/118 contra 115/118 en el sintetico, disparo igual)
_SESGO_LARGO = 1.6         # el cepstrum sobreestima el largo del movimiento en ~1.6 px (medido)


def metodo() -> str:
    """Método elegido por ``LEGERE_DESENFOQUE``: ``"0"`` (apagado; por defecto ``"juezl0"``), ``"l0"`` (``1``/``l0``: prior L0 en ``pre.corregir``),
    ``"tv_jpsf"`` (juez OCR de la PSF + TV, ``pre.deconvolucion``, tras la primera lectura), ``"juez"`` (juez OCR barato de ``pre.juez_ocr`` + L0), ``"juezl0"`` (híbrido: L0 de base y el juez solo lo reemplaza si su núcleo puntúa más) o ``"auto"`` (híbrido: L0 primero y el
    juez OCR solo si la confianza queda baja)."""
    v = os.environ.get(VAR_DESENFOQUE, DEFECTO).strip().lower()
    if v in ("1", "on", "true", "si", "l0"):
        return "l0"
    if v in ("tv_jpsf", "jpsf"):
        return "tv_jpsf"
    if v in ("juez", "juez_ocr"):
        return "juez"
    if v in ("juezl0", "juez_l0"):
        return "juezl0"
    if v in ("auto", "hibrido"):
        return "auto"
    return "0"


def activo() -> bool:
    """¿Corre el L0 dentro de ``pre.corregir``? (métodos ``l0`` y ``auto``)."""
    return metodo() in ("l0", "auto")


def _niveles_u8(g: np.ndarray) -> tuple[float, float]:
    """Mismos números que ``_niveles`` para una imagen uint8, desde el histograma (sin ordenar ~4 Mpx: 3x menos tiempo)."""
    cnt = np.bincount(g.ravel(), minlength=256).astype(np.int64)
    acum = np.cumsum(cnt)
    n = int(acum[-1])

    def kesimo(k):                       # k-ésimo menor (base 0)
        return int(np.searchsorted(acum, k, side="right"))

    def pct(q, c=None):                  # percentil lineal de numpy sobre el conjunto del histograma ``c``
        a = acum if c is None else np.cumsum(c)
        m = int(a[-1])
        pos = q / 100.0 * (m - 1)
        lo = int(np.floor(pos))
        v0, v1 = int(np.searchsorted(a, lo, side="right")), int(np.searchsorted(a, min(lo + 1, m - 1), side="right"))
        return v0 + (v1 - v0) * (pos - lo)

    p50 = pct(50)
    cnt_sup = cnt.copy()
    cnt_sup[:int(np.ceil(p50 - 1e-9))] = 0       # f >= p50
    m = int(cnt_sup.sum())
    sup = np.cumsum(cnt_sup)
    mediana = 0.5 * (int(np.searchsorted(sup, (m - 1) // 2, side="right")) + int(np.searchsorted(sup, m // 2, side="right")))
    return float(mediana), pct(0.3)


def _niveles(g):
    if g.dtype == np.uint8 and g.size:
        papel, tinta = _niveles_u8(g)
        return papel, min(tinta, papel - 4.0)
    f = g.astype(np.float32)
    papel = float(np.median(f[f >= np.percentile(f, 50)]))
    tinta = float(np.percentile(f, 0.3))
    return papel, min(tinta, papel - 4.0)


def medir_borrosidad(g: np.ndarray) -> dict:
    f = g.astype(np.float32)
    papel = float(np.median(f[f >= np.percentile(f, 50)]))
    rango = max(papel - float(np.percentile(f, 0.5)), 6.0)
    s = cv2.GaussianBlur(np.clip((papel - f) / rango, -0.5, 1.5), (0, 0), 0.7)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = np.hypot(gx, gy)
    rl = cv2.dilate(s, np.ones((7, 7), np.uint8)) - cv2.erode(s, np.ones((7, 7), np.uint8))
    ok = (mag >= 0.9 * cv2.dilate(mag, np.ones((3, 3), np.uint8))) & (mag > 0.08) & (rl > 0.5)
    if int(ok.sum()) <= 200:
        return {"medios": float("nan"), "ancho_borde": float("nan")}
    zona = cv2.dilate(ok.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return {"medios": float(((s > 0.2) & (s < 0.8))[zona].mean()),
            "ancho_borde": float(np.median(rl[ok] / mag[ok]))}


def _aplanar(g):
    """Divide por el fondo local y lleva el papel a 235: deja la imagen en la escala de la calibración."""
    f = g.astype(np.float32)
    bg = cv2.GaussianBlur(cv2.dilate(f, np.ones((15, 15), np.uint8)), (0, 0), 25)
    if bg.min() >= 215 and (bg.max() - bg.min()) / bg.mean() < 0.06:
        return g
    return np.clip(235.0 - (bg - f) * (235.0 / np.maximum(bg, 20.0)), 0, 255).astype(np.uint8)


def _recortes(g, n, lado):
    lap = cv2.Laplacian(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0), cv2.CV_32F)
    h, w = g.shape
    cand = sorted(((float(np.abs(lap[y:y + lado, x:x + lado]).mean()), y, x)
                   for y in range(0, h - lado + 1, lado // 2) for x in range(0, w - lado + 1, lado // 2)), reverse=True)
    out = []
    for _, y, x in cand:
        if all(abs(y - yy) >= lado or abs(x - xx) >= lado for yy, xx in out):
            out.append((y, x))
        if len(out) == n:
            break
    return [g[y:y + lado, x:x + lado] for y, x in out]


def _espectro(g, n=8, lado=256):
    crops = _recortes(g, n, lado)
    if not crops:
        return None
    ven = np.outer(np.hanning(lado), np.hanning(lado)).astype(np.float32)
    p = sum(np.abs(np.fft.fft2((c.astype(np.float32) - c.mean()) * ven)) ** 2 for c in crops)
    return p / len(crops)


def _linea(largo, ang, tam=41):
    s = 8
    k = np.zeros((tam * s, tam * s), np.float32)
    c = tam * s // 2
    dx, dy = np.cos(np.radians(ang)) * largo / 2 * s, -np.sin(np.radians(ang)) * largo / 2 * s
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, s)
    k = cv2.resize(k, (tam, tam), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def _aplanar_rapido(g):
    """``_aplanar`` con el fondo estimado a 1/4 de resolución (dilatación 5x5 y desenfoque sigma 6.25 allí ~ 15x15 y sigma 25 a tamaño completo): ~15x
    más barato en una página de 4 MPx. Solo lo usa la compuerta de ``juezl0`` (``estimar_psf(..., rapido=True)``); el camino normal no cambia."""
    f = g.astype(np.float32)
    h, w = f.shape
    sm = cv2.resize(f, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.GaussianBlur(cv2.dilate(sm, np.ones((5, 5), np.uint8)), (0, 0), 6.25), (w, h), interpolation=cv2.INTER_LINEAR)
    if bg.min() >= 215 and (bg.max() - bg.min()) / bg.mean() < 0.06:
        return g
    return np.clip(235.0 - (bg - f) * (235.0 / np.maximum(bg, 20.0)), 0, 255).astype(np.uint8)


def estimar_psf(gris: np.ndarray, escala: float = 1.0, rapido: bool = False) -> tuple[np.ndarray | None, dict]:
    """PSF ciega del texto (ver docstring del módulo). ``None`` = nítida.

    ``gris`` debe venir en la escala de la calibración (página de ~1980 px de lado largo, A4 a ~170 dpi). ``escala`` es el
    factor aplicado para llegar ahí (px calibración = px originales x escala): el kernel devuelto está en px ORIGINALES.
    ``rapido``: fondo a 1/4 de resolución (compuerta de ``juezl0``; el tipo ``gauss``/``mov``/``nitida`` coincide con el normal en ~92 % de las páginas)."""
    if rapido == "v1":                                   # primera version de la compuerta (A/B en benchmark)
        return _psf_desde_espectro(_espectro(_aplanar_rapido(gris)), escala)
    if rapido:
        return _psf_desde_espectro_rapido(_espectro_rapido(gris), escala)
    return _psf_desde_espectro(_espectro(_aplanar(gris)), escala)


_MASC: dict = {}


def _mascaras(n: int):
    """Mallas de frecuencia y anillos de ``_psf_desde_espectro`` para un lado ``n`` (se calculan una vez)."""
    if n not in _MASC:
        fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
        f = np.hypot(fx, fy)
        yy, xx = np.mgrid[0:n, 0:n] - n // 2
        r = np.hypot(xx, yy)
        _MASC[n] = (fy, fx, f, (f >= 0.11) & (f < 0.14), np.degrees(np.arctan2(-fy, fx)) % 180, (f >= 0.08) & (f < 0.16), (r >= 3) & (r <= 40))
    return _MASC[n]


def _potencia2(c: np.ndarray) -> np.ndarray:
    """|FFT|^2 en float32 con ``cv2.dft`` (``np.fft`` trabaja en doble precision: ~8x mas lento en recortes de 256 px)."""
    z = cv2.dft(c.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    return z[:, :, 0] ** 2 + z[:, :, 1] ** 2


def _recortes_rapido(g: np.ndarray, n: int, lado: int) -> list[tuple[int, int]]:
    """Esquinas de los ``n`` recortes de ``lado`` px con mas energia de Laplaciano (como ``_recortes``), pero midiendo la energia a MEDIA
    resolucion (una pagina de 3 MPx cuesta ~4x menos) con ``boxFilter`` y sin recorrer la pagina con bucles de Python."""
    h, w = g.shape
    mh, mw, ml = h // 2, w // 2, lado // 2
    gs = cv2.resize(g, (mw, mh), interpolation=cv2.INTER_AREA).astype(np.float32)
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gs, (0, 0), 0.5), cv2.CV_32F))
    caja = cv2.boxFilter(lap, -1, (ml, ml), normalize=True, borderType=cv2.BORDER_REFLECT)
    paso = max(ml // 2, 1)
    cand = sorted(((float(caja[y + paso, x + paso]), 2 * y, 2 * x) for y in range(0, mh - ml + 1, paso) for x in range(0, mw - ml + 1, paso)), reverse=True)
    out: list[tuple[int, int]] = []
    for _, y, x in cand:
        y, x = min(y, h - lado), min(x, w - lado)
        if all(abs(y - yy) >= lado or abs(x - xx) >= lado for yy, xx in out):
            out.append((y, x))
        if len(out) == n:
            break
    return out


def _espectro_rapido(g: np.ndarray, n: int = 8, lado: int = 256) -> np.ndarray | None:
    """Espectro medio de los ``n`` mejores recortes con el fondo aplanado SOLO dentro de los recortes (fondo estimado a 1/4 de
    resolucion; ``_aplanar_rapido`` aplana la pagina entera para usar solo 8 ventanas). Devuelve ``None`` si no hay recortes."""
    h, w = g.shape
    if h < lado or w < lado:
        return None
    pos = _recortes_rapido(g, n, lado)
    if not pos:
        return None
    sm = cv2.resize(g, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg = cv2.GaussianBlur(cv2.dilate(sm, np.ones((5, 5), np.uint8)), (0, 0), 6.25)
    plano = bg.min() >= 215 and (bg.max() - bg.min()) / bg.mean() < 0.06
    ven = np.outer(np.hanning(lado), np.hanning(lado)).astype(np.float32)
    acum = np.zeros((lado, lado), np.float32)
    for y, x in pos:
        c = g[y:y + lado, x:x + lado].astype(np.float32)
        if not plano:
            b = cv2.resize(bg[y // 4:(y + lado) // 4 + 2, x // 4:(x + lado) // 4 + 2], None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)[:lado, :lado]
            c = np.clip(235.0 - (b - c) * (235.0 / np.maximum(b, 20.0)), 0, 255)
        acum += _potencia2((c - c.mean()) * ven)
    return acum / len(pos)


def _psf_desde_espectro_rapido(p: np.ndarray | None, escala: float) -> tuple[np.ndarray | None, dict]:
    """``_psf_desde_espectro`` con mallas en cache y el cepstrum por ``cv2.dft`` (mismas decisiones; ~3x mas rapido)."""
    if p is None:
        return None, {"tipo": "sin_texto"}
    n = p.shape[0]
    fy, fx, f, banda3, th, banda_aniso, m = _mascaras(n)
    b3 = np.log10(p[banda3].mean())
    sig = float(np.sqrt(max(_REF_B3 - b3, 0.0) / 0.4343) / (2 * np.pi * 0.125))
    lp = np.log(p.astype(np.float32) + 1e-3)
    x = lp - cv2.GaussianBlur(lp, (0, 0), 6)
    z = cv2.dft(np.dstack([x, np.zeros_like(x)]), flags=cv2.DFT_INVERSE | cv2.DFT_SCALE)
    c = np.fft.fftshift(z[:, :, 0])
    i = np.unravel_index(np.argmin(np.where(m, c, np.inf)), c.shape)
    dy, dx = i[0] - n // 2, i[1] - n // 2
    largo, ang = float(np.hypot(dx, dy)), float(np.degrees(np.arctan2(-dy, dx)) % 180)
    fz = float((np.median(c[m]) - c[i]) / (c[m].std() + 1e-9))

    def cuna(a):
        d = np.abs(((th - a) + 90) % 180 - 90)
        return np.log10(p[banda_aniso & (d <= 20)].mean())
    aniso = float(cuna((ang + 90) % 180) - cuna(ang))
    info = {"sigma_esp": round(sig, 2), "mov_largo": round(largo, 1), "mov_ang": round(ang, 1), "aniso": round(aniso, 2), "fz": round(fz, 2)}
    if fz >= _MOV_FZ_RAPIDO and aniso >= _MOV_ANISO:
        info["tipo"] = "mov"
        return _linea(min(max(largo - _SESGO_LARGO, 1.5) / escala, 60.0), ang, 81 if escala < 0.7 else 41), info
    if sig < 0.9:
        info["tipo"] = "nitida"
        return None, info
    sig = sig / escala
    mitad = int(min(max(20, 4 * sig), 60))
    yk, xk = np.mgrid[-mitad:mitad + 1, -mitad:mitad + 1].astype(np.float32)
    k = np.exp(-(xk * xk + yk * yk) / (2 * sig * sig))
    info["tipo"] = "gauss"
    return (k / k.sum()).astype(np.float32), info


def estimar_psf_parches(parches: list[np.ndarray], escala: float = 1.0, lado: int = 256) -> tuple[np.ndarray | None, dict]:
    """``estimar_psf`` sobre parches ya elegidos (a la escala de calibración, de ``lado`` px o más) en vez de buscarlos en la página entera:
    mismo estimador, sin aplanar ni barrer la página (la compuerta rápida de ``juezl0`` ya tiene los parches con bordes)."""
    crops = []
    for q in parches:
        if q.shape[0] < lado or q.shape[1] < lado:
            continue
        y, x = (q.shape[0] - lado) // 2, (q.shape[1] - lado) // 2
        crops.append(_aplanar(q)[y:y + lado, x:x + lado])
    if not crops:
        return None, {"tipo": "sin_texto"}
    ven = np.outer(np.hanning(lado), np.hanning(lado)).astype(np.float32)
    p = sum(np.abs(np.fft.fft2((c.astype(np.float32) - c.mean()) * ven)) ** 2 for c in crops) / len(crops)
    return _psf_desde_espectro(p, escala)


def _psf_desde_espectro(p: np.ndarray | None, escala: float) -> tuple[np.ndarray | None, dict]:
    if p is None:
        return None, {"tipo": "sin_texto"}
    n = p.shape[0]
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    f = np.hypot(fx, fy)
    # sigma por la caída de potencia en 0.11-0.14 ciclos/px
    b3 = np.log10(p[(f >= 0.11) & (f < 0.14)].mean())
    sig = float(np.sqrt(max(_REF_B3 - b3, 0.0) / 0.4343) / (2 * np.pi * 0.125))
    # movimiento: pico negativo del cepstrum en el anillo 3..40 px
    lp = np.log(p + 1e-3)
    c = np.fft.fftshift(np.real(np.fft.ifft2(lp - cv2.GaussianBlur(lp, (0, 0), 6))))
    yy, xx = np.mgrid[0:n, 0:n] - n // 2
    r = np.hypot(xx, yy)
    m = (r >= 3) & (r <= 40)
    i = np.unravel_index(np.argmin(np.where(m, c, np.inf)), c.shape)
    dy, dx = i[0] - n // 2, i[1] - n // 2
    largo, ang = float(np.hypot(dx, dy)), float(np.degrees(np.arctan2(-dy, dx)) % 180)
    fz = float((np.median(c[m]) - c[i]) / (c[m].std() + 1e-9))
    th = np.degrees(np.arctan2(-fy, fx)) % 180

    def cuna(a):
        d = np.abs(((th - a) + 90) % 180 - 90)
        return np.log10(p[(f >= 0.08) & (f < 0.16) & (d <= 20)].mean())
    aniso = float(cuna((ang + 90) % 180) - cuna(ang))
    info = {"sigma_esp": round(sig, 2), "mov_largo": round(largo, 1), "mov_ang": round(ang, 1), "aniso": round(aniso, 2), "fz": round(fz, 2)}
    if fz >= _MOV_FZ and aniso >= _MOV_ANISO:
        info["tipo"] = "mov"
        return _linea(min(max(largo - _SESGO_LARGO, 1.5) / escala, 60.0), ang, 81 if escala < 0.7 else 41), info
    if sig < 0.9:
        info["tipo"] = "nitida"
        return None, info
    sig = sig / escala
    mitad = int(min(max(20, 4 * sig), 60))
    yk, xk = np.mgrid[-mitad:mitad + 1, -mitad:mitad + 1].astype(np.float32)
    k = np.exp(-(xk * xk + yk * yk) / (2 * sig * sig))
    info["tipo"] = "gauss"
    return (k / k.sum()).astype(np.float32), info


def _tam_fft(n: int) -> int:
    """Menor tamaño >= ``n`` cuyos únicos factores primos son 2, 3 y 5 (la FFT de numpy lo agradece)."""
    while True:
        m = n
        for f in (2, 3, 5):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


def espectro_nucleo(kernel: np.ndarray, h: int, w: int) -> np.ndarray:
    """``rfft2`` del núcleo centrado (``roll`` a la esquina) en un lienzo ``h x w``, sin transformar el lienzo vacío: FFT de las ``ph`` filas del
    núcleo, FFT de columnas con relleno y el desplazamiento de centrado como fase separable (misma matemática, ~3x menos tiempo)."""
    ph, pw = kernel.shape
    R = np.fft.rfft(kernel.astype(np.float32), n=w, axis=1)
    C = np.fft.fft(R, n=h, axis=0)
    fy = np.exp(2j * np.pi * (ph // 2) * np.arange(h) / h)
    fx = np.exp(2j * np.pi * (pw // 2) * np.arange(w // 2 + 1) / w)
    return (C * (fy[:, None] * fx[None, :]).astype(np.complex64)).astype(np.complex64)


def _dif(a: np.ndarray, eje: int, out: np.ndarray) -> np.ndarray:
    """``out = roll(a, -1, eje) - a`` (diferencia hacia adelante, borde circular) sin materializar el ``roll``. ``eje`` es -1 o -2."""
    if eje == -1:
        np.subtract(a[..., 1:], a[..., :-1], out=out[..., :-1])
        np.subtract(a[..., :1], a[..., -1:], out=out[..., -1:])
    else:
        np.subtract(a[..., 1:, :], a[..., :-1, :], out=out[..., :-1, :])
        np.subtract(a[..., :1, :], a[..., -1:, :], out=out[..., -1:, :])
    return out


def _den_cerrado(h: int, w: int) -> np.ndarray:
    """``|Dx|^2 + |Dy|^2`` de la diferencia hacia adelante, en forma cerrada: ``4 sin^2(pi k/w) + 4 sin^2(pi l/h)`` (media-espectro de rfft2)."""
    sx = 4 * np.sin(np.pi * np.arange(w // 2 + 1) / w) ** 2
    sy = 4 * np.sin(np.pi * np.arange(h) / h) ** 2
    return (sy[:, None] + sx[None, :]).astype(np.float32)


def _empaquetar(Z: np.ndarray, h: int, w: int) -> np.ndarray:
    """Media-espectro complejo ``(h, w//2+1)`` (el de ``rfft2``) -> formato CCS de ``cv2.dft`` ``(h, w)`` float32 (para h, w cualesquiera)."""
    out = np.zeros((h, w), np.float32)
    nj = (w - 1) // 2
    if nj:
        out[:, 1:2 * nj:2] = Z.real[:, 1:nj + 1]
        out[:, 2:2 * nj + 1:2] = Z.imag[:, 1:nj + 1]
    cols = [(0, 0)] + ([(w - 1, w // 2)] if w % 2 == 0 and w > 1 else [])
    m = (h - 1) // 2
    for dst, src in cols:
        out[0, dst] = Z.real[0, src]
        if m:
            out[1:2 * m:2, dst] = Z.real[1:m + 1, src]
            out[2:2 * m + 1:2, dst] = Z.imag[1:m + 1, src]
        if h % 2 == 0 and h > 1:
            out[h - 1, dst] = Z.real[h // 2, src]
    return out


def _empaquetar_real(W: np.ndarray, h: int, w: int) -> np.ndarray:
    """Peso REAL y simétrico ``(h, w//2+1)`` -> CCS con el mismo valor en las posiciones Re e Im (multiplica un espectro CCS punto a punto)."""
    return _empaquetar(W.astype(np.float32) * np.complex64(1 + 1j), h, w)


MOTOR_FFT = "cv2"          # "cv2" (cv2.dft, formato CCS: ~4x la rfft2 de numpy, medido) o "numpy" (referencia exacta, sin OpenCV)


def espectro_x(x: np.ndarray, motor: str | None = None):
    """Transformada directa de ``x`` ``(..., h, w)`` en el formato del motor (``l0_iterar(..., Fx=)``): se calcula UNA vez por lote y sirve a
    todos los núcleos candidatos."""
    if (motor or MOTOR_FFT) == "numpy":
        return np.fft.rfft2(x, axes=(-2, -1))
    return [cv2.dft(np.ascontiguousarray(p)) for p in x.reshape(-1, *x.shape[-2:])]


def l0_iterar(x: np.ndarray, H: np.ndarray, iteraciones: int, mu: float = 0.002, lam: float = 0.01,
              capturas: tuple[int, ...] | None = None, Fx=None, motor: str | None = None, i_ini: int = 1, nsr: float | None = None):
    """Núcleo del L0 (Pan 2014, HQS) sobre ``x`` de forma ``(..., h, w)`` float32 con borde periódico; ``H`` es el espectro (rfft2) del núcleo.

    Una sola FFT directa y una inversa por iteración: por linealidad ``conj(Dx) F(gx mk) = F(dif(gx mk))``, así que el término del gradiente se
    arma en el espacio y se transforma junto con ``u``; ``Dd`` es de forma cerrada. Con ``capturas`` (iteraciones base 1) devuelve además las
    instantáneas (sin recortar). Devuelve ``l`` sin recortar. ``Fx``: salida de ``espectro_x`` (misma ``motor``) si ya se calculó.

    Arranque en caliente (H5b): con ``nsr`` el latente inicial es el Wiener ``conj(H) F(x) / (|H|^2 + nsr)`` en vez de ``x`` y el calendario
    de ``alpha``/``beta`` arranca en la iteración ``i_ini`` (las ``i_ini - 1`` primeras se omiten). Por defecto (``nsr=None``) no cambia nada."""
    h, w = x.shape[-2:]
    cv = (motor or MOTOR_FFT) != "numpy"
    HH = (H.real * H.real + H.imag * H.imag).astype(np.float32)
    Dd = _den_cerrado(h, w)
    if cv:
        Hc, HHp, Ddp = _empaquetar(H, h, w), _empaquetar_real(HH, h, w), _empaquetar_real(Dd, h, w)
        den = np.empty_like(HHp)
        x3 = x.reshape(-1, h, w)
        Fx = espectro_x(x, "cv2") if Fx is None else Fx
        HcX = [cv2.mulSpectrums(f, Hc, 0, conjB=True) for f in Fx]
        ft = np.empty((h, w), np.float32)
    else:
        HcX = np.conj(H) * (np.fft.rfft2(x, axes=(-2, -1)) if Fx is None else Fx)
    l = x.astype(np.float32, copy=True)
    if nsr is not None:
        if cv:
            den0 = HHp + np.float32(nsr)
            lp0 = l.reshape(-1, h, w)
            for j in range(len(HcX)):
                cv2.idft(HcX[j] / den0, dst=lp0[j], flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
        else:
            l = np.fft.irfft2(HcX / (HH + nsr), s=(h, w), axes=(-2, -1)).astype(np.float32, copy=False)
    alpha, beta = min(2 * mu * 2 ** (i_ini - 1), 4096), min(2 * lam * 2 ** (i_ini - 1), 4096)
    snaps = []
    gx, gy, t, v = (np.empty_like(l) for _ in range(4))
    for i in range(i_ini, max(iteraciones, max(capturas or (0,))) + 1):
        np.multiply(l, l, out=t)
        np.multiply(l, t >= lam / beta, out=v)               # u
        _dif(l, -1, gx)
        _dif(l, -2, gy)
        np.multiply(gx, gx, out=t)
        t += gy * gy
        mk = t >= mu / alpha
        gx *= mk
        gy *= mk
        v *= beta
        _dif(gx, -1, t)
        t *= alpha
        v += t
        _dif(gy, -2, t)
        t *= alpha
        v += t
        if cv:
            np.multiply(Ddp, alpha, out=den)
            den += HHp
            den += beta
            l = np.empty_like(l)
            lp, vp = l.reshape(-1, h, w), v.reshape(-1, h, w)
            for j in range(len(vp)):
                cv2.dft(vp[j], dst=ft)
                ft += HcX[j]
                ft /= den
                cv2.idft(ft, dst=lp[j], flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
        else:
            num = np.fft.rfft2(v, axes=(-2, -1))
            num += HcX
            num /= HH + (beta + alpha * Dd)
            l = np.fft.irfft2(num, s=(h, w), axes=(-2, -1)).astype(np.float32, copy=False)
        alpha, beta = min(alpha * 2, 4096), min(beta * 2, 4096)
        if capturas and i in capturas:
            snaps.append(l.copy())
        if not capturas and i == iteraciones:
            break
    return (l, snaps) if capturas else l


CAJA_TINTA = True          # H5a: deconvolucionar solo la caja de la tinta + margen; lo de fuera sale al nivel del papel (216 PRUEBA: sin pérdida, 0.65x el tiempo)
CAJA_MARGEN = 3.0          # margen de la caja, en soportes de PSF (lado mayor del núcleo)
ARRANQUE_SALTO = 0         # H5b (opt-in): iteraciones que se omiten arrancando desde el Wiener del núcleo
ARRANQUE_NSR = 0.02        # relación ruido/señal del Wiener de arranque (sobre la densidad de tinta, 0..1)


def _caja_tinta(x: np.ndarray, margen: int) -> tuple[int, int, int, int] | None:
    """Caja ``(y0, y1, x0, x1)`` de la tinta (``x > 0.5`` con >= 2 px por fila y por columna, contra las motas) más ``margen``; ``None`` si no hay."""
    m = x > 0.5
    filas, cols = np.flatnonzero(m.sum(1) >= 2), np.flatnonzero(m.sum(0) >= 2)
    if not len(filas) or not len(cols):
        return None
    h, w = x.shape
    return (max(int(filas[0]) - margen, 0), min(int(filas[-1]) + 1 + margen, h), max(int(cols[0]) - margen, 0), min(int(cols[-1]) + 1 + margen, w))


def deconvolucionar(gris: np.ndarray, kernel: np.ndarray, mu: float = 0.002, lam: float = 0.01,
                    iteraciones: int = 6, caja: bool | None = None, salto: int | None = None) -> np.ndarray:
    """L0 de texto (Pan 2014) sobre la densidad de tinta; la salida se recorta a [tinta, papel]. ``caja`` (H5a) y ``salto`` (H5b): ver las
    constantes ``CAJA_TINTA`` / ``ARRANQUE_SALTO``."""
    caja = CAJA_TINTA if caja is None else caja
    salto = ARRANQUE_SALTO if salto is None else salto
    base = _aplanar(gris)
    papel, tinta = _niveles(base)
    x = (papel - base.astype(np.float32)) / (papel - tinta)
    lienzo = None
    if caja:
        cb = _caja_tinta(x, int(round(CAJA_MARGEN * max(kernel.shape))))
        if cb is not None and (cb[1] - cb[0]) * (cb[3] - cb[2]) < 0.9 * x.size:
            lienzo = (np.full(x.shape, np.uint8(round(float(np.clip(papel, 0, 255))))), cb)
            x = x[cb[0]:cb[1], cb[2]:cb[3]]
    mg = max(kernel.shape) + 4
    # el borde se rellena hasta un tamaño de FFT rápido (factores 2, 3, 5): con tamaños "feos" la FFT cuesta ~3.5x (medido)
    ex_h, ex_w = _tam_fft(x.shape[0] + 2 * mg) - x.shape[0] - 2 * mg, _tam_fft(x.shape[1] + 2 * mg) - x.shape[1] - 2 * mg
    xp = np.pad(x, ((mg, mg + ex_h), (mg, mg + ex_w)), mode="reflect")
    h, w = xp.shape
    H = espectro_nucleo(kernel, h, w)
    arr = {"i_ini": 1 + salto, "nsr": ARRANQUE_NSR} if 0 < salto < iteraciones else {}
    l = l0_iterar(xp.astype(np.float32, copy=False), H, iteraciones, mu, lam, **arr)
    l = np.clip(l[mg:mg + x.shape[0], mg:mg + x.shape[1]], 0.0, 1.0)
    sal = np.clip(papel - l * (papel - tinta), 0, 255).round().astype(np.uint8)
    if lienzo is not None:
        out, (y0, y1, x0, x1) = lienzo
        out[y0:y1, x0:x1] = sal
        return out
    return sal


def es_borrosa(img: np.ndarray) -> tuple[bool, float, dict]:
    """Compuerta barata y sin modelos: ¿está la página desenfocada (foco o movimiento)? Devuelve (borrosa, puntaje, diag).

    ``puntaje`` = ``medios`` (fracción de tonos intermedios junto a los bordes, medida a la escala de calibración si la página es mayor: lado
    largo 1980 px; las menores se miden tal cual); borrosa si ``puntaje > MEDIOS_UMBRAL``. No modifica ``img``: quien la use deja la página nítida bit a bit
    igual cuando devuelve False. ``diag``: ``motivo`` (``borrosa``/``nitida``/``poca_luz``/``fuera_de_rango``/``sin_bordes``),
    ``medios``, ``ancho_borde`` (px calibración) y ``escala``. Costo: ~0.1 s por página de 8 MPx."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    esc = LADO_REF / max(gris.shape)
    if gris.shape[0] < 400 or gris.shape[1] < 400 or gris.size > MAX_PIXELES or not (0.4 <= esc <= 1.5):
        return False, 0.0, {"motivo": "fuera_de_rango", "escala": round(esc, 3)}
    papel, _ = _niveles(gris)
    if papel < PAPEL_MIN:
        return False, 0.0, {"motivo": "poca_luz", "escala": round(esc, 3)}
    ref = cv2.resize(gris, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA) if esc < 1 else gris   # nunca se amplía: ampliar suaviza y pareceria borroso
    m = medir_borrosidad(ref)
    if not m["medios"] == m["medios"]:
        return False, 0.0, {"motivo": "sin_bordes", "escala": round(esc, 3)}
    borrosa = m["medios"] > MEDIOS_UMBRAL
    return borrosa, m["medios"], {"motivo": "borrosa" if borrosa else "nitida", "medios": round(m["medios"], 3),
                                  "ancho_borde": round(m["ancho_borde"], 2), "escala": round(esc, 3)}


def aplicar(img: np.ndarray, diag: dict | None = None) -> tuple[np.ndarray, dict]:
    """Compuertas + estimación + deconvolución. Devuelve (imagen, info); la imagen es ``img`` misma si no se toca."""
    from .reescalado import alto_texto
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    esc = LADO_REF / max(gris.shape)
    if gris.shape[0] < 400 or gris.shape[1] < 400 or gris.size > MAX_PIXELES or not (0.4 <= esc <= 1.1):
        return img, {"tipo": "fuera_de_rango"}
    papel, tinta = _niveles(gris)
    if papel < PAPEL_MIN:
        return img, {"tipo": "poca_luz"}
    alto = alto_texto(img)
    if alto is not None and alto * esc > ALTO_LETRA_MAX:
        return img, {"tipo": "letra_fuera_de_calibracion"}
    ref = cv2.resize(gris, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA) if esc < 1 else gris   # nunca se amplía: ampliar suaviza y pareceria borroso
    medios = medir_borrosidad(ref)["medios"]
    if not medios > MEDIOS_UMBRAL:
        return img, {"tipo": "nitida", "medios": round(medios, 3) if medios == medios else None}
    kernel, info = estimar_psf(ref, esc)
    if kernel is None:
        return img, info
    out = deconvolucionar(gris, kernel)
    if img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = out
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    info["medios"] = round(medios, 3)
    return out, info
