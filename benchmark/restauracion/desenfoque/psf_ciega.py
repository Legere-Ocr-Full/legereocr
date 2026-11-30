r"""H2: PSF ciega barata propia del texto, a partir de los BORDES de los trazos (escalones desenfocados).

Un escalón desenfocado por una PSF tiene un gradiente máximo proporcional a 1/sqrt(v + s^2), con v la varianza de la
PSF proyectada sobre la dirección del gradiente y s la escala del derivador gaussiano. Con dos escalas se despeja v por
dirección theta; v(theta) = u^T C u con C la covarianza 2x2 de la PSF. De C salen: radio/sigma (isótropa) o dirección y
largo del movimiento (anisótropa: C = (L^2/12) d d^T).

``estimar_covarianza`` -> (C, v0): C ya sin la varianza intrínseca del borde ``V0`` (calibrable con páginas limpias).
``psf_desde_covarianza`` -> kernel (gaussiano o línea) con la forma elegida por la anisotropía.
"""
from __future__ import annotations

import cv2
import numpy as np

V0 = 0.35           # varianza intrínseca del borde de un trazo nítido ya reducido (se recalibra con ``calibrar_v0``)
ANGULOS = np.arange(0, 180, 15)


def _derivada(img, s, ang):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), s)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    t = np.radians(ang)
    return gx * np.cos(t) + gy * np.sin(t)


def varianza_por_direccion(img, s1=1.0, s2=2.2, pct=97.0):
    """v(theta) en px^2 para cada ángulo de ANGULOS (dirección del gradiente medido)."""
    v = []
    for ang in ANGULOS:
        a = np.abs(_derivada(img, s1, ang))
        b = np.abs(_derivada(img, s2, ang))
        pa, pb = np.percentile(a, pct), np.percentile(b, pct)
        r = (pa / max(pb, 1e-6)) ** 2
        r = max(r, 1.0001)
        v.append((s2 ** 2 - r * s1 ** 2) / (r - 1.0))
    return np.array(v)


def estimar_covarianza(img, v0=V0):
    v = varianza_por_direccion(img)
    t = np.radians(ANGULOS)
    A = np.stack([np.cos(t) ** 2, 2 * np.sin(t) * np.cos(t), np.sin(t) ** 2], 1)      # u^T C u con C=[[a,b],[b,c]]
    a, b, c = np.linalg.lstsq(A, v, rcond=None)[0]
    C = np.array([[a, b], [b, c]]) - v0 * np.eye(2)
    return C, v


def psf_desde_covarianza(C, tam=None, ratio_motion=3.0):
    """Gaussiano si es casi isótropa; línea (movimiento) si la razón de autovalores supera ``ratio_motion``."""
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 1e-3)
    tam = tam or 41
    y, x = np.mgrid[0:tam, 0:tam].astype(np.float32) - tam // 2
    if w[1] / w[0] < ratio_motion:
        s2 = float(np.sqrt(w[0] * w[1]))
        k = np.exp(-(x * x + y * y) / (2 * s2))
        return (k / k.sum()).astype(np.float32), {"tipo": "gauss", "sigma": float(np.sqrt(s2))}
    from generar import nucleo_movimiento
    largo = float(np.sqrt(12 * w[1]))
    d = V[:, 1]
    ang = float(np.degrees(np.arctan2(-d[1], d[0])) % 180)
    return nucleo_movimiento(max(largo, 1.5), ang, tam), {"tipo": "mov", "largo": largo, "angulo": ang}


# ---------------------------------------------------------------------------------------------------------------
# Búsqueda de familia por criterio de restauración (sin PSF conocida)
# ---------------------------------------------------------------------------------------------------------------
def recortes_texto(img, n=3, lado=384):
    """Los n recortes de ``lado`` px con más borde (tinta densa), sin solaparse mucho."""
    g = cv2.Laplacian(cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0), cv2.CV_32F)
    h, w = img.shape
    paso = lado // 2
    cand = []
    for y in range(0, h - lado + 1, paso):
        for x in range(0, w - lado + 1, paso):
            cand.append((float(np.abs(g[y:y + lado, x:x + lado]).mean()), y, x))
    cand.sort(reverse=True)
    out = []
    for _, y, x in cand:
        if all(abs(y - yy) >= lado or abs(x - xx) >= lado for yy, xx in out):
            out.append((y, x))
        if len(out) == n:
            break
    return [img[y:y + lado, x:x + lado] for y, x in out]


def criterio(x, tipo="mid"):
    """Menor = mejor. x en densidad de tinta."""
    if tipo == "l1l2":
        gx, gy = np.diff(x, axis=1), np.diff(x, axis=0)
        return (np.abs(gx).sum() + np.abs(gy).sum()) / (np.sqrt((gx ** 2).sum()) + np.sqrt((gy ** 2).sum()) + 1e-9)
    mid = ((x > 0.2) & (x < 0.8)).mean()
    over = ((x < -0.15) | (x > 1.15)).mean()
    if tipo == "mid":
        return mid
    return mid + 2 * over


def candidatas(fino=False):
    from generar import nucleo_disco, nucleo_movimiento
    c = []
    for s in (0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.8, 3.2, 3.6, 4.0):
        y, x = np.mgrid[0:41, 0:41].astype(np.float32) - 20
        k = np.exp(-(x * x + y * y) / (2 * s * s))
        c.append((("gauss", s), k / k.sum()))
    for r in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        c.append((("disco", r), nucleo_disco(r, 41)))
    for L in (3, 5, 8, 11, 15, 20, 25, 30):
        for a in range(0, 180, 15):
            c.append((("mov", L, a), nucleo_movimiento(L, a, 41)))
    return c


def buscar(img, tipo="mid2", K=0.01, cands=None):
    import deconv
    papel, tinta = deconv.niveles_papel_tinta(img)
    crops = [deconv.a_tinta(c, papel, tinta) for c in recortes_texto(img)]
    res = []
    for nombre, k in (cands or candidatas()):
        q = np.mean([criterio(deconv.wiener(c, k, K), tipo) for c in crops])
        res.append((q, nombre))
    res.sort(key=lambda t: t[0])
    return res


# ---------------------------------------------------------------------------------------------------------------
# Movimiento por cepstrum del espectro de potencia medio de varios recortes
# ---------------------------------------------------------------------------------------------------------------
def espectro_medio(img, n=6, lado=256):
    crops = recortes_texto(img, n=n, lado=lado)
    ven = np.outer(np.hanning(lado), np.hanning(lado)).astype(np.float32)
    P = 0
    for c in crops:
        c = c.astype(np.float32)
        c = (c - c.mean()) * ven
        P = P + np.abs(np.fft.fft2(c)) ** 2
    return P / len(crops)


def cepstrum(img, n=6, lado=256):
    """Cepstrum 2D centrado (|IFFT(log P)|, con el DC y el fondo pasa-altas)."""
    P = espectro_medio(img, n, lado)
    lp = np.log(P + 1e-3)
    lp = lp - cv2.GaussianBlur(lp, (0, 0), 6)               # quita la tendencia de decaimiento (queda el rizado)
    c = np.real(np.fft.ifft2(lp))
    return np.fft.fftshift(c)


def movimiento_cepstrum(img, lmin=3, lmax=40, **kw):
    """(largo, ángulo, fuerza): el pico negativo más profundo del cepstrum en el anillo [lmin, lmax] px. Simétrico (0..180)."""
    c = cepstrum(img, **kw)
    h = c.shape[0]
    y, x = np.mgrid[0:h, 0:h] - h // 2
    r = np.hypot(x, y)
    m = (r >= lmin) & (r <= lmax)
    v = np.where(m, c, np.inf)
    i = np.unravel_index(np.argmin(v), v.shape)
    dy, dx = i[0] - h // 2, i[1] - h // 2
    ang = np.degrees(np.arctan2(-dy, dx)) % 180
    # fuerza relativa: profundidad del pico frente a la desviación del anillo
    fz = float((np.median(c[m]) - c[i]) / (c[m].std() + 1e-9))
    return float(np.hypot(dx, dy)), float(ang), fz


# ---------------------------------------------------------------------------------------------------------------
# Estimador completo: movimiento por cepstrum, desenfoque isótropo por caída del espectro
# ---------------------------------------------------------------------------------------------------------------
# log10 de la potencia media del espectro (recortes de 256 px, 8 recortes de máxima tinta) de las páginas LIMPIAS del
# banco de AJUSTE, en la banda 0.11-0.14 y 0.14-0.18 ciclos/px (calibración sobre texto impreso a este tamaño).
REF_B3 = 6.554
REF_B4 = 6.406
FC3 = 0.125
FZ_MOV = 5.0


def sigma_espectral(img):
    """Sigma gaussiano equivalente (px) por la caída de potencia en 0.11-0.14 ciclos/px respecto del texto limpio."""
    Pw = espectro_medio(img, 8, 256)
    n = Pw.shape[0]
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    f = np.hypot(fx, fy)
    b3 = np.log10(Pw[(f >= 0.11) & (f < 0.14)].mean())
    d = max(REF_B3 - b3, 0.0)
    return float(np.sqrt(d / 0.4343) / (2 * np.pi * FC3))


def normalizar_contraste(img):
    """Aplana luz y sombra SOLO para estimar (la potencia espectral escala con el cuadrado de la iluminación): divide por
    el fondo local (dilatación + suavizado) y lo lleva a 235, el papel con que se calibró REF_B3. Si el fondo ya es
    parejo y claro (papel >= 215, variación < 6 %) no toca nada."""
    f = img.astype(np.float32)
    bg = cv2.GaussianBlur(cv2.dilate(f, np.ones((15, 15), np.uint8)), (0, 0), 25)
    if bg.min() >= 215 and (bg.max() - bg.min()) / bg.mean() < 0.06:
        return img
    return np.clip(235.0 - (bg - f) * (235.0 / np.maximum(bg, 20.0)), 0, 255).astype(np.uint8)


def anisotropia(img, ang, a=0.08, b=0.16, w=20):
    """log10 potencia (banda a-b ciclos/px, cuña +-w) perpendicular menos paralela al ángulo: > 0 = el movimiento quita
    potencia a lo largo de ``ang``. Sin corregir el sesgo del texto limpio (|A| < 0.6 en 150 imágenes no movidas)."""
    Pw = espectro_medio(img, 8, 256)
    n = Pw.shape[0]
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    f = np.hypot(fx, fy)
    th = np.degrees(np.arctan2(-fy, fx)) % 180

    def cuna(an):
        d = np.abs(((th - an) + 90) % 180 - 90)
        return np.log10(Pw[(f >= a) & (f < b) & (d <= w)].mean())
    return float(cuna((ang + 90) % 180) - cuna(ang))


def estimar_psf(img, sigma_min=0.9, a_mov=0.68, fz_min=3.5, sesgo_largo=0.0, mult_sigma=1.0):
    """Devuelve (psf | None, info). None = página nítida (compuerta H4): sale intacta."""
    img = normalizar_contraste(img)
    largo, ang, fz = movimiento_cepstrum(img)
    sig = sigma_espectral(img)
    aniso = anisotropia(img, ang)
    info = {"sigma_esp": round(sig, 2), "mov_largo": round(largo, 1), "mov_ang": round(ang, 1), "mov_fz": round(fz, 2),
            "aniso": round(aniso, 2)}
    if fz >= fz_min and aniso >= a_mov:
        from generar import nucleo_movimiento
        info["tipo"] = "mov"
        return nucleo_movimiento(max(largo - sesgo_largo, 1.5), ang, 41), info
    if sig < sigma_min:
        info["tipo"] = "nitida"
        return None, info
    sig = sig * mult_sigma
    y, x = np.mgrid[0:41, 0:41].astype(np.float32) - 20
    k = np.exp(-(x * x + y * y) / (2 * sig * sig))
    info["tipo"] = "gauss"
    return (k / k.sum()).astype(np.float32), info


def estimar_psf_zonas(img, n=4, **kw):
    """H3: una PSF por franja horizontal (n franjas). Devuelve [(y0, y1, psf|None, info)] con las franjas solapadas 25 %."""
    h = img.shape[0]
    paso = h / n
    sol = int(paso * 0.25)
    out = []
    for i in range(n):
        y0, y1 = max(0, int(i * paso) - sol), min(h, int((i + 1) * paso) + sol)
        franja = img[y0:y1]
        if franja.shape[0] < 300:
            psf, info = None, {"tipo": "corta"}
        else:
            try:
                psf, info = estimar_psf(franja, **kw)
            except Exception:                                                 # sin recortes de texto suficientes
                psf, info = None, {"tipo": "sin_texto"}
        out.append((y0, y1, psf, info))
    return out


def paso_de_linea(img, lmin=8, lmax=200):
    """Paso (px) entre renglones: pico de la autocorrelación del perfil de tinta por filas (robusto al desenfoque).
    Devuelve (paso, fuerza) o (None, 0)."""
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
    fondo = cv2.GaussianBlur(g, (0, 0), 25)
    tinta = np.clip(fondo - g, 0, None)
    perfil = tinta.mean(axis=1)
    perfil = perfil - cv2.GaussianBlur(perfil.reshape(-1, 1), (0, 0), 40).ravel()
    n = len(perfil)
    F = np.fft.rfft(perfil, 2 * n)
    ac = np.fft.irfft(np.abs(F) ** 2)[:n]
    ac = ac / (ac[0] + 1e-9)
    hi = min(lmax, n // 2)
    if hi <= lmin + 2:
        return None, 0.0
    seg = ac[lmin:hi]
    i = int(np.argmax(seg))
    return float(lmin + i), float(seg[i])
