"""Juez OCR barato para elegir la PSF (y dónde parar) de una deconvolución: opt-in, ver ``deconvolucion.deconvolver(modo="juez")``.

El juez de ``deconvolucion.Juez`` deconvuelve recortes de 512 px con TV por CADA candidato y relee 15-30 líneas. Aquí los candidatos son la
MISMA página, así que casi todo se comparte:

* la detección y las cajas de línea se hacen UNA vez (con la página cruda o con una versión aclarada con Wiener, la de más masa de texto);
* se juzga con ``K`` tramos de línea (de hasta ``ancho_seg`` px) repartidos por la página, no con la página;
* solo se deconvolucionan esas ventanas (tramo + margen de >= 3 radios de PSF: la PSF es local), todas juntas en un lote FFT;
* los recortes de TODOS los candidatos van en una sola llamada al reconocedor;
* el puntaje es la suma de confianza (largo x confianza por tramo), que fue la regla que acertó; también se devuelven por tramo el largo y
  la confianza para poder probar otras (media x caracteres, mínimo).

El solver de los candidatos es el prior L0 de ``desenfoque.deconvolucionar`` (mismo algoritmo, en lote y sobre ventanas).
"""

from __future__ import annotations

import os

import cv2
import numpy as np

K_TRAMOS = 8               # tramos de línea que lee el juez
ANCHO_SEG = 288            # ancho máximo de un tramo (px de la imagen de trabajo)
MARGEN_RADIOS = 3          # margen de la ventana, en radios de PSF (la PSF es local)
MARGEN_MAX = 48            # tope del margen (px)
ITS_JUEZ_L0 = 4            # iteraciones de L0 al puntuar (la página final usa 6)
ANCHO_MIN_LINEA = 90       # una caja más angosta no sirve de muestra
ALTO_LINEA = (10, 110)     # alto admitido de una caja de línea (px de trabajo)
SEMILLA = 7
LADO_DET = 1280            # lado largo con que se detectan las líneas del juez (0 = el de la página)
PODA_TRAMOS = 0.25         # H5c: fracción de los tramos que lee la primera ronda; 0 = sin poda (216 PRUEBA: sin pérdida en ninguna familia, ~0.5x los segundos)
PODA_UMBRAL = 0.7          # H5c: pasan a la segunda ronda los núcleos con >= este factor x el mejor puntaje parcial
PODA_MIN_NUCLEOS = 4       # H5c: con menos núcleos nuevos en la tanda no se poda


def radio_psf(kernel: np.ndarray) -> float:
    """Radio que contiene el 99 % de la masa del núcleo (px)."""
    k = np.asarray(kernel, np.float64)
    c = np.array(k.shape) // 2
    yy, xx = np.mgrid[0:k.shape[0], 0:k.shape[1]]
    r = np.hypot(yy - c[0], xx - c[1]).ravel()
    orden = np.argsort(r)
    acum = np.cumsum(k.ravel()[orden]) / max(k.sum(), 1e-12)
    return float(r[orden][min(int(np.searchsorted(acum, 0.99)), len(r) - 1)])


def espectro_k(kernel: np.ndarray, h: int, w: int) -> np.ndarray:
    from .desenfoque import espectro_nucleo
    return espectro_nucleo(kernel, h, w)


def l0_lote(x: np.ndarray, kernel: np.ndarray, iteraciones: int = ITS_JUEZ_L0, mu: float = 0.002, lam: float = 0.01,
            H: np.ndarray | None = None, capturas: tuple[int, ...] | None = None, Fx: np.ndarray | None = None):
    """Prior L0 (el de ``desenfoque.deconvolucionar``) sobre un lote ``(n, h, w)`` de densidad de tinta, con borde periódico (el margen
    de la ventana absorbe el efecto). Devuelve ``(n, h, w)`` recortado a [0, 1]. Con ``capturas`` (iteraciones, base 1) devuelve además una
    lista con la instantánea de cada una: la trayectoria entera se paga UNA vez (dónde parar). ``Fx``: ``rfft2(x)`` ya calculada (es la
    misma para todos los núcleos candidatos del mismo lote)."""
    from .desenfoque import l0_iterar
    n, h, w = x.shape
    if H is None:
        H = espectro_k(kernel, h, w)
    res = l0_iterar(x, H, iteraciones, mu, lam, capturas, Fx=Fx)
    if capturas:
        l, snaps = res
        return np.clip(l, 0.0, 1.0), [np.clip(s, 0.0, 1.0) for s in snaps]
    return np.clip(res, 0.0, 1.0)


def wiener(gris: np.ndarray, kernel: np.ndarray, nsr: float = 0.02) -> np.ndarray:
    """Deconvolución de Wiener de una página (uint8 -> uint8), barata (una FFT): solo para ACLARAR la página antes de detectar líneas."""
    from .desenfoque import _tam_fft
    r = max(kernel.shape) // 2 + 2
    h, w = gris.shape
    eh, ew = _tam_fft(h + 2 * r) - h - 2 * r, _tam_fft(w + 2 * r) - w - 2 * r
    f = np.pad(gris.astype(np.float32), ((r, r + eh), (r, r + ew)), mode="reflect")
    H = espectro_k(kernel, *f.shape)
    X = np.conj(H) * np.fft.rfft2(f) / (np.abs(H) ** 2 + nsr)
    y = np.fft.irfft2(X, s=f.shape)[r:r + h, r:r + w]
    return np.clip(y, 0, 255).astype(np.uint8)


def _alto_ancho(c: np.ndarray) -> tuple[float, float]:
    ancho = max(float(np.linalg.norm(c[0] - c[1])), float(np.linalg.norm(c[2] - c[3])))
    alto = max(float(np.linalg.norm(c[0] - c[3])), float(np.linalg.norm(c[1] - c[2])))
    return alto, ancho


def _cajas(detector, gris: np.ndarray, lado_det: int = 0) -> list[np.ndarray]:
    img = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    return [np.asarray(c, dtype=np.float32).reshape(4, 2) for c in detector.detectar(img, limite_lado=lado_det or max(gris.shape))]


def _masa(cajas: list[np.ndarray]) -> float:
    return float(sum(_alto_ancho(c)[1] for c in cajas))


class JuezOCR:
    """Puntúa núcleos candidatos sobre ``K`` tramos de línea de UNA página (ver el docstring del módulo).

    ``gris``: página en escala de trabajo (uint8, lado largo <= 1980). ``sigma0``: ancho de borde de la página (para decidir si aclarar con
    Wiener antes de detectar). ``modo_tramos``: ``"reparto"`` (tramos repartidos por la página, con tinta) o ``"bajos"`` (la mitad de
    los tramos son los de MENOR confianza de una lectura previa de la página cruda, el resto reparto)."""

    def __init__(self, detector, reconocedor, gris: np.ndarray, sigma0: float = 0.0, *, k_tramos: int = K_TRAMOS, ancho_seg: int = ANCHO_SEG,
                 modo_tramos: str = "reparto", semilla: int = SEMILLA, kernel_aclarado: np.ndarray | None = None, lado_det: int = LADO_DET):
        from ..motores.reconocimiento import recortar_caja
        self._recortar = recortar_caja
        self.reconocedor = reconocedor
        self.k_tramos, self.ancho_seg = k_tramos, ancho_seg
        base = self._aplanar(gris)
        self.base = base
        self.papel, self.tinta = self._niveles(base)
        self.x_pag = (self.papel - base.astype(np.float32)) / (self.papel - self.tinta)
        self.u8_pag = base
        # la detección y el aclarado se hacen a escala reducida (lado largo ``lado_det``): 2.4x más barato y las cajas sirven igual
        esc = min(1.0, lado_det / max(base.shape)) if lado_det else 1.0
        gd = base if esc >= 1.0 else cv2.resize(base, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
        cajas = _cajas(detector, gd)
        self.n_cajas_crudo = len(cajas)
        if sigma0 >= 1.0 or kernel_aclarado is not None:
            from .deconvolucion import k_gauss
            ks = [kernel_aclarado] if kernel_aclarado is not None else [k_gauss(max(sigma0 * esc, 0.5)), k_gauss(max(sigma0 * esc * 1.6, 0.8))]
            for k in ks:
                c2 = _cajas(detector, wiener(gd, k))
                if _masa(c2) > _masa(cajas):
                    cajas = c2
        if esc < 1.0:
            cajas = [(c / esc).astype(np.float32) for c in cajas]
        self.cajas_pagina = cajas
        self.rng = np.random.default_rng(semilla)
        self.tramos = self._elegir_tramos(cajas, modo_tramos)
        self.cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._vent: dict[int, tuple] = {}

    @staticmethod
    def _aplanar(gris):
        from .desenfoque import _aplanar
        return _aplanar(gris)

    @staticmethod
    def _niveles(base):
        from .desenfoque import _niveles
        return _niveles(base)

    # ------------------------------------------------------------------------------------------------ tramos
    def _tramo(self, c: np.ndarray) -> np.ndarray | None:
        """Caja de a lo más ``ancho_seg`` px de la caja ``c`` (el tramo con más tinta a lo largo de la línea)."""
        alto, ancho = _alto_ancho(c)
        if not (ALTO_LINEA[0] <= alto <= ALTO_LINEA[1]) or ancho < ANCHO_MIN_LINEA:
            return None
        if ancho <= self.ancho_seg:
            return c
        # perfil de tinta a lo largo de la línea: columnas del recorte rectificado
        rec = self._recortar(cv2.cvtColor(self.u8_pag, cv2.COLOR_GRAY2BGR), c)
        if rec.shape[1] < 10:
            return None
        tinta = (255.0 - rec[:, :, 0].astype(np.float32)).sum(0)
        frac = self.ancho_seg / ancho
        n = len(tinta)
        v = max(int(round(n * frac)), 1)
        csum = np.concatenate([[0.0], np.cumsum(tinta)])
        ventanas = csum[v:] - csum[:-v]
        i = int(np.argmax(ventanas))
        t0, t1 = i / n, min((i + v) / n, 1.0)
        a, b = c[0] + (c[1] - c[0]) * t0, c[0] + (c[1] - c[0]) * t1
        d, e = c[3] + (c[2] - c[3]) * t0, c[3] + (c[2] - c[3]) * t1
        return np.stack([a, b, e, d]).astype(np.float32)

    def _tinta_caja(self, c: np.ndarray) -> float:
        x0, y0 = np.floor(c.min(0)).astype(int)
        x1, y1 = np.ceil(c.max(0)).astype(int)
        v = self.x_pag[max(y0, 0):y1, max(x0, 0):x1]
        return float((v > 0.5).mean()) if v.size else 0.0

    def _elegir_tramos(self, cajas: list[np.ndarray], modo: str) -> list[np.ndarray]:
        util = [c for c in cajas if ALTO_LINEA[0] <= _alto_ancho(c)[0] <= ALTO_LINEA[1] and _alto_ancho(c)[1] >= ANCHO_MIN_LINEA
                and 0.04 <= self._tinta_caja(c) <= 0.6]
        if not util:
            return []
        util.sort(key=lambda c: float(c.mean(0)[1]))
        k = min(self.k_tramos, len(util))
        if modo == "bajos" and len(util) > k:
            pre = self._reparto(util, min(len(util), 3 * k))
            tr = [self._tramo(c) for c in pre]
            pre = [(c, t) for c, t in zip(pre, tr) if t is not None]
            confs = self._leer_crudo([t for _, t in pre])
            orden = np.argsort(confs)
            elegidas = [pre[i][1] for i in orden[:k // 2]]
            resto = [pre[i][1] for i in orden[k // 2:]]
            if resto:
                idx = self.rng.choice(len(resto), size=min(k - len(elegidas), len(resto)), replace=False)
                elegidas += [resto[i] for i in idx]
            return elegidas
        out = [self._tramo(c) for c in self._reparto(util, k)]
        return [t for t in out if t is not None]

    def _reparto(self, util: list[np.ndarray], k: int) -> list[np.ndarray]:
        """``k`` cajas repartidas de arriba abajo (una por tajada de la lista ordenada por y; dentro de la tajada, al azar con semilla)."""
        if len(util) <= k:
            return list(util)
        cortes = np.linspace(0, len(util), k + 1).astype(int)
        return [util[int(self.rng.integers(a, max(b, a + 1)))] for a, b in zip(cortes[:-1], cortes[1:])]

    def _leer_crudo(self, tramos: list[np.ndarray]) -> np.ndarray:
        bgr = cv2.cvtColor(self.u8_pag, cv2.COLOR_GRAY2BGR)
        planos = [self._recortar(bgr, t) for t in tramos]
        ls = self.reconocedor.reconocer(None, tramos, recortes=planos)
        return np.array([l.confianza if l.texto else 0.0 for l in ls])

    # ------------------------------------------------------------------------------------------------ ventanas
    def _ventanas(self, margen: int):
        """Ventanas de tamaño común centradas en cada tramo: (x0, y0, caja local) y la matriz ``(n, h, w)`` de densidad de tinta."""
        hp, wp = self.x_pag.shape
        cajas = self.tramos
        bb = [(c.min(0), c.max(0)) for c in cajas]
        from .desenfoque import _tam_fft
        hw = _tam_fft(int(max(b[1][1] - b[0][1] for b in bb)) + 2 * margen + 2)
        ww = _tam_fft(int(max(b[1][0] - b[0][0] for b in bb)) + 2 * margen + 2)
        hw, ww = min(hw, hp), min(ww, wp)
        xs, locales = [], []
        for c, (lo, hi) in zip(cajas, bb):
            cx, cy = (lo + hi) / 2
            x0 = int(np.clip(round(cx - ww / 2), 0, wp - ww))
            y0 = int(np.clip(round(cy - hw / 2), 0, hp - hw))
            xs.append(self.x_pag[y0:y0 + hw, x0:x0 + ww])
            locales.append(c - np.array([x0, y0], np.float32))
        return np.stack(xs).astype(np.float32), locales

    def _ventanas_fx(self, margen: int):
        """``_ventanas`` + la FFT directa del lote (la misma para todos los núcleos): se calcula una vez por margen y se reutiliza entre etapas."""
        if margen not in self._vent:
            from .desenfoque import espectro_x
            xw, locales = self._ventanas(margen)
            if len(self._vent) > 4:
                self._vent.clear()
            self._vent[margen] = (xw, locales, espectro_x(xw))
        return self._vent[margen]

    def _u8(self, l: np.ndarray) -> np.ndarray:
        return np.clip(self.papel - l * (self.papel - self.tinta), 0, 255).round().astype(np.uint8)

    def puntuar(self, specs: list[tuple | None], its: int = ITS_JUEZ_L0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Para cada especificación (``None`` = sin deconvolver): ``(largos, confianzas)`` por tramo. Un solo lote de reconocimiento."""
        from .deconvolucion import construir_k, nombre_spec
        return self.puntuar_nucleos({nombre_spec(s): (None if s is None else construir_k(s)) for s in specs}, its)

    def _leer_tramos(self, ks: list, xw: np.ndarray, locales: list, Fx, its: int, idx: np.ndarray | None):
        """Lee con UN lote del reconocedor los tramos ``idx`` (``None`` = todos) de cada núcleo de ``ks``; devuelve por núcleo ``(largos, confianzas)``."""
        if idx is not None:
            xw = xw[idx]
            locales = [locales[i] for i in idx]
            Fx = Fx[idx] if isinstance(Fx, np.ndarray) else [Fx[i] for i in idx]
        planos, cajas = [], []
        for k in ks:
            u8 = self._u8(xw) if k is None else self._u8(l0_lote(xw, k, its, Fx=Fx))
            for ventana, c in zip(u8, locales):
                planos.append(self._recortar(cv2.cvtColor(ventana, cv2.COLOR_GRAY2BGR), c))
                cajas.append(c)
        lineas = self.reconocedor.reconocer(None, cajas, recortes=planos)
        n = len(locales)
        out = []
        for i in range(len(ks)):
            seg = lineas[i * n:(i + 1) * n]
            out.append((np.array([len(l.texto) for l in seg], np.float32), np.array([l.confianza if l.texto else 0.0 for l in seg], np.float32)))
        return out

    def puntuar_nucleos(self, nucleos: dict[str, np.ndarray | None], its: int = ITS_JUEZ_L0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Igual que ``puntuar`` pero con núcleos ya construidos (``nombre -> kernel``; ``None`` = sin deconvolver).

        Con ``PODA_TRAMOS`` (H5c) la tanda va en dos rondas: la primera lee solo esa fracción de los tramos (repartidos) de todos los núcleos y la
        segunda el resto, solo de los núcleos con >= ``PODA_UMBRAL`` x el mejor puntaje parcial; el «sin deconvolver» siempre sigue. Los podados
        quedan con su puntaje parcial (una cota inferior: no pueden ganar)."""
        nuevos = [n for n in nucleos if n not in self.cache]
        if nuevos and self.tramos:
            ks = [nucleos[n] for n in nuevos]
            r = max([radio_psf(k) for k in ks if k is not None] or [0.0])
            margen = int(min(max(MARGEN_RADIOS * r, 8), MARGEN_MAX))
            xw, locales, Fx = self._ventanas_fx(margen)
            n = len(self.tramos)
            m = int(round(PODA_TRAMOS * n))
            if 0 < m < n and len(nuevos) >= PODA_MIN_NUCLEOS:
                idx1 = np.unique(np.linspace(0, n - 1, m).round().astype(int))
                idx2 = np.setdiff1d(np.arange(n), idx1)
                r1 = self._leer_tramos(ks, xw, locales, Fx, its, idx1)
                p1 = np.array([float((a * b).sum()) for a, b in r1])
                pasan = [i for i in range(len(ks)) if ks[i] is None or p1[i] >= PODA_UMBRAL * p1.max()]
                r2 = dict(zip(pasan, self._leer_tramos([ks[i] for i in pasan], xw, locales, Fx, its, idx2))) if pasan else {}
                self.podados = getattr(self, "podados", 0) + len(ks) - len(pasan)
                res = []
                for i in range(len(ks)):
                    if i in r2:
                        L, C = np.zeros(n, np.float32), np.zeros(n, np.float32)
                        L[idx1], C[idx1] = r1[i]
                        L[idx2], C[idx2] = r2[i]
                        res.append((L, C))
                    else:
                        res.append(r1[i])
            else:
                res = self._leer_tramos(ks, xw, locales, Fx, its, None)
            for nom, par in zip(nuevos, res):
                self.cache[nom] = par
        vacio = (np.zeros(0, np.float32), np.zeros(0, np.float32))
        return {n: self.cache.get(n, vacio) for n in nucleos}


def agregar(par: tuple[np.ndarray, np.ndarray], regla: str = "suma") -> float:
    """Puntaje de un candidato a partir de ``(largos, confianzas)``: ``suma`` (largo x confianza), ``media_car`` (confianza media x caracteres),
    ``minimo`` (confianza mínima x tramos)."""
    n, c = par
    if not len(n):
        return 0.0
    if regla == "suma":
        return float((n * c).sum())
    if regla == "media_car":
        return float(c.mean() * n.sum())
    if regla == "minimo":
        return float(c.min() * len(c))
    raise ValueError(regla)


def activo() -> bool:
    return os.environ.get("LEGERE_DESENFOQUE", "0").strip().lower() == "juez"


# ---------------------------------------------------------------------------------------------------- PSF ciega (Pan 2014 en pirámide)
def _centrar_k(kf: np.ndarray, n: int) -> np.ndarray:
    """De un núcleo con origen en (0, 0) (circular) a una ventana ``n x n`` centrada."""
    h, w = kf.shape
    r = n // 2
    ys = np.arange(-r, r + 1) % h
    xs = np.arange(-r, r + 1) % w
    return kf[np.ix_(ys, xs)]


def estimar_nucleo_ciego(d: np.ndarray, n: int = 25, niveles: int = 3, externas: int = 4, its_l0: int = 4, gamma: float = 3.0,
                         umbral: float = 0.02, mu: float = 0.016, lam: float = 0.08, k_ini: np.ndarray | None = None) -> np.ndarray:
    """Núcleo de desenfoque a partir de UN recorte de texto (``d``: densidad de tinta, float32, 0 = papel), por alternancia (Pan et al. 2014):
    latente con L0 y núcleo por mínimos cuadrados sobre gradientes en la FFT, en pirámide de ``niveles`` (el núcleo de cada nivel
    arranca del anterior, reescalado). Devuelve ``n x n`` (suma 1). No usa OCR."""
    k = np.zeros((3, 3), np.float32) if k_ini is None else k_ini
    if k_ini is None:
        k[1, 1] = 1.0
    for nivel in range(niveles):
        esc = 0.5 ** (niveles - 1 - nivel)
        nk = max(int(round(n * esc)) | 1, 3)
        b = d if esc == 1.0 else cv2.resize(d, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
        mg = nk + 2
        from .desenfoque import _tam_fft
        eh, ew = _tam_fft(b.shape[0] + 2 * mg) - b.shape[0] - 2 * mg, _tam_fft(b.shape[1] + 2 * mg) - b.shape[1] - 2 * mg
        bp = np.pad(b, ((mg, mg + eh), (mg, mg + ew)), mode="reflect").astype(np.float32)
        h, w = bp.shape
        # núcleo del nivel: el anterior reescalado
        if k.shape[0] != nk:
            k = cv2.resize(k, (nk, nk), interpolation=cv2.INTER_LINEAR)
            k = np.maximum(k, 0)
            k = k / max(k.sum(), 1e-12)
        Bx = np.fft.rfft2(np.roll(bp, -1, 1) - bp)
        By = np.fft.rfft2(np.roll(bp, -1, 0) - bp)
        for _ in range(externas):
            l = l0_lote(bp[None], k.astype(np.float32), its_l0, mu, lam)[0]
            Lx = np.fft.rfft2(np.roll(l, -1, 1) - l)
            Ly = np.fft.rfft2(np.roll(l, -1, 0) - l)
            den = np.abs(Lx) ** 2 + np.abs(Ly) ** 2
            K = (np.conj(Lx) * Bx + np.conj(Ly) * By) / (den + gamma * den.mean() + 1e-9)
            kf = np.fft.irfft2(K, s=(h, w))
            k = _centrar_k(kf, nk).astype(np.float32)
            k = np.maximum(k, 0)
            k[k < umbral * k.max()] = 0
            k = k / max(k.sum(), 1e-12)
    if k.shape[0] != n:
        k = cv2.resize(k, (n, n), interpolation=cv2.INTER_LINEAR)
        k = np.maximum(k, 0)
        k = k / max(k.sum(), 1e-12)
    return centrar_nucleo(k.astype(np.float32))


def centrar_nucleo(k: np.ndarray) -> np.ndarray:
    """Lleva el centro de masa del núcleo al centro de la ventana (interpolación bilineal): el núcleo ciego tiene el origen indeterminado y un
    núcleo corrido desplaza la página deconvuelta (las cajas ya medidas dejarían de coincidir)."""
    n = k.shape[0]
    yy, xx = np.mgrid[0:k.shape[0], 0:k.shape[1]]
    s = max(float(k.sum()), 1e-12)
    cy, cx = float((yy * k).sum() / s), float((xx * k).sum() / s)
    dy, dx = (n - 1) / 2 - cy, (k.shape[1] - 1) / 2 - cx
    if abs(dy) < 0.05 and abs(dx) < 0.05:
        return k
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    k2 = np.maximum(cv2.warpAffine(k, m, (k.shape[1], n), flags=cv2.INTER_LINEAR), 0)
    return (k2 / max(float(k2.sum()), 1e-12)).astype(np.float32)


def error_nucleo(k_est: np.ndarray, k_ver: np.ndarray, desfase: int = 5) -> tuple[float, float]:
    """(correlación normalizada máxima, distancia L1/2) entre dos núcleos probando desfases de hasta ``desfase`` px (el núcleo ciego tiene el
    origen indeterminado)."""
    n = max(k_est.shape[0], k_ver.shape[0])
    a = np.zeros((n, n), np.float64)
    b = np.zeros((n, n), np.float64)
    a[:k_est.shape[0], :k_est.shape[1]] = k_est
    b[:k_ver.shape[0], :k_ver.shape[1]] = k_ver
    mejor_c, mejor_d = -1.0, 2.0
    for dy in range(-desfase, desfase + 1):
        for dx in range(-desfase, desfase + 1):
            s = np.roll(a, (dy, dx), (0, 1))
            c = float((s * b).sum() / (np.linalg.norm(s) * np.linalg.norm(b) + 1e-12))
            mejor_c = max(mejor_c, c)
            mejor_d = min(mejor_d, float(np.abs(s - b).sum() / 2))
    return mejor_c, mejor_d


# ---------------------------------------------------------------------------------------------------- elección
GANANCIA_MIN = 1.03        # un candidato debe superar al «no deconvolver» por este factor (el de ``deconvolucion``)
ITS_PARADA = (3, 4, 6, 8, 12)


def _escalar(k: np.ndarray, f: float) -> np.ndarray:
    n = max(int(round(k.shape[0] * f)) | 1, 3)
    k2 = np.maximum(cv2.resize(k, (n, n), interpolation=cv2.INTER_LINEAR), 0)
    return (k2 / k2.sum()).astype(np.float32)


def vecinos(nombre: str, k: np.ndarray) -> dict[str, np.ndarray]:
    """Variantes del núcleo ganador (una sola ronda): más angosto y más ancho (x0.8, x1.25) y, para un núcleo de trayectoria, rotado +-8 grados."""
    out = {f"{nombre}*0.8": _escalar(k, 0.8), f"{nombre}*1.25": _escalar(k, 1.25)}
    n = k.shape[0]
    for ang in (-8, 8):
        m = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), ang, 1.0)
        kr = np.maximum(cv2.warpAffine(k, m, (n, n), flags=cv2.INTER_LINEAR), 0)
        if kr.sum() > 0:
            out[f"{nombre}r{ang:+d}"] = (kr / kr.sum()).astype(np.float32)
    return out


def elegir_psf(juez: JuezOCR, candidatos: dict[str, np.ndarray], *, regla: str = "suma", refinar: bool = True,
               ganancia_min: float = GANANCIA_MIN, its: int = ITS_JUEZ_L0) -> tuple[str | None, np.ndarray | None, dict]:
    """Etapa 1: puntúa el crudo y ``candidatos``; etapa 2 (``refinar``): una ronda de vecinos del ganador. Devuelve ``(nombre, núcleo, diag)``;
    ``None`` = no deconvolver (nadie supera al crudo por ``ganancia_min``)."""
    todos = {"crudo": None, **candidatos}
    res = juez.puntuar_nucleos(todos, its)
    punt = {n: agregar(res[n], regla) for n in todos}
    mejor, mejor_p = None, punt["crudo"] * ganancia_min
    for n in candidatos:
        if punt[n] > mejor_p:
            mejor, mejor_p = n, punt[n]
    if refinar and mejor is not None:
        vec = vecinos(mejor, candidatos[mejor])
        r2 = juez.puntuar_nucleos(vec, its)
        for n in vec:
            punt[n] = agregar(r2[n], regla)
            if punt[n] > mejor_p:
                mejor, mejor_p = n, punt[n]
        todos.update(vec)
    diag = {"puntaje_crudo": round(punt["crudo"], 1), "puntaje_mejor": round(mejor_p if mejor else punt["crudo"], 1), "candidatos": len(punt),
            "tramos": len(juez.tramos)}
    return mejor, (todos[mejor] if mejor is not None else None), diag


def elegir_parada(juez: JuezOCR, k: np.ndarray, its_candidatas: tuple[int, ...] = ITS_PARADA, regla: str = "suma") -> tuple[int, dict]:
    """Dónde parar el L0 con el núcleo ``k``: las instantáneas de UNA trayectoria (las ventanas se deconvuelven una vez hasta la última
    iteración candidata) se leen en un solo lote. Devuelve (iteraciones, puntaje por iteración)."""
    if not juez.tramos:
        return ITS_JUEZ_L0, {}
    margen = int(min(max(MARGEN_RADIOS * radio_psf(k), 8), MARGEN_MAX))
    xw, locales, Fx = juez._ventanas_fx(margen)
    _, snaps = l0_lote(xw, k, 0, capturas=tuple(its_candidatas), Fx=Fx)
    planos, cajas = [], []
    for sn in snaps:
        for v, c in zip(juez._u8(sn), locales):
            planos.append(juez._recortar(cv2.cvtColor(v, cv2.COLOR_GRAY2BGR), c))
            cajas.append(c)
    ls = juez.reconocedor.reconocer(None, cajas, recortes=planos)
    n = len(juez.tramos)
    punt = {}
    for i, it in enumerate(its_candidatas):
        seg = ls[i * n:(i + 1) * n]
        punt[it] = agregar((np.array([len(l.texto) for l in seg], np.float32), np.array([l.confianza if l.texto else 0.0 for l in seg], np.float32)), regla)
    return max(punt, key=punt.get), punt


# ---------------------------------------------------------------------------------------------------- trayectorias (sacudida)
def k_trayectoria(largo: float, ang: float, curv: float = 0.0, n: int = 25) -> np.ndarray:
    """Núcleo de una trayectoria de cámara: arco cuadrático de cuerda ``largo`` px y dirección ``ang`` (grados, como ``k_linea``) cuyo punto
    medio se aparta ``curv x largo`` de la cuerda (``curv = 0`` es la recta). Velocidad uniforme, reparto bilineal, suavizado de 0.5 px;
    centrado en su centro de masa."""
    t = np.linspace(0.0, 1.0, 240)[:, None]
    p0, p2 = np.array([-largo / 2, 0.0]), np.array([largo / 2, 0.0])
    p1 = np.array([0.0, 2 * curv * largo])          # el punto medio de la curva queda a ``curv x largo`` de la cuerda
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
    a = np.radians(ang)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = pts @ rot.T
    pts = pts - pts.mean(0) + (n - 1) / 2
    k = np.zeros((n, n), np.float64)
    for x, y in pts:
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for ix, iy, w in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)), (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= ix < n and 0 <= iy < n:
                k[iy, ix] += w
    k = cv2.GaussianBlur(k, (0, 0), 0.5)
    return (k / k.sum()).astype(np.float32)


def buscar_trayectoria(juez: JuezOCR, largo0: float, ang0: float, *, regla: str = "suma", its: int = ITS_JUEZ_L0,
                       rejilla_l: tuple[float, ...] = (0.75, 1.0, 1.3), rejilla_a: tuple[float, ...] = (-16, -8, 0, 8, 16),
                       curvaturas: tuple[float, ...] = (-0.45, -0.3, -0.15, 0.15, 0.3, 0.45)) -> tuple[tuple[float, float, float], np.ndarray, dict]:
    """Búsqueda por coordenadas de ``(largo, ángulo, curvatura)`` de una trayectoria con el juez: (1) rejilla largo x ángulo con la recta alrededor
    del estimado ciego, (2) curvatura, (3) una ronda fina. Cada etapa es UN lote de reconocimiento. Devuelve ``((L, a, c), núcleo, diag)``."""
    punt: dict[tuple, float] = {}

    def probar(params: list[tuple[float, float, float]]):
        ks = {"t_%.1f_%.1f_%.2f" % p: k_trayectoria(*p) for p in params}
        res = juez.puntuar_nucleos(ks, its)
        for p in params:
            punt[p] = agregar(res["t_%.1f_%.1f_%.2f" % p], regla)

    probar([(round(largo0 * fl, 1), round((ang0 + da) % 180, 1), 0.0) for fl in rejilla_l for da in rejilla_a])
    L, A, C = max(punt, key=punt.get)
    probar([(L, A, c) for c in curvaturas])
    L, A, C = max(punt, key=punt.get)
    probar([(round(L * fl, 1), round((A + da) % 180, 1), round(C + dc, 2)) for fl, da, dc in
            ((0.88, 0, 0), (1.12, 0, 0), (1, -4, 0), (1, 4, 0), (1, 0, -0.08), (1, 0, 0.08))])
    mejor = max(punt, key=punt.get)
    return mejor, k_trayectoria(*mejor), {"trayectorias": len(punt), "puntaje_trayectoria": round(punt[mejor], 1)}
