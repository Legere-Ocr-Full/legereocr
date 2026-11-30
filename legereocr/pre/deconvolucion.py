"""Deconvolución ciega guiada por el OCR (opt-in, ``LEGERE_DESENFOQUE=tv_jpsf|auto``).

Una foto movida o desenfocada no se arregla con un afilado: hay que invertir el desenfoque, y para eso hace falta la PSF
(el núcleo con que se emborronó). Aquí el OCR hace de juez de la PSF: entre unos candidatos (gaussianas, discos, líneas de
movimiento en 12 ángulos y un refinamiento alrededor de la mejor línea, más «no deconvolver») se queda con el que hace que
el reconocedor lea más y con más confianza en dos recortes de texto; luego resuelve TV por split-Bregman en la FFT con esa
PSF sobre la página entera. Medido en ``benchmark/restauracion/deconv_integrar/RESULTADOS-deconv-integrar-oct23.md``.

Costo: el juez original leía cada candidato con la tubería completa (≈ 90 s/pág). Aquí se detecta UNA vez por recorte y los
recortes de línea de todos los candidatos se reconocen en lote; el juez solo evalúa los candidatos que el estimador barato
(ancho de borde y orientación del gradiente) deja pasar.

Piezas puras (numpy + cv2), sin estado global. ``deconvolver(img, motores) -> (imagen, psf, diag)`` es reutilizable como
``pre=`` de la salida SVG (``pre_deconvolver``). La imagen devuelta tiene el mismo tamaño que la entrada (no mueve
coordenadas); si el juez elige «no deconvolver» o la compuerta no abre, la devuelve TAL CUAL (misma referencia).
"""

from __future__ import annotations

import os
import re
import time

import cv2
import numpy as np

W_P, W_T = 0.9, 0.1           # papel y tinta en la variable de trabajo ``w`` (margen para ver sobrepasos)
KSIZE = 25                    # lado del núcleo de los candidatos (px de la imagen de trabajo)
LADO_JUEZ = 512               # lado de los recortes de texto que lee el juez
N_RECORTES = 2
MU = 200.0                    # fidelidad de TV (min TV(x) + mu/2 |k*x - w|^2)
BETA = 4.0                    # penalización de la variable auxiliar del split-Bregman
ITS_JUEZ = 8                  # iteraciones de TV al puntuar un candidato
ITS_FINAL = 12                # iteraciones de TV sobre la página elegida
LADO_TRABAJO = 1980           # (= LADO_REF de desenfoque.py: la calibración del estimador) la página se juzga a este lado como máximo (la PSF se reescala para resolver a tamaño completo)
MAX_PIXELES = 12_000_000      # tope de la imagen a deconvolver (memoria ≈ 100 B/px); más grande se devuelve sin tocar
TIEMPO_MAX_S = 150.0          # plazo del juez: pasado, se queda con el mejor candidato visto
MAX_LINEAS_JUEZ = 30          # líneas por recorte que lee el juez (las más anchas)
SOLVER = "tv"                 # "tv" (split-Bregman, medido) o "l0" (prior L0 de ``desenfoque.deconvolucionar`` con la PSF del juez)
GANANCIA_RELECTURA = 1.0      # tras deconvolver la página entera se adopta si la lectura completa suma más confianza total que la anterior
GANANCIA_MIN = 1.03           # un candidato debe superar al «no deconvolver» por este factor de confianza total
CONTRASTE_BORDE_MIN = 0.3     # contraste local mínimo (unidades de w; el texto real da ~0.8) para contar un borde: el ruido de una hoja en blanco no es un borde
SIGMA_BORDE_MIN = 1.0         # compuerta ``auto``: sigma equivalente por ancho de borde bajo la cual la página está nítida
ANISOTROPIA_MAX = 0.35        # compuerta ``auto``: razón mínima/máxima de energía del gradiente bajo la cual hay movimiento...
SIGMA_BORDE_MOV = 0.88        # ...siempre que el borde ya no sea tan fino como el de una página nítida



# ---------------------------------------------------------------------------------------------------- configuración
def modo_deconv() -> str:
    """Modo del juez según ``LEGERE_DESENFOQUE`` (ver ``desenfoque.metodo``): ``tv_jpsf`` -> ``"1"`` (siempre prueba, tras la
    compuerta de borrosidad); ``auto`` (híbrido) -> ``"auto"`` (solo si el L0 ya corrió y la lectura quedó floja); resto -> ``"0"``."""
    from . import desenfoque
    return {"tv_jpsf": "1", "juez": "1", "juezl0": "1", "auto": "auto"}.get(desenfoque.metodo(), "0")


def _env_num(nombre: str, defecto: float) -> float:
    try:
        v = float(os.environ.get(nombre, "") or defecto)
    except ValueError:
        return defecto
    return v if 0 < v < float("inf") else defecto


def max_pixeles() -> int:
    return int(_env_num("LEGERE_DECONV_MAX_PIXELES", MAX_PIXELES))


def tiempo_max_s() -> float:
    return _env_num("LEGERE_DECONV_TIEMPO_S", TIEMPO_MAX_S)


# ---------------------------------------------------------------------------------------------------- normalización
def a_w(g: np.ndarray) -> np.ndarray:
    """Gris 0..255 -> ``w`` (papel 0.9, tinta 0.1) con percentiles propios de la página."""
    g = g.astype(np.float32)
    P = float(np.percentile(g[::3, ::3], 65))
    T = float(np.percentile(cv2.GaussianBlur(g, (0, 0), 1.0)[::2, ::2], 0.2))
    u = (g - T) / max(P - T, 4.0)
    return (W_T + (W_P - W_T) * u).astype(np.float32)


def a_u8(x: np.ndarray) -> np.ndarray:
    return np.clip((x - 0.1) / 0.8 * 255.0, 0, 255).round().astype(np.uint8)


def _gris(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------------------------------- núcleos candidatos
def _lado(n: int | None, mitad: float) -> int:
    """Lado impar del núcleo: ``n`` si se da; si no, lo que pide ``mitad`` (px del radio) con un mínimo de ``KSIZE`` y tope 61."""
    if n is not None:
        return n
    return int(min(max(KSIZE, 2 * int(np.ceil(mitad)) + 1), 61)) | 1


def k_gauss(s: float, n: int | None = None) -> np.ndarray:
    n = _lado(n, 4 * s)
    y, x = np.mgrid[-(n // 2):n // 2 + 1, -(n // 2):n // 2 + 1].astype(np.float64)
    k = np.exp(-(x * x + y * y) / (2 * max(s, 0.2) ** 2))
    return (k / k.sum()).astype(np.float32)


def k_disco(r: float, n: int | None = None) -> np.ndarray:
    n = _lado(n, r + 2)
    y, x = np.mgrid[-(n // 2):n // 2 + 1, -(n // 2):n // 2 + 1].astype(np.float64)
    k = np.clip(r + 0.5 - np.hypot(x, y), 0, 1)
    return (k / k.sum()).astype(np.float32)


def k_linea(largo: float, ang: float, n: int | None = None) -> np.ndarray:
    n = _lado(n, largo / 2 + 2)
    k = np.zeros((n, n), np.float32)
    c = n // 2
    dx, dy = np.cos(np.radians(ang)) * largo / 2, np.sin(np.radians(ang)) * largo / 2
    cv2.line(k, (int(round((c - dx) * 16)), int(round((c - dy) * 16))), (int(round((c + dx) * 16)), int(round((c + dy) * 16))),
             1.0, 1, cv2.LINE_AA, 4)
    return (k / k.sum()).astype(np.float32)


def construir_k(spec: tuple) -> np.ndarray:
    """Núcleo de una especificación ``("g", sigma)``, ``("d", radio)`` o ``("l", largo, grados)``."""
    if spec[0] == "g":
        return k_gauss(spec[1])
    if spec[0] == "d":
        return k_disco(spec[1])
    return k_linea(spec[1], spec[2])


def nombre_spec(spec: tuple | None) -> str:
    if spec is None:
        return "crudo"
    return spec[0] + "_" + "_".join(f"{v:g}" for v in spec[1:])


def candidatos_gruesos() -> list[tuple]:
    """Rejilla fija (la del juez original): gaussianas, discos y líneas de 10 px en 12 ángulos. Solo para ablaciones."""
    c: list[tuple] = [("g", v) for v in (1.2, 1.8, 2.4, 3.0)]
    c += [("d", r) for r in (2, 3, 4)]
    c += [("l", 10, a) for a in range(0, 180, 15)]
    return c


def candidatos_finos(largo: float, ang: float) -> list[tuple]:
    """Rejilla 3 x 3 alrededor de la mejor línea (sin repetirla)."""
    return [("l", L, a) for L in (largo * 0.7, largo, largo * 1.3) for a in (ang - 7, ang, ang + 7) if not (L == largo and a == ang)]


def proponer(gris_trabajo: np.ndarray, w: np.ndarray, info: dict) -> list[tuple]:
    """Candidatos que propone el estimador barato (sin OCR): PSF ciega espectral/cepstral de ``desenfoque.estimar_psf`` (sigma de
    foco; largo y ángulo del movimiento) y orientación del gradiente (ángulo de menor energía). El juez solo puntúa estos."""
    from . import desenfoque
    cands: list[tuple] = []
    try:
        _k, pi = desenfoque.estimar_psf(gris_trabajo, 1.0)
    except Exception:                                                     # noqa: BLE001  (imagen sin texto estimable)
        pi = {}
    info["estimar_psf"] = pi
    sig = float(pi.get("sigma_esp", 0.0) or 0.0)
    if sig >= 0.9:
        cands += [("g", round(sig * f, 2)) for f in (0.75, 1.0, 1.3)]
        cands += [("d", round(1.7 * sig, 2))]
    sb = sigma_borde(w)
    cands += [("g", round(sb * f, 2)) for f in (1.0, 1.5)]
    ang_g, razon = orientacion_gradiente(w)
    info.update(sigma_borde=round(sb, 2), angulo_gradiente=round(ang_g, 1), anisotropia=round(razon, 3))
    angulos: list[float] = []
    if pi.get("tipo") == "mov":
        angulos.append(float(pi["mov_ang"]))
    if razon <= 0.6:
        angulos.append(ang_g)
    largos = [6.0, 10.0, 14.0]
    if pi.get("tipo") == "mov":
        l0 = max(float(pi["mov_largo"]) - 1.6, 3.0)
        largos = [round(l0 * 0.7, 1), round(l0, 1), round(l0 * 1.4, 1)]
    vistos: set[tuple] = set()
    for a in angulos:
        for dif in (0.0, -12.0, 12.0) if len(angulos) == 1 or a is angulos[0] else (0.0,):
            for L in largos:
                clave = (round((a + dif) % 180 / 6), L)
                if clave not in vistos:
                    vistos.add(clave)
                    cands.append(("l", L, round((a + dif) % 180, 1)))
    return list(dict.fromkeys(cands))


def refinar(spec: tuple) -> list[tuple]:
    """Vecinos de la especificación ganadora (una sola ronda): largo x 0.8/1.25 y ángulo +-6 para líneas; sigma/radio x 0.8/1.25."""
    if spec[0] == "l":
        return [("l", round(spec[1] * f, 1), round((spec[2] + d) % 180, 1)) for f, d in ((0.8, 0), (1.25, 0), (1, -6), (1, 6))]
    return [(spec[0], round(spec[1] * f, 2)) for f in (0.8, 1.25)]


# ---------------------------------------------------------------------------------------------------- estimador barato
def ancho_borde(w: np.ndarray) -> float:
    """Ancho de borde medido (contraste local / gradiente máximo) en px; ~2.5 sigma para un borde gaussiano. 0.0 si no hay bordes."""
    c = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 0.6)
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3) / 8
    g = np.hypot(gx, gy)
    kk = np.ones((9, 9), np.uint8)
    cont = cv2.dilate(c, kk) - cv2.erode(c, kk)
    mx = cv2.dilate(g, np.ones((5, 5), np.uint8))
    sel = (g >= mx - 1e-6) & (cont > max(0.4 * np.percentile(cont, 99.5), CONTRASTE_BORDE_MIN)) & (g > 0.02)
    if sel.sum() < 100:
        return 0.0                                   # sin bordes (hoja en blanco, ruido): nada que medir, la compuerta no abre
    return float(np.median(cont[sel] / g[sel]))


def sigma_borde(w: np.ndarray) -> float:
    a = ancho_borde(w)
    return float(np.sqrt(max((a / 2.5) ** 2 - 0.5 ** 2, 0.3 ** 2)))


def orientacion_gradiente(w: np.ndarray) -> tuple[float, float]:
    """(ángulo en grados [0, 180) de MENOR energía del gradiente, razón mínima/máxima). Un movimiento lineal atenúa el gradiente
    a lo largo de su dirección: la razón baja y el ángulo apunta al movimiento. Gaussiana y disco dan razón alta."""
    c = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 0.8)
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)
    m = np.hypot(gx, gy)
    sel = m > np.percentile(m, 90)
    jxx, jyy, jxy = float((gx[sel] ** 2).sum()), float((gy[sel] ** 2).sum()), float((gx[sel] * gy[sel]).sum())
    tr, det = jxx + jyy, jxx * jyy - jxy * jxy
    disc = max((tr / 2) ** 2 - det, 0.0) ** 0.5
    lmax, lmin = tr / 2 + disc, max(tr / 2 - disc, 0.0)
    ang_max = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))          # dirección de MÁXIMA energía del gradiente
    return float((ang_max + 90.0) % 180.0), float(lmin / max(lmax, 1e-12))


def recortes_texto(w: np.ndarray, n: int = N_RECORTES, lado: int = LADO_JUEZ) -> list[tuple[int, int]]:
    """Esquinas (y, x) de los ``n`` recortes no solapados con más tinta."""
    h, a = w.shape
    lado = min(lado, h, a)
    pasos = []
    for y in range(0, h - lado + 1, max(lado // 2, 1)):
        for x in range(0, a - lado + 1, max(lado // 2, 1)):
            pasos.append((float(np.sum(w[y:y + lado, x:x + lado] < 0.45)), y, x))
    pasos.sort(reverse=True)
    ele: list[tuple[int, int]] = []
    for _, y, x in pasos:
        if all(abs(y - y2) >= lado or abs(x - x2) >= lado for y2, x2 in ele):
            ele.append((y, x))
        if len(ele) >= n:
            break
    return ele


# ---------------------------------------------------------------------------------------------------- solver TV (FFT)
def _rapido(n: int) -> int:
    while True:
        m = n
        for f in (2, 3, 5):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


class SolverTV:
    """TV por split-Bregman con la solución de x en la FFT (min TV(x) + mu/2 |k*x - w|^2; borde por replicación).

    Se construye UNA vez por imagen (la FFT de ``w`` y los operadores de gradiente no dependen del núcleo) y resuelve con
    varios núcleos: es lo que permite puntuar decenas de candidatos sobre el mismo recorte sin repetir trabajo."""

    def __init__(self, w: np.ndarray, soporte: int = 41, mu: float = MU, beta: float = BETA):
        self.alto, self.ancho = w.shape
        self.r = soporte // 2 + 2
        wp = np.pad(w, self.r, mode="edge")
        H, W = wp.shape
        self.Hf, self.Wf = _rapido(H), _rapido(W)
        wp = np.pad(wp, ((0, self.Hf - H), (0, self.Wf - W)), mode="edge")
        self.mu, self.beta = mu, beta
        self.wp = wp
        self.F = np.fft.rfft2(wp)
        dx = np.zeros((self.Hf, self.Wf), np.float32)
        dx[0, 0], dx[0, -1] = -1, 1
        dy = np.zeros((self.Hf, self.Wf), np.float32)
        dy[0, 0], dy[-1, 0] = -1, 1
        self.Dx, self.Dy = np.fft.rfft2(dx), np.fft.rfft2(dy)
        self.dd = beta * (np.abs(self.Dx) ** 2 + np.abs(self.Dy) ** 2)
        self.cDx, self.cDy = np.conj(self.Dx), np.conj(self.Dy)

    def resolver(self, k: np.ndarray, iters: int = ITS_FINAL) -> np.ndarray:
        n = k.shape[0]
        kk = np.zeros((self.Hf, self.Wf), np.float32)
        kk[:n, :n] = k
        kk = np.roll(kk, (-(n // 2), -(n // 2)), (0, 1))
        K = np.fft.rfft2(kk)
        den = self.mu * np.abs(K) ** 2 + self.dd + 1e-6
        numw = self.mu * np.conj(K) * self.F
        beta = self.beta
        x = self.wp
        bx = np.zeros_like(x)
        by = np.zeros_like(x)
        dxs = np.roll(x, -1, 1) - x
        dys = np.roll(x, -1, 0) - x
        umbral = 1.0 / beta
        for _ in range(iters):
            rhs = numw + beta * (self.cDx * np.fft.rfft2(dxs - bx) + self.cDy * np.fft.rfft2(dys - by))
            x = np.fft.irfft2(rhs / den, s=(self.Hf, self.Wf)).astype(np.float32)
            ux = np.roll(x, -1, 1) - x + bx
            uy = np.roll(x, -1, 0) - x + by
            mag = np.sqrt(ux * ux + uy * uy) + 1e-8                 # TV isotrópica
            f = np.maximum(mag - umbral, 0) / mag
            dxs, dys = f * ux, f * uy
            bx, by = ux - dxs, uy - dys
        r = self.r
        return np.maximum(x[r:r + self.alto, r:r + self.ancho], 1e-3).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- juez (OCR en lote)
def _cajas_recorte(detector, recorte_u8: np.ndarray) -> list[np.ndarray]:
    """Cajas de línea de un recorte (una sola detección). Las ``MAX_LINEAS_JUEZ`` más anchas."""
    cajas = detector.detectar(recorte_u8, limite_lado=max(recorte_u8.shape[:2]))
    cajas = sorted(cajas, key=lambda c: -float(np.linalg.norm(c[0] - c[1])))[:MAX_LINEAS_JUEZ]
    return [np.asarray(c, dtype=np.float32).reshape(4, 2) for c in cajas]


def _masa_cajas(cajas: list[np.ndarray]) -> float:
    return float(sum(np.linalg.norm(c[0] - c[1]) for c in cajas))


def _cajas_robustas(detector, crop_w: np.ndarray, solver: "SolverTV", sigma0: float) -> list[np.ndarray]:
    """Cajas de línea de un recorte BORROSO: el detector falla sobre texto emborronado, así que además del recorte crudo se
    detecta sobre dos versiones deconvueltas con una gaussiana de ancho de borde (``sigma0`` y 1.6 x) y se queda la detección de
    mayor masa de texto (suma de anchos). Las cajas son lo único que el juez toma de la detección; el texto lo lee de cada candidato."""
    mejores = _cajas_recorte(detector, cv2.cvtColor(a_u8(crop_w), cv2.COLOR_GRAY2BGR))
    if sigma0 < SIGMA_BORDE_MIN:                           # página nítida: el recorte crudo basta
        return mejores
    for f in (1.0, 1.6):
        x = solver.resolver(k_gauss(sigma0 * f), ITS_JUEZ)
        c = _cajas_recorte(detector, cv2.cvtColor(a_u8(x), cv2.COLOR_GRAY2BGR))
        if _masa_cajas(c) > _masa_cajas(mejores):
            mejores = c
    return mejores


def _puntuar_lote(reconocedor, recortes_por_cand: list[list[np.ndarray]], cajas: list[np.ndarray]) -> list[float]:
    """Confianza total (largo x confianza por línea) de cada candidato; TODOS los recortes de línea en una sola llamada."""
    if not cajas:
        return [0.0] * len(recortes_por_cand)
    planos: list[np.ndarray] = []
    for rs in recortes_por_cand:
        planos.extend(rs)
    lineas = reconocedor.reconocer(None, cajas * len(recortes_por_cand), recortes=planos)
    n = len(cajas)
    out = []
    for i in range(len(recortes_por_cand)):
        seg = lineas[i * n:(i + 1) * n]
        out.append(float(sum(len(l.texto) * l.confianza for l in seg if l.texto)))
    return out


class Juez:
    """Puntúa núcleos candidatos sobre los recortes de texto de una página con UNA detección por recorte."""

    def __init__(self, detector, reconocedor, w: np.ndarray, n: int = N_RECORTES, lado: int = LADO_JUEZ,
                 sigma0: float | None = None):
        self.reconocedor = reconocedor
        self.pos = recortes_texto(w, n, lado)
        lado = min(lado, *w.shape)
        self.crops = [w[y:y + lado, x:x + lado].copy() for y, x in self.pos]
        self.solvers = [SolverTV(c) for c in self.crops]
        self.cajas = []
        s0 = sigma_borde(w) if sigma0 is None else sigma0
        for c, solver in zip(self.crops, self.solvers):
            self.cajas.append(_cajas_robustas(detector, c, solver, s0))
        self.cache: dict[str, float] = {}

    def puntuar(self, specs: list[tuple | None]) -> list[float]:
        """Puntaje (confianza total en todos los recortes) de cada especificación; ``None`` = sin deconvolver."""
        nuevos = [s for s in specs if nombre_spec(s) not in self.cache]
        if nuevos:
            total = np.zeros(len(nuevos))
            for solver, crop, cajas in zip(self.solvers, self.crops, self.cajas):
                if not cajas:
                    continue
                recs = []
                for s in nuevos:
                    x = crop if s is None else solver.resolver(construir_k(s), ITS_JUEZ)
                    img = cv2.cvtColor(a_u8(x), cv2.COLOR_GRAY2BGR)
                    recs.append([_recortar(img, c) for c in cajas])
                total += np.array(_puntuar_lote(self.reconocedor, recs, cajas))
            for s, t in zip(nuevos, total):
                self.cache[nombre_spec(s)] = float(t)
        return [self.cache[nombre_spec(s)] for s in specs]


def _recortar(img: np.ndarray, caja: np.ndarray) -> np.ndarray:
    from ..motores.reconocimiento import recortar_caja
    return recortar_caja(img, caja)


# ---------------------------------------------------------------------------------------------------- compuerta barata
def compuerta(w: np.ndarray, gris: np.ndarray | None = None) -> dict:
    """Señales baratas (sin OCR) de que la página está borrosa. Abre si el ancho de borde / la anisotropía del
    gradiente (propias) lo dicen Y ``desenfoque.es_borrosa`` (tonos intermedios junto a los bordes) no ve la página nítida (si la
    declara fuera de rango o poca luz, decide la propia). Medido: la calibrada sola abre en nítidas de este banco (2/43 limpia,
    6/43 media); la propia sola no abre en ninguna de 208 nítidas."""
    sb = sigma_borde(w)
    ang, razon = orientacion_gradiente(w)
    propia = bool(sb >= SIGMA_BORDE_MIN or (razon <= ANISOTROPIA_MAX and sb >= SIGMA_BORDE_MOV))
    out = {"sigma_borde": round(sb, 3), "angulo_gradiente": round(ang, 1), "anisotropia": round(razon, 3), "propia": propia}
    cal = False
    if gris is not None:
        from . import desenfoque
        cal, puntaje, d = desenfoque.es_borrosa(gris)
        out.update(calibrada=bool(cal), medios=round(float(puntaje), 3), motivo=d.get("motivo"))
        if d.get("motivo") == "nitida":                 # la calibrada ve la página nítida: la propia no puede abrir sola
            propia = False
    out["abre"] = bool(propia)
    return out



# ---------------------------------------------------------------------------------------------------- compuerta rápida (modo juezl0)
LADO_PARCHE_GATE = 288        # parche (px a escala de calibración) de la compuerta rápida
N_PARCHES_GATE = 6


def _posiciones_parches(g: np.ndarray, lado0: int) -> list[tuple[int, int]]:
    """Esquinas ``(y0, x0)`` de los ``N_PARCHES_GATE`` parches de ``lado0`` px con más energía de bordes (medida en una miniatura 1/8)."""
    h, w = g.shape
    mini = cv2.resize(g, (max(w // 8, 1), max(h // 8, 1)), interpolation=cv2.INTER_AREA).astype(np.float32)
    e = np.hypot(cv2.Sobel(mini, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(mini, cv2.CV_32F, 0, 1, ksize=3))
    k = max(lado0 // 8, 2)
    e = cv2.boxFilter(e, -1, (k, k), normalize=True)
    out = []
    for _ in range(N_PARCHES_GATE):
        y, x = np.unravel_index(int(np.argmax(e)), e.shape)
        out.append((int(np.clip(y * 8 - lado0 // 2, 0, h - lado0)), int(np.clip(x * 8 - lado0 // 2, 0, w - lado0))))
        e[max(y - k, 0):y + k + 1, max(x - k, 0):x + k + 1] = -1.0
    return out


def calibrada_rapida(g: np.ndarray, esc_max: float = 1.5, _salida: dict | None = None, esc_min: float = 0.4) -> tuple[bool | None, float, str]:
    """``desenfoque.es_borrosa`` medida en ``N_PARCHES_GATE`` parches con bordes (a la escala de calibración) en vez de en la página
    entera: ~10x más barata (27 ms contra 290 ms en 3200x2400 px) con el mismo criterio (``medios > MEDIOS_UMBRAL``). Devuelve
    ``(borrosa, medios, motivo)``; ``borrosa`` None = no aplica (página chica o fuera de la escala calibrada): usar la compuerta completa.
    """
    from . import desenfoque as DS
    h, w = g.shape
    esc = DS.LADO_REF / max(h, w)
    lado0 = int(round(LADO_PARCHE_GATE / esc))
    if not (esc_min <= esc <= esc_max) or h < lado0 or w < lado0:
        return None, 0.0, "fuera_de_rango"
    sub = g[::4, ::4]
    if sub.dtype == np.uint8:                           # percentiles por histograma (los de numpy cuestan ~10 ms en una foto de 8 MPx)
        acum = np.cumsum(np.bincount(sub.ravel(), minlength=256))
        papel, p05 = (float(np.searchsorted(acum, q * acum[-1])) for q in (0.75, 0.005))
        if papel < DS.PAPEL_MIN:
            return False, 0.0, "poca_luz"
        rango = max(papel - p05, 6.0)
    else:
        papel, _ = DS._niveles(sub)
        if papel < DS.PAPEL_MIN:
            return False, 0.0, "poca_luz"
        rango = max(papel - float(np.percentile(sub.astype(np.float32), 0.5)), 6.0)
    medios, anchos, planos = [], [], []
    for y0, x0 in _posiciones_parches(g, lado0):
        p = g[y0:y0 + lado0, x0:x0 + lado0]
        ff = (cv2.resize(p, (LADO_PARCHE_GATE, LADO_PARCHE_GATE), interpolation=cv2.INTER_AREA) if esc < 1 else p).astype(np.float32)
        s = cv2.GaussianBlur(np.clip((papel - ff) / rango, -0.5, 1.5), (0, 0), 0.7)
        mag = np.hypot(cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
        rl = cv2.dilate(s, np.ones((7, 7), np.uint8)) - cv2.erode(s, np.ones((7, 7), np.uint8))
        ok = (mag >= 0.9 * cv2.dilate(mag, np.ones((3, 3), np.uint8))) & (mag > 0.08) & (rl > 0.5)
        if int(ok.sum()) <= 20:
            continue
        zona = cv2.dilate(ok.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        medios.append(((s > 0.2) & (s < 0.8))[zona])
        anchos.append(rl[ok] / mag[ok])
        if _salida is not None:
            planos.append(ff)
    if not medios:
        return False, 0.0, "sin_bordes"
    m = float(np.concatenate(medios).mean())
    if _salida is not None:
        wa = np.concatenate(anchos)
        _salida["w_p25"] = float(np.percentile(wa, 25))     # ancho de borde (px de calibración) que alcanzan hasta los bordes más nítidos
        _salida.update(w_p10=float(np.percentile(wa, 10)), w_p50=float(np.percentile(wa, 50)), n_bordes=int(wa.size), papel=float(papel),
                       rango=float(rango), parches=planos)
    return m > DS.MEDIOS_UMBRAL, m, "borrosa" if m > DS.MEDIOS_UMBRAL else "nitida"


ESC_MIN_GATE = 0.2            # la compuerta de dos etapas mide también fotos grandes (lado largo hasta ~9900 px): los parches se reducen a la escala de calibración
ESC_MAX_GATE = 4.0            # la compuerta de dos etapas mide también páginas chicas (lado largo >= ~500 px) sin ampliarlas; más chicas no abren
ANCHO_P25_GATE = 4.2          # ancho de borde (cuartil bajo, px de calibración) desde el cual se abre aunque el estimador de PSF no vea desenfoque: en SmartDoc-QA las 2 fotos reales que el juez mejoró (de 35 borrosas) tenían 4.6-4.7 y el estimador decía «nítida»; recibos 0-5 %
COMPUERTA_ESCALA_PREVIA = True   # modo ``juezl0``: la compuerta mira la imagen ANTES de la ampliación del preprocesado (False = comportamiento anterior, solo A/B en benchmark)
SONDA = False                 # modo ``juezl0`` (opt-in, solo A/B: medido sin ganancia neta, ver RESULTADOS-desenfoquecomp-oct24.md): antes de la página entera el juez decide sobre una SONDA (franjas de renglón con más tinta); si la sonda no mejora, se aborta sin tocar la página
SONDA_FRANJAS = 5             # franjas de la sonda (a lo más)
SONDA_ALTO = 64               # alto de cada franja en px de la escala de trabajo (un renglón de letra <= 45 px)
SONDA_AREA_MAX = 0.15         # la sonda no ocupa más de esta fracción del área de la página (si no cabe, no se sonda)
SONDA_PX_MIN = 300_000        # página más chica que esto: la sonda no ahorra nada (el camino completo ya es barato)
COMPUERTA_HIBRIDO = "psf"     # modo ``juezl0``: ``"psf"`` = ``vale_la_pena`` (dos etapas); ``"psf1"`` = la de la primera vuelta (PSF de página más lenta, solo A/B); ``"vieja"`` = rápida + completa (solo para A/B en benchmark)


def vale_la_pena(g: np.ndarray, version: int = 2, escala_previa: float = 1.0) -> tuple[bool | None, dict]:
    """Compuerta de dos etapas de ``juezl0``: «¿corregir va a cambiar esta página?», no «¿tiene tonos intermedios?».
    Etapa 1: ``calibrada_rapida`` (medios > umbral en parches con bordes). Etapa 2, solo si pasa la 1: la PSF ciega de ``desenfoque.estimar_psf``
    (versión ``rapido``); la página merece el juez si el estimador ve un desenfoque (``gauss``/``mov``). Medido (``benchmark/restauracion/desenfoque``):
    los recibos, formularios y el corpus real que disparaban la compuerta vieja y que el pipeline dejó intactos salen ``nitida`` de la etapa 2.
    Devuelve ``(abre, info)``; ``abre`` None = no aplica (fuera de rango de escala): usar la compuerta completa."""
    from . import desenfoque as DS
    if escala_previa > 1.0:
        # H1: el preprocesado ya amplió la letra pequeña por interpolación y una imagen ampliada tiene bordes suaves por construcción;
        # la compuerta decide sobre la imagen REDUCIDA por ese factor (la de antes de ampliar)
        g = cv2.resize(g, None, fx=1.0 / escala_previa, fy=1.0 / escala_previa, interpolation=cv2.INTER_AREA)
    extra: dict = {}
    borrosa, med, motivo = calibrada_rapida(g, ESC_MAX_GATE, extra, ESC_MIN_GATE if version >= 2 else 0.4)
    info = {"medios": round(med, 3), "motivo": motivo, "etapa": 1}
    esc = DS.LADO_REF / max(g.shape)
    if borrosa is None:
        if esc > ESC_MAX_GATE:                  # lado largo < ~500 px: no hay píxeles que deconvolver (miniaturas), no se paga el juez
            info["motivo"] = "muy_chica"
            return False, info
        return None, info
    if not borrosa:
        return False, info
    ref = cv2.resize(g, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA) if esc < 1 else g
    try:
        _, p = DS.estimar_psf(ref, esc, rapido=True if version >= 2 else "v1")
    except Exception:                                                        # noqa: BLE001  (imagen degenerada: sin evidencia no se abre)
        p = {}
    info.update(etapa=2, psf=p.get("tipo"), sigma=p.get("sigma_esp"), largo=p.get("mov_largo"), w_p25=round(extra.get("w_p25", 0.0), 2))
    ok = p.get("tipo") in ("gauss", "mov") or extra.get("w_p25", 0.0) >= ANCHO_P25_GATE
    if not ok:
        info["motivo"] = "psf_nitida"
    return ok, info


# ---------------------------------------------------------------------------------------------------- API
def _escalar_k(k: np.ndarray, f: float) -> np.ndarray:
    """Núcleo hallado a escala de trabajo -> escala de la imagen completa (``f`` = trabajo/completa < 1)."""
    if f >= 0.999:
        return k
    n = int(round(k.shape[0] / f)) | 1
    n = min(n, 61)
    k2 = cv2.resize(k, (n, n), interpolation=cv2.INTER_LINEAR)
    k2 = np.maximum(k2, 0)
    return (k2 / k2.sum()).astype(np.float32)


def elegir_psf(juez: Juez, candidatos: list[tuple], t0: float, plazo: float, diag: dict) -> tuple | None:
    """Etapa 1: puntúa ``candidatos`` + «no deconvolver»; etapa 2: una ronda de vecinos del ganador. Devuelve la especificación
    ganadora o ``None`` (no deconvolver). Un candidato debe superar al crudo por ``GANANCIA_MIN``."""
    puntos = juez.puntuar([None] + candidatos)
    base = puntos[0]
    mejor, mejor_p = None, base * GANANCIA_MIN
    for s, v in zip(candidatos, puntos[1:]):
        if v > mejor_p:
            mejor, mejor_p = s, v
    if mejor is not None and time.perf_counter() - t0 < plazo:
        for s, v in zip(*(lambda vec: (vec, juez.puntuar(vec)))(refinar(mejor))):
            if v > mejor_p:
                mejor, mejor_p = s, v
    diag.update(puntaje_crudo=round(base, 1), puntaje_mejor=round(mejor_p, 1) if mejor else round(base, 1),
                candidatos=len(juez.cache))
    return mejor


def franjas_sonda(wt: np.ndarray, n: int = SONDA_FRANJAS) -> list[int]:
    """Filas iniciales (escala de trabajo) de las ``SONDA_FRANJAS`` franjas de ``SONDA_ALTO`` filas con MÁS tinta, sin solaparse y
    ordenadas de arriba abajo. Perfil de tinta por fila suavizado con una ventana del alto de la franja."""
    h = wt.shape[0]
    alto = min(SONDA_ALTO, h)
    tinta = (wt < 0.5).sum(axis=1).astype(np.float32)
    ac = np.concatenate([[0.0], np.cumsum(tinta)])
    suma = ac[alto:] - ac[:-alto]                       # tinta de la franja que empieza en cada fila
    cand = suma.copy()
    elegidas: list[int] = []
    for _ in range(n):
        y = int(np.argmax(cand))
        if cand[y] <= 0:
            break
        elegidas.append(y)
        cand[max(0, y - alto + 1):y + alto] = -1.0       # las que se solaparían con la elegida
    return sorted(elegidas)


def _sondear(g: np.ndarray, gt: np.ndarray, wt: np.ndarray, detector, reconocedor, diag: dict, t0: float) -> bool:
    """Sonda barata del modo ``juezl0``: el juez decide sobre las franjas con más tinta apiladas (``SONDA_AREA_MAX`` del área como
    máximo). ``True`` = la sonda NO mejora (conclusivo: ``_deconvolver_juez`` llegaría a ``sin_mejora``) y se aborta sin tocar la
    página; ``False`` = sigue (la sonda mejora, o no pudo decidir: pocos renglones). Nunca decide a favor, solo ahorra el falso disparo."""
    h, w = gt.shape[:2]
    if h * w < SONDA_PX_MIN:
        return False
    alto = min(SONDA_ALTO, h)
    n = min(SONDA_FRANJAS, int(SONDA_AREA_MAX * h / alto))
    ys = franjas_sonda(wt, n) if n >= 3 else []
    if len(ys) < 3:
        diag["sonda"] = {"veredicto": "no_aplica", "franjas": len(ys)}
        return False
    papel = int(np.median(gt))
    hueco = np.full((12, w), papel, np.uint8)
    huecow = np.full((12, w), float(np.median(wt)), np.float32)
    gs = np.vstack([p for y in ys for p in (gt[y:y + alto], hueco)])
    ws = np.vstack([p for y in ys for p in (wt[y:y + alto], huecow)])
    ds: dict = {}
    _, _, ds = _deconvolver_juez(gs, gs, 1.0, gs, ws, detector, reconocedor, ds, time.perf_counter(), base_l0=True, solo_decidir=True)
    abortar = ds.get("omitida") == "sin_mejora"
    diag["sonda"] = {"veredicto": "aborta" if abortar else ("inconcluso" if ds.get("omitida") else "sigue"), "franjas": len(ys),
                     "area": round(len(ys) * alto / h, 3), "ms": round((time.perf_counter() - t0) * 1000)}
    return abortar


def deconvolver(img: np.ndarray, motores=None, *, modo: str = "1", escala_previa: float = 1.0) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Deconvuelve ``img`` (uint8 gris o BGR) con la PSF que elige el OCR. Devuelve ``(imagen, psf, diag)``.

    ``motores``: ``(detector, reconocedor)`` ya creados (``Legere._asegurar_motores()[:2]``); ``None`` crea los de un ``Legere()``
    por defecto. ``modo``: ``"1"``/``"auto"`` solo si la compuerta barata abre (página nítida: sale TAL CUAL, ~0.4 s);
    ``"forzar"`` salta la compuerta (medición). Si no hay mejora la imagen vuelve
    TAL CUAL (misma referencia) y ``psf`` es ``None``. ``diag`` trae lo medido (tiempos, candidato, motivos de omisión).
    ``escala_previa``: factor con que el preprocesado amplió la letra pequeña (``Transformacion.escala``); en el modo ``juezl0`` la
    compuerta decide sobre la imagen reducida por ese factor (``COMPUERTA_ESCALA_PREVIA``), la deconvolución sigue sobre ``img``."""
    t0 = time.perf_counter()
    diag: dict = {"deconv": False}
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] not in (3, 4)) or img.dtype != np.uint8 or img.shape[0] < 64 or img.shape[1] < 64:
        diag["omitida"] = "entrada"
        return img, None, diag
    if img.shape[0] * img.shape[1] > max_pixeles():
        diag["omitida"] = "tamano"
        return img, None, diag
    g = _gris(img)
    f = min(1.0, LADO_TRABAJO / max(g.shape))
    gt = g if f >= 1.0 else cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    from . import desenfoque as _desenf
    hibrido = _desenf.metodo() == "juezl0"
    decidida = False
    if modo != "forzar" and hibrido and COMPUERTA_HIBRIDO in ("psf", "psf1"):
        ep = escala_previa if COMPUERTA_ESCALA_PREVIA else 1.0
        abre, info = vale_la_pena(g, 2 if COMPUERTA_HIBRIDO == "psf" else 1, escala_previa=ep)
        if ep > 1.0:
            info["escala_previa"] = round(float(ep), 3)
        if abre is False:
            diag.update(omitida="compuerta", compuerta={"abre": False, "calibrada": False, "rapida": info.get("etapa") == 1, **info})
            diag["ms"] = round((time.perf_counter() - t0) * 1000)
            return img, None, diag
        if abre is True:
            diag["compuerta"] = {"abre": True, **info}
            decidida = True
    elif modo != "forzar" and hibrido:
        # compuerta vieja del híbrido: en páginas de tamaño calibrado la rápida (en parches); en las chicas, la completa de abajo
        borrosa, med, motivo = calibrada_rapida(g)
        diag["calibrada_en_rango"] = borrosa is True
        if borrosa is False:
            diag.update(omitida="compuerta", compuerta={"abre": False, "calibrada": False, "medios": round(med, 3), "motivo": motivo, "rapida": True})
            diag["ms"] = round((time.perf_counter() - t0) * 1000)
            return img, None, diag
    wt = a_w(gt)
    if modo != "forzar" and not decidida:
        c = compuerta(wt, gt)
        diag["compuerta"] = c
        if not c["abre"] and c.get("calibrada") and hibrido:                  # híbrido: abre también la calibrada (la del L0)
            c["abre"] = True
        if not c["abre"]:
            diag["omitida"] = "compuerta"
            diag["ms"] = round((time.perf_counter() - t0) * 1000)
            return img, None, diag
    if motores is None:
        motores = _motores_por_defecto()
    detector, reconocedor = motores[0], motores[1]
    plazo = tiempo_max_s()
    from . import desenfoque as _desenf
    if _desenf.metodo() == "juez":
        return _deconvolver_juez(img, g, f, gt, wt, detector, reconocedor, diag, t0)
    if _desenf.metodo() == "juezl0":
        if SONDA and _sondear(g, gt, wt, detector, reconocedor, diag, t0):
            diag.update(omitida="sin_mejora", psf="crudo", ms=round((time.perf_counter() - t0) * 1000))
            return img, None, diag
        return _deconvolver_juez(img, g, f, gt, wt, detector, reconocedor, diag, t0, base_l0=True)
    juez = Juez(detector, reconocedor, wt, sigma0=sigma_borde(wt))
    diag["ms_prep_juez"] = round((time.perf_counter() - t0) * 1000)
    spec = elegir_psf(juez, proponer(gt, wt, diag), t0, plazo, diag)
    diag["ms_juez"] = round((time.perf_counter() - t0) * 1000)
    diag["psf"] = nombre_spec(spec)
    if spec is None or time.perf_counter() - t0 > plazo * 1.5:
        diag["omitida"] = "sin_mejora" if spec is None else "tiempo"
        diag["ms"] = round((time.perf_counter() - t0) * 1000)
        return img, None, diag
    k = _escalar_k(construir_k(spec), f)
    if SOLVER == "l0":
        from . import desenfoque
        sal = desenfoque.deconvolucionar(g, k)
    else:
        sal = a_u8(SolverTV(a_w(g), soporte=k.shape[0]).resolver(k, ITS_FINAL))
    if img.ndim == 3:
        sal = cv2.cvtColor(sal, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            sal = np.dstack([sal, img[:, :, 3]])
    diag.update(deconv=True, ms=round((time.perf_counter() - t0) * 1000))
    return sal, k, diag


ANISOTROPIA_BLIND = -1.0      # modo ``juez``: con razón de anisotropía del gradiente <= esto se añaden núcleos ciegos (trayectoria libre)
TRAYECTORIA_JUEZ = True       # modo ``juez``: con gradiente anisótropo se busca además una trayectoria (largo, ángulo, curvatura) con el juez
ANISOTROPIA_TRAYECTORIA = 0.6
ITS_FINAL_JUEZ = 8            # iteraciones del L0 final en modo ``juez`` (8 vence a 6 en las 5 familias: benchmark/restauracion/juezocr)
ITS_JUEZ = 4                  # iteraciones de L0 al puntuar candidatos
K_TRAMOS_JUEZ = 8
ANCHO_SEG_JUEZ = 288
MIN_TRAMOS_HIBRIDO = 3        # modo ``juezl0``: con menos tramos de línea el juez está ciego y la página sale intacta (limitación: una foto tan borrosa que el detector no halla renglones tampoco se trata)
VETO_HIBRIDO = 0.9            # modo ``juezl0``: se vuelve al crudo si el elegido puntúa (a ``ITS_FINAL_JUEZ``) menos de este factor x el crudo (plano entre 0.8 y 0.95)
MARGEN_HIBRIDO = 1.0          # modo ``juezl0``: el ganador del juez debe superar al L0 por este factor (medido: 1.0 mejor que 1.1)
SOLO_TEXTO = True             # modo ``juezl0``: la deconvolución se compone SOLO dentro de las cajas de renglón (dilatadas); fuera queda la imagen original (sin ringing en bloques sólidos, fotos, logos). False = página entera (solo A/B)
SOLO_TEXTO_DILATA = 0.5       # dilatación de las cajas, en alturas de letra (mediana de las cajas)
SOLO_TEXTO_MODO = "solidos"   # "solidos": la página entera menos los bloques sólidos oscuros (inscrito >= SOLIDO_RADIO alturas de letra); "cajas": solo dentro de las cajas de renglón (el detector pierde renglones en páginas muy borrosas: medido)
SOLIDO_NEGRO = 0.22           # gris < este factor x el papel (percentil 90) = negro de bloque sólido (tachón de anonimización)
SOLIDO_SAT = 0.5              # saturación HSV desde la cual un píxel cuenta como color de bloque sólido (sello, cabecera, recuadro rojo)
SOLIDO_RADIO = 0.3            # radio inscrito mínimo de un bloque sólido, en alturas de letra (un trazo de letra mide ~0.15; un tachón de un renglón, 0.5)
SOLO_TEXTO_SUAVE = 2.5        # sigma (px de la escala de trabajo) de la transición entre deconvuelto y original
SALIDA_ZONAS = True           # séptima vuelta (H4): a la imagen de SALIDA la deconvolución entra solo dentro de las cajas de renglón que lee el OCR (dilatadas); fuera va la imagen sin deconvolver (sin ringing en rellenos, marcas de agua, sellos). El OCR sigue leyendo la deconvuelta completa (``api``, etapa 8a2)
SALIDA_ZONAS_RAMPA = 0.25     # ancho de la transición en el borde de la zona, en alturas de renglón
SALIDA_ZONAS_TONO = True      # octava vuelta (H1): dentro de la zona el papel toma el tono local de la imagen sin deconvolver (D' = D - fondo(D) + fondo(A), fondo medido solo en papel)
SALIDA_ZONAS_GRANO = 1.4      # octava vuelta (H2): ganancia del grano del papel de A (paso alto) que se suma dentro de la zona, ponderado por «es papel»; 0 = sin grano
SALIDA_ZONAS_BORDES = True    # novena vuelta (H1): dentro de la zona la salida es A + w (D - A), con w = smoothstep del gradiente de A (suavizada): el interior plano de un relleno (sello, bloque solido) toma A y los trazos y bordes toman D. False = como la octava
SALIDA_ZONAS_BORDES_T1 = 12.0  # novena vuelta: gradiente de A (Sobel de A suavizada) donde w empieza a subir, en multiplos del gradiente mediano de la zona (el del grano del papel)
SALIDA_ZONAS_BORDES_T2 = 18.0  # novena vuelta: gradiente donde w llega a 1, en multiplos del mediano
SALIDA_ZONAS_BORDES_SIGMA = 1.0  # novena vuelta: sigma (px) con que se suaviza A antes del Sobel
SALIDA_ZONAS_BORDES_TRAZOS = 0.4  # novena vuelta: > 0 suma a w los trazos finos de A: profundidad (cierre con un elipse de esta fraccion de la altura de letra menos A, luego sigma 1) entre TH1 y TH2 niveles; un relleno ancho no es trazo fino; 0 = solo el gradiente
SALIDA_ZONAS_BORDES_TH1 = 10.0  # novena vuelta: profundidad (niveles de gris) donde un trazo fino empieza a pesar
SALIDA_ZONAS_BORDES_TH2 = 30.0  # novena vuelta: profundidad donde su peso llega a 1
SALIDA_ZONAS_BORDES_DILATA = 1.0 / 6.0  # novena vuelta: w se dilata esta fraccion de la altura de letra, para cubrir el interior de los trazos
SALIDA_ZONAS_TAM = True        # décima vuelta (H1): el peso se decide por TAMAÑO de la mancha de tinta de A (``peso_tamano``), no por gradiente (``peso_bordes``); True sustituye a la novena
SALIDA_ZONAS_TAM_ESC = 0.25    # décima vuelta: resolución a la que se mide la tinta y su distancia al borde
SALIDA_ZONAS_TAM_LARGO = 1.5   # décima vuelta: radio mínimo de «interior de relleno» en largos de PSF
SALIDA_ZONAS_TAM_ALTO = 0.5    # décima vuelta: ... y en alturas de letra (el mayor de los dos)
SALIDA_ZONAS_TAM_RAMPA = 0.15  # décima vuelta: sigma de la rampa de w, en alturas de letra
SALIDA_ZONAS_TAM_PAPEL = 6.0   # décima vuelta: ventana (alturas) del papel local (máximo morfológico)
SALIDA_ZONAS_TAM_UMBRAL = 25.0  # décima vuelta: niveles de gris por debajo del papel para contar como tinta (mínimo; también 0.2 x papel)
SALIDA_ZONAS_TAM_FRANJA = 4.0   # décima vuelta (H2): rellenos claros y delgados = planos y largos >= esta cantidad de alturas de letra (franjas de tabla); 0 = apagado
SALIDA_ZONAS_TAM_FRANJA_PAPEL = 8.0   # décima vuelta: niveles por debajo del papel para contar como relleno
SALIDA_ZONAS_TAM_FRANJA_GRAD = 4.0    # décima vuelta: gradiente máximo de un plano, en múltiplos del gradiente mediano del papel
SALIDA_ZONAS_SIGMA_GRANO = 1.5  # sigma (px) del paso bajo que separa el grano (paso alto de A) del contenido
SALIDA_TEMPRANA = True        # modo ``juezl0``: sin tramos de línea el juez sale antes de armar candidatos (mismo resultado, más barato)
PARADA_JUEZ = False           # modo ``juez``: elegir también las iteraciones de L0 con el juez (``juez_ocr.elegir_parada``)


def mascara_texto(forma: tuple, cajas: list[np.ndarray], f: float, rampa: float | None = None) -> np.ndarray | None:
    """Máscara suave float32 [0, 1] de las cajas de renglón (``cajas`` a la escala de trabajo ``f``) dilatadas, del tamaño ``forma[:2]``.
    Se arma a escala de trabajo y se amplía: un bloque sólido, una foto o un logo quedan fuera (sin ringing). ``rampa`` (alturas de renglón): ancho de
    la transición en el borde (por defecto ``SOLO_TEXTO_SUAVE`` px)."""
    hg, wg = forma[:2]
    h, w = max(int(round(hg * f)), 1), max(int(round(wg * f)), 1)
    m = np.zeros((h, w), np.uint8)
    alturas = []
    for c in cajas:
        c = np.asarray(c, np.float32).reshape(4, 2)
        cv2.fillPoly(m, [np.round(c).astype(np.int32)], 255)
        alturas.append(min(float(np.linalg.norm(c[0] - c[3])), float(np.linalg.norm(c[1] - c[2]))))
    if not alturas:
        return None
    r = max(int(round(SOLO_TEXTO_DILATA * float(np.median(alturas)))), 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    sigma = SOLO_TEXTO_SUAVE if rampa is None else max(rampa * float(np.median(alturas)) / 2.0, 0.5)
    mf = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sigma)
    if mf.shape != (hg, wg):
        mf = cv2.resize(mf, (wg, hg), interpolation=cv2.INTER_LINEAR)
    return mf


def mascara_sin_solidos(img: np.ndarray, cajas: list[np.ndarray], forma: tuple, escala: tuple | None = None) -> np.ndarray | None:
    """Máscara suave float32 [0, 1] del tamaño ``forma[:2]``: 1 en la página, 0 sobre los bloques sólidos (tachones negros, sellos rellenos, cabeceras
    saturadas, logos, agujeros) más un margen de ``SOLO_TEXTO_DILATA`` alturas. Se mide sobre la imagen ORIGINAL ``img`` (el aplanado de iluminación
    borra los bloques grandes: los vuelve «papel»). Sólido = muy oscuro (< ``SOLIDO_NEGRO`` x el papel, percentil 90) o saturado (HSV > ``SOLIDO_SAT``)
    con radio inscrito >= ``SOLIDO_RADIO`` alturas de letra (la mediana de ``cajas``, a la escala de trabajo ``escala`` = (alto, ancho)): los trazos
    de letra no llegan, una sombra sobre el papel tampoco (ni oscura ni saturada).
    Devuelve ``None`` si no hay cajas (sin escala de letra) o no hay bloques (nada que excluir)."""
    alturas = []
    for c in cajas:
        c = np.asarray(c, np.float32).reshape(4, 2)
        alturas.append(min(float(np.linalg.norm(c[0] - c[3])), float(np.linalg.norm(c[1] - c[2]))))
    if not alturas:
        return None
    hg, wg = forma[:2]
    ht, wt_ = escala if escala else (hg, wg)
    chico = cv2.resize(img, (wt_, ht), interpolation=cv2.INTER_AREA) if img.shape[:2] != (ht, wt_) else img
    if chico.ndim == 3 and chico.shape[2] == 4:
        chico = chico[:, :, :3]
    gris = chico if chico.ndim == 2 else cv2.cvtColor(chico, cv2.COLOR_BGR2GRAY)
    papel = float(np.percentile(gris, 90))
    oscuro = gris < SOLIDO_NEGRO * papel
    if chico.ndim == 3:
        hsv = cv2.cvtColor(chico, cv2.COLOR_BGR2HSV)
        oscuro |= (hsv[:, :, 1] > SOLIDO_SAT * 255) & (hsv[:, :, 2] > 40)
    h = float(np.median(alturas))
    rmin = max(SOLIDO_RADIO * h, 3.0)
    dist = cv2.distanceTransform(oscuro.astype(np.uint8), cv2.DIST_L2, 3)
    nucleo = (dist >= rmin).astype(np.uint8)
    if not nucleo.any():
        return None
    r = int(round(rmin + SOLO_TEXTO_DILATA * h))
    solido = cv2.dilate(nucleo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    mf = 1.0 - cv2.GaussianBlur(solido.astype(np.float32), (0, 0), SOLO_TEXTO_SUAVE)
    if mf.shape != (hg, wg):
        mf = cv2.resize(mf, (wg, hg), interpolation=cv2.INTER_LINEAR)
    return mf


def candidatos_juez(gt: np.ndarray, wt: np.ndarray, diag: dict) -> dict[str, np.ndarray]:
    """Candidatos del modo ``juez`` (núcleos a escala de trabajo): el de ``desenfoque.estimar_psf`` (el de ``LEGERE_DESENFOQUE=l0``), los de
    ``proponer`` y, si el gradiente es anisótropo, los de ``juez_ocr.estimar_nucleo_ciego`` sobre dos recortes de texto."""
    from . import desenfoque, juez_ocr
    cands: dict[str, np.ndarray] = {}
    try:
        k0, _ = desenfoque.estimar_psf(gt, 1.0)
    except Exception:                                                     # noqa: BLE001
        k0 = None
    if k0 is not None:
        cands["l0"] = k0
    for sp in proponer(gt, wt, diag):
        cands.setdefault(nombre_spec(sp), construir_k(sp))
    if diag.get("anisotropia", 1.0) <= ANISOTROPIA_BLIND:
        d = np.clip(1.0 - (wt - 0.1) / 0.8, 0, 1).astype(np.float32)
        for i, (y, x) in enumerate(recortes_texto(wt, 2, 256)):
            for c, kw in (("A", dict(gamma=3.0, mu=0.016, lam=0.08)), ("B", dict(gamma=10.0, mu=0.03, lam=0.15))):
                cands[f"b{i}{c}"] = juez_ocr.estimar_nucleo_ciego(d[y:y + 256, x:x + 256], **kw)
    return cands


GUARDA_SUELTOS = "bcdn"      # modo ``juezl0``: guarda de renglones nuevos sueltos tras releer la imagen deconvuelta (letras: a = exigir que no tenga par en la base, b = <= 2 caracteres o símbolos repetidos, c = confianza baja, d = sin par y caja demasiado ancha para su texto, n = no tocar renglones con dígitos). Medido: "abc" (la propuesta inicial) no atrapa las dos «A» de WR 548 (una tiene par en la base, la otra confianza 0.87); "bcdn" sí y no borra nada verdadero. "" = apagada (solo A/B)
SUELTO_IOU = 0.3              # un renglón tiene «par en la base» si alguna caja de la base lo cubre con IoU >= esto...
SUELTO_COBERTURA = 0.5        # ... o si cubre >= esta fracción de SU área
SUELTO_CARACTERES = 2         # renglón «suelto»: a lo más este número de caracteres (sin espacios)...
SUELTO_CONFIANZA = 0.80       # ... y confianza menor que esta
SUELTO_ANCHO = 1.8            # variante (d): caja más ancha que esto x alto x n caracteres


def cajas_ejes(cajas, f: float) -> list[tuple[float, float, float, float]]:
    """Cajas (polígonos 4x2 a la escala de trabajo ``f``) como rectángulos (x0, y0, x1, y1) en px de la imagen completa."""
    sal = []
    for c in cajas:
        c = np.asarray(c, np.float32).reshape(-1, 2) / max(f, 1e-9)
        sal.append((float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())))
    return sal


def tiene_par_en_base(caja, cajas_base) -> bool:
    """¿Alguna caja de la base solapa ``caja`` (x0, y0, x1, y1) con IoU >= ``SUELTO_IOU`` o la cubre >= ``SUELTO_COBERTURA`` de su área?"""
    x0, y0, x1, y1 = (float(v) for v in caja)
    area = max(x1 - x0, 0.0) * max(y1 - y0, 0.0)
    if area <= 0:
        return False
    for bx0, by0, bx1, by1 in cajas_base:
        iw, ih = min(x1, bx1) - max(x0, bx0), min(y1, by1) - max(y0, by0)
        if iw <= 0 or ih <= 0:
            continue
        inter = iw * ih
        union = area + (bx1 - bx0) * (by1 - by0) - inter
        if inter / area >= SUELTO_COBERTURA or inter / max(union, 1e-9) >= SUELTO_IOU:
            return True
    return False


def es_texto_suelto(texto: str) -> bool:
    """Criterio (b): a lo más ``SUELTO_CARACTERES`` caracteres sin espacios, o solo símbolos (ni letras ni dígitos) repetidos."""
    t = "".join(texto.split())
    if len(t) <= SUELTO_CARACTERES:
        return True
    return not any(ch.isalnum() for ch in t) and len(set(t)) <= 2


def caja_ancha_para_su_texto(linea) -> bool:
    """Criterio (d): la caja es mucho más ancha que lo que cabe en sus caracteres (``SUELTO_ANCHO`` x alto x n). Una letra suelta leída sobre un
    bloque ancho (logo, marca de agua) es ringing; una letra de verdad tiene la caja ajustada a ella."""
    x0, y0, x1, y1 = (float(v) for v in linea.caja)
    n = max(len("".join(linea.texto.split())), 1)
    return (x1 - x0) > SUELTO_ANCHO * max(y1 - y0, 1.0) * n


def renglon_suelto(linea, cajas_base, modo: str | None = None) -> bool:
    """Guarda H2: un renglón que la deconvolución hizo aparecer (sin par en la base), de una letra o símbolos repetidos y de confianza baja
    es ringing, no texto. ``modo`` (por defecto ``GUARDA_SUELTOS``): letras ``a`` (exigir que no tenga par en la base), ``b`` (<= 2 caracteres o
    símbolos repetidos), ``c`` (confianza < ``SUELTO_CONFIANZA``) y ``d`` (variante: sin par en la base y caja demasiado ancha para su texto,
    con cualquier confianza) y ``n`` (no tocar renglones con dígitos). Un renglón de texto vacío no se toca (no se dibuja)."""
    modo = GUARDA_SUELTOS if modo is None else modo
    if not modo or not linea.texto.strip() or not es_texto_suelto(linea.texto):
        return False
    if "n" in modo and any(ch.isdigit() for ch in linea.texto):             # ``n``: una cifra suelta puede ser un importe real, no se toca
        return False
    sin_par = not tiene_par_en_base(linea.caja, cajas_base)
    if "d" in modo and sin_par and caja_ancha_para_su_texto(linea):
        return True
    return float(linea.confianza) < SUELTO_CONFIANZA and ("a" not in modo or sin_par)


EXENCION_VECINO = "g2ch7"     # guarda H2, quinta vuelta: un renglón corto con vecino en su fila NO se descarta. "" = sin exención; g1 = vecino en la fila; g2 = además el par en la base; c = además confianza >= EXENCION_CONF_MIN
EXENCION_SOLAPE_FILA = 0.6    # el vecino comparte fila: solape vertical >= esto x la altura menor
EXENCION_ALTO_MIN = 0.6       # altura del renglón entre estas veces la del vecino...
EXENCION_ALTO_MAX = 1.6       # ... y esta
EXENCION_HUECO = 2.5          # hueco horizontal hasta el vecino <= esto x la altura del vecino
EXENCION_CONF_MIN = 0.6       # variante ``c``: ademas la confianza del renglon corto debe ser >= esto (una palabra real leida entre dos palabras sale con >= 0.64)
EXENCION_COBERTURA = 0.3      # y su caja no se monta sobre otros renglones: cobertura < esto (el «.» suelto sobre «347.51» sigue descartado)


def _cobertura_otros(caja, otras) -> float:
    """Fracción del área de ``caja`` cubierta por las cajas ``otras`` (suma de intersecciones, tope 1)."""
    x0, y0, x1, y1 = (float(v) for v in caja)
    area = max(x1 - x0, 0.0) * max(y1 - y0, 0.0)
    if area <= 0:
        return 0.0
    tot = 0.0
    for bx0, by0, bx1, by1 in otras:
        iw, ih = min(x1, bx1) - max(x0, bx0), min(y1, by1) - max(y0, by0)
        if iw > 0 and ih > 0:
            tot += iw * ih
    return min(tot / area, 1.0)


def vecino_en_fila(caja, otras) -> bool:
    """Criterio G1: ¿alguna caja de ``otras`` (renglones NO descartados de la misma lectura) comparte la fila de ``caja`` con altura parecida y a
    un hueco corto, sin que ``caja`` se monte sobre otros renglones? Así una palabra real (``de``, ``y``, ``la``) entre dos palabras se salva y
    un fragmento solo (la «K» de una marca de agua, el logo, las rayas) o un punto sobre una cifra no."""
    x0, y0, x1, y1 = (float(v) for v in caja)
    alto = max(y1 - y0, 1.0)
    if _cobertura_otros(caja, otras) >= EXENCION_COBERTURA:
        return False
    for bx0, by0, bx1, by1 in otras:
        alto_v = max(by1 - by0, 1.0)
        solape = min(y1, by1) - max(y0, by0)
        if solape < EXENCION_SOLAPE_FILA * min(alto, alto_v):
            continue
        if not (EXENCION_ALTO_MIN <= alto / alto_v <= EXENCION_ALTO_MAX):
            continue
        hueco = max(bx0 - x1, x0 - bx1, 0.0)
        if hueco <= EXENCION_HUECO * alto_v:
            return True
    return False


EXENCION_CONF_DEBIL = 0.4     # séptima vuelta (h1/h3/h5): confianza mínima de la palabra rescatada y del vecino largo
EXENCION_LARGO_LETRAS = 4     # h1: el vecino debe tener al menos tantas letras
EXENCION_ALTO_TEXTO = 1.8     # h5: la caja no es más alta que esto x la altura mediana de las cajas de la base (una letra de marca de agua mide varias veces el texto)


def _alto_mediano(cajas_base) -> float:
    altos = sorted(max(float(b[3]) - float(b[1]), 1.0) for b in cajas_base)
    return altos[len(altos) // 2] if altos else 0.0


def _exento_debil(linea, caja, largas, cajas_base, exencion: str, texto_cerca=()) -> bool:
    """Séptima vuelta: rescate de una palabra real de confianza baja (>= ``EXENCION_CONF_DEBIL``) que ``g2c`` descarta por su confianza.
    ``h1``: vecino de fila largo (>= 4 letras, conf >= 0.4) o caja del detector de la base en la misma fila (que no la cubre); ``h3``: palabra funcional
    en minúscula de 1-2 letras dentro de la banda de un renglón de la base; ``h5``: caja de altura de texto con par en la base; ``h15``: h1 y h5 a la vez; ``h6``: altura de texto y vecino de fila también de altura de texto (aunque la base no tenga caja ahí); ``h61``: h6 o h1; ``h7``: h6 con texto de letras que no sea todo mayúsculas (descarta «A», «AO», «MW», fragmentos sueltos de ruido)."""
    toks = set(re.findall(r"h\d+", exencion))
    if not toks or float(linea.confianza) < EXENCION_CONF_DEBIL:
        return False

    def h1():
        if vecino_en_fila(caja, largas):
            return True
        otras = [b for b in cajas_base if not tiene_par_en_base(caja, [b])]
        return vecino_en_fila(caja, otras)

    def h3():
        t = linea.texto.strip()
        return 1 <= len(t) <= 2 and t.isalpha() and t.islower() and tiene_par_en_base(caja, cajas_base)

    def h5():
        alto = _alto_mediano(cajas_base)
        return alto > 0 and float(caja[3]) - float(caja[1]) <= EXENCION_ALTO_TEXTO * alto and tiene_par_en_base(caja, cajas_base)

    def h6():
        """Sin par en la base (la deconvolución reveló la palabra): altura de texto y un vecino de fila también de altura de texto (firme u otro rescatable)."""
        alto = _alto_mediano(cajas_base)
        return alto > 0 and float(caja[3]) - float(caja[1]) <= EXENCION_ALTO_TEXTO * alto and vecino_en_fila(caja, list(texto_cerca))

    def h7():
        t = linea.texto.strip()
        return t.isalpha() and not t.isupper() and h6()

    if "h6" in toks and h6():
        return True
    if "h7" in toks and h7():
        return True
    if "h61" in toks and (h6() or h1()):
        return True
    if "h1" in toks and h1():
        return True
    if "h3" in toks and h3():
        return True
    if "h5" in toks and h5():
        return True
    return "h15" in toks and h1() and h5()


def renglones_sueltos(lineas, cajas_base, modo: str | None = None, exencion: str | None = None) -> set[int]:
    """Índices de ``lineas`` que la guarda H2 quita: los que cumplen ``renglon_suelto`` menos los exentos por ``vecino_en_fila`` (G1) y, con
    ``g2``, que además tienen par en la base (la base cubre esa posición)."""
    exencion = EXENCION_VECINO if exencion is None else exencion
    cand = {i for i, ln in enumerate(lineas) if renglon_suelto(ln, cajas_base, modo)}
    if not cand or not exencion:
        return cand
    firmes = [tuple(float(v) for v in ln.caja) for i, ln in enumerate(lineas) if i not in cand and ln.texto.strip()]
    largas = [tuple(float(v) for v in ln.caja) for i, ln in enumerate(lineas)
              if i not in cand and sum(ch.isalpha() for ch in ln.texto) >= EXENCION_LARGO_LETRAS and float(ln.confianza) >= EXENCION_CONF_DEBIL]
    alto_t = _alto_mediano(cajas_base)
    pequenas = [(i, tuple(float(v) for v in lineas[i].caja)) for i in cand
                if float(lineas[i].confianza) >= EXENCION_CONF_DEBIL and alto_t > 0 and float(lineas[i].caja[3]) - float(lineas[i].caja[1]) <= EXENCION_ALTO_TEXTO * alto_t]
    salvar = set()
    for i in cand:
        caja = lineas[i].caja
        if _exento_debil(lineas[i], caja, largas, cajas_base, exencion, [c for j, c in pequenas if j != i] + firmes):
            salvar.add(i)
            continue
        if ("c" in exencion.replace("g", "") and float(lineas[i].confianza) < EXENCION_CONF_MIN) or "g" not in exencion:
            continue
        if vecino_en_fila(caja, firmes) and ("g2" not in exencion or tiene_par_en_base(caja, cajas_base)):
            salvar.add(i)
    return cand - salvar


COLOR_CROMA = "ycc"           # juezl0, quinta vuelta: la deconvolución cambia la LUMINANCIA (Y) y el croma (Cr, Cb) es el ORIGINAL de toda la página. "" = gris (el
                              # comportamiento anterior: la página entera salía gris y ``pre.corregir`` dejaba un halo cian junto a los bloques de color). "ycc2" = además
                              # suaviza el croma ``COLOR_SUAVIZADO`` px (franjas junto a trazos afilados)
COLOR_SUAVIZADO = 1.5
COLOR_LECTURA = "lum"         # juezl0, sexta vuelta: el OCR lee la luminancia deconvuelta (Y replicada en BGR, como S13) y el croma original solo va a la imagen que sale.
                              # "" = el OCR lee la imagen de color (S15: ``pre.corregir`` y el detector toman otros caminos con croma y salía texto inventado)


def _a_color(sal: np.ndarray, img: np.ndarray) -> np.ndarray:
    """``sal`` (gris deconvuelto, uint8) a la forma de ``img`` (BGR o BGRA). Con ``COLOR_CROMA`` toma Y de ``sal`` y Cr/Cb de ``img``."""
    bgr = img[:, :, :3]
    if COLOR_CROMA and sal.shape == bgr.shape[:2]:
        ycc = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2YCrCb)
        if "2" in COLOR_CROMA and COLOR_SUAVIZADO > 0:
            ycc[:, :, 1:] = cv2.GaussianBlur(ycc[:, :, 1:], (0, 0), COLOR_SUAVIZADO)
        ycc[:, :, 0] = sal
        out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    else:
        out = cv2.cvtColor(sal, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        out = np.dstack([out, img[:, :, 3]])
    return out


def _mezclar(x: np.ndarray, img: np.ndarray, mm: np.ndarray) -> np.ndarray:
    """``mm`` (0..1) x ``x`` + (1 - ``mm``) x ``img``, en uint8."""
    m = mm[:, :, None] if x.ndim == 3 else mm
    return np.clip(np.rint(m * x.astype(np.float32) + (1.0 - m) * img.astype(np.float32)), 0, 255).astype(np.uint8)


def _fondo_papel(y: np.ndarray, tinta: np.ndarray, h: float) -> np.ndarray:
    """Tono local del papel de ``y`` (float32, escala completa): media gaussiana normalizada solo sobre píxeles SIN tinta (``tinta`` bool), sigma ~ ``h``/2
    (``h`` = altura de renglón en px). Se calcula a 1/4 de escala. Donde no hay papel cerca cae a la mediana grande."""
    f = 0.25
    hl, wl = max(int(y.shape[0] * f), 1), max(int(y.shape[1] * f), 1)
    yl = cv2.resize(y, (wl, hl), interpolation=cv2.INTER_AREA)
    tl = cv2.resize(tinta.astype(np.uint8), (wl, hl), interpolation=cv2.INTER_AREA) > 0
    w = (~tl).astype(np.float32)
    sg = max(0.5 * h * f, 2.0)
    num = cv2.GaussianBlur(yl * w, (0, 0), sg)
    den = cv2.GaussianBlur(w, (0, 0), sg)
    k = int(max(3, 3.0 * h * f)) | 1
    med = cv2.medianBlur(np.clip(yl, 0, 255).astype(np.uint8), min(k, 255)).astype(np.float32)
    bg = (num + 0.05 * med) / (den + 0.05)
    return cv2.resize(bg, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR)


def _tinta(y: np.ndarray, h: float) -> np.ndarray:
    """Máscara bool de tinta de ``y`` (float32): más oscura que la mediana local grande en un margen relativo."""
    f = 0.25
    yl = cv2.resize(y, (max(int(y.shape[1] * f), 1), max(int(y.shape[0] * f), 1)), interpolation=cv2.INTER_AREA)
    k = int(max(3, 3.0 * h * f)) | 1
    med = cv2.medianBlur(np.clip(yl, 0, 255).astype(np.uint8), min(k, 255)).astype(np.float32)
    ml = (yl < med - np.maximum(14.0, 0.10 * med)).astype(np.uint8)
    m = cv2.resize(ml, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m | (y < np.minimum(cv2.resize(med, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR) - 30.0, 110.0))


def igualar_zona(sal: np.ndarray, base: np.ndarray, h: float, tono: bool | None = None, grano: float | None = None) -> np.ndarray:
    """Octava vuelta: ``sal`` (deconvuelta, BGR) con el papel de A (``base``): H1 iguala el tono local (desplazamiento ``fondo(A) - fondo(D)``) y H2 suma el
    grano de A (paso alto, ponderado por «es papel», lejos de la tinta). El desplazamiento es el mismo en los tres canales (cambia la luminancia, no el croma).
    ``h``: altura mediana de renglón (px). Con ``tono``/``grano`` apagados devuelve ``sal``."""
    tono = SALIDA_ZONAS_TONO if tono is None else tono
    grano = SALIDA_ZONAS_GRANO if grano is None else grano
    if not tono and grano <= 0:
        return sal
    ys = cv2.cvtColor(np.ascontiguousarray(sal[:, :, :3]), cv2.COLOR_BGR2GRAY).astype(np.float32)
    ya = cv2.cvtColor(np.ascontiguousarray(base[:, :, :3]), cv2.COLOR_BGR2GRAY).astype(np.float32)
    tin_s = _tinta(ys, h)
    tin = tin_s | _tinta(ya, h)
    tin = cv2.dilate(tin.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    d = np.zeros_like(ys)
    if tono:
        d += _fondo_papel(ya, tin, h) - _fondo_papel(ys, tin, h)
    if grano > 0:
        hp = ya - cv2.GaussianBlur(ya, (0, 0), SALIDA_ZONAS_SIGMA_GRANO)
        r = max(int(round(0.25 * h)), 3)
        cerca = cv2.dilate(tin_s.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        wp = 1.0 - cv2.GaussianBlur(cerca.astype(np.float32), (0, 0), max(r / 2.0, 1.0))
        d += grano * hp * np.clip(wp, 0.0, 1.0)
    out = sal.astype(np.float32)
    out[:, :, :3] += d[:, :, None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def peso_bordes(base: np.ndarray, h: float, m: np.ndarray | None = None, t1: float | None = None, t2: float | None = None) -> np.ndarray:
    """Novena vuelta (H1): el peso ``w`` (0..1, float32, 2D) con que la deconvuelta entra en la salida: ``w = smoothstep(|grad A|, t1, t2)``. ``|grad A|`` es el Sobel de la
    luminancia de ``base`` suavizada (``SALIDA_ZONAS_BORDES_SIGMA``); los umbrales son multiplos del gradiente mediano de la zona (``m`` > 0.5; el del grano del papel, medido a media resolucion). Mas los trazos finos de A (profundidad de cierre, ``SALIDA_ZONAS_BORDES_TRAZOS``), que sobreviven aunque el gradiente de A sea debil. ``w`` se
    dilata ``SALIDA_ZONAS_BORDES_DILATA`` alturas de letra (``h``) y se suaviza. """
    t1 = SALIDA_ZONAS_BORDES_T1 if t1 is None else t1
    t2 = SALIDA_ZONAS_BORDES_T2 if t2 is None else t2
    ya0 = cv2.cvtColor(np.ascontiguousarray(base[:, :, :3]), cv2.COLOR_BGR2GRAY)
    yb = cv2.GaussianBlur(ya0.astype(np.float32), (0, 0), SALIDA_ZONAS_BORDES_SIGMA)
    g = cv2.magnitude(cv2.Sobel(yb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(yb, cv2.CV_32F, 0, 1, ksize=3))
    ref = g[::2, ::2]
    if m is not None and (m[::2, ::2] > 0.5).any():
        ref = ref[m[::2, ::2] > 0.5]
    med = max(float(np.median(ref)), 0.5)
    lo, hi = t1 * med, t2 * med
    x = np.clip((g - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    w = x * x * (3.0 - 2.0 * x)
    if SALIDA_ZONAS_BORDES_TRAZOS > 0:
        k = max(int(round(SALIDA_ZONAS_BORDES_TRAZOS * h)) | 1, 5)
        ybl = np.clip(yb if SALIDA_ZONAS_BORDES_SIGMA == 1.0 else cv2.GaussianBlur(ya0.astype(np.float32), (0, 0), 1.0), 0, 255).astype(np.uint8)
        prof = (cv2.morphologyEx(ybl, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32) - ybl)
        xt = np.clip((prof - SALIDA_ZONAS_BORDES_TH1) / max(SALIDA_ZONAS_BORDES_TH2 - SALIDA_ZONAS_BORDES_TH1, 1e-6), 0.0, 1.0)
        w = np.maximum(w, xt * xt * (3.0 - 2.0 * xt))
    r = int(round(SALIDA_ZONAS_BORDES_DILATA * h))
    if r >= 4:   # dilatar y suavizar a media resolucion: w ya es suave y es lo mas caro de la pieza
        wm = cv2.resize(w, (max(w.shape[1] // 2, 1), max(w.shape[0] // 2, 1)), interpolation=cv2.INTER_AREA)
        rm = max(r // 2, 1)
        wm = cv2.dilate(wm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rm + 1, 2 * rm + 1)))
        wm = cv2.GaussianBlur(wm, (0, 0), max(rm / 2.0, 0.8))
        return cv2.resize(wm, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if r >= 1:
        w = cv2.dilate(w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return cv2.GaussianBlur(w, (0, 0), max(r / 2.0, 0.8)).astype(np.float32)


def largo_psf(k: np.ndarray | None) -> float | None:
    """Largo efectivo (px) de un nucleo de desenfoque: ``sqrt(12 * varianza mayor)`` (un segmento de largo L tiene varianza L^2 / 12). ``None`` si no hay nucleo."""
    if k is None or k.size == 0 or float(np.sum(k)) <= 0:
        return None
    k = np.asarray(k, np.float64)
    k = k / k.sum()
    ys, xs = np.mgrid[0:k.shape[0], 0:k.shape[1]]
    mx, my = float((k * xs).sum()), float((k * ys).sum())
    cxx, cyy, cxy = float((k * (xs - mx) ** 2).sum()), float((k * (ys - my) ** 2).sum()), float((k * (xs - mx) * (ys - my)).sum())
    lam = (cxx + cyy) / 2 + (((cxx - cyy) / 2) ** 2 + cxy ** 2) ** 0.5
    return float((12.0 * max(lam, 0.0)) ** 0.5)


def peso_tamano(base: np.ndarray, h: float, largo: float | None = None, m: np.ndarray | None = None) -> np.ndarray:
    """Décima vuelta (H1): el peso ``w`` (0..1, float32, 2D) con que la deconvuelta entra en la salida, por TAMAÑO de la mancha y no por gradiente. Tinta de A = más oscura
    que el papel local (cierre grande, a 1/``SALIDA_ZONAS_TAM_ESC`` de resolución); «interior de relleno» = apertura de esa tinta con un disco de radio
    ``r = max(SALIDA_ZONAS_TAM_LARGO * largo, SALIDA_ZONAS_TAM_ALTO * h)`` (un disco de sello sobrevive; los trazos y la estela de un desenfoque de movimiento, de ancho
    ~``largo``, no); ahí ``w = 0`` (se toma A) con una rampa de ``SALIDA_ZONAS_TAM_RAMPA`` alturas; en el resto ``w = 1`` (se toma D). ``largo``: largo de la PSF en px
    (``None`` = el ancho de borde medido en A). ``m``: máscara de zona (solo para medir el papel donde importa)."""
    s = SALIDA_ZONAS_TAM_ESC
    ya = cv2.cvtColor(np.ascontiguousarray(base[:, :, :3]), cv2.COLOR_BGR2GRAY)
    if largo is None:
        largo = ancho_borde(ya.astype(np.float32) / 255.0) if ya.size < 12_000_000 else 0.0
    yl = cv2.resize(ya, (max(int(ya.shape[1] * s), 1), max(int(ya.shape[0] * s), 1)), interpolation=cv2.INTER_AREA).astype(np.float32)
    hl = max(h * s, 2.0)
    r = max(SALIDA_ZONAS_TAM_LARGO * float(largo), SALIDA_ZONAS_TAM_ALTO * h) * s
    rr = max(int(round(r)), 1)
    kp = int(max(SALIDA_ZONAS_TAM_PAPEL * h * s, 4 * rr + 1)) | 1
    papel = cv2.GaussianBlur(cv2.dilate(yl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kp, kp))), (0, 0), max(kp / 6.0, 1.0))
    tinta = (yl < papel - np.maximum(SALIDA_ZONAS_TAM_UMBRAL, 0.2 * papel)).astype(np.uint8)
    dist = cv2.distanceTransform(tinta, cv2.DIST_L2, 3)
    nucleo = (dist >= rr).astype(np.uint8)
    interior = cv2.dilate(nucleo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) if nucleo.any() else nucleo
    if SALIDA_ZONAS_TAM_FRANJA > 0:     # H2: rellenos claros y delgados (franjas de tabla): planos, mas oscuros que el papel y LARGOS (una estela de desenfoque no lo es)
        yg = cv2.GaussianBlur(yl, (0, 0), 1.0)
        gr = cv2.magnitude(cv2.Sobel(yg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(yg, cv2.CV_32F, 0, 1, ksize=3))
        pap = np.abs(yl - papel) < SALIDA_ZONAS_TAM_FRANJA_PAPEL
        tg = SALIDA_ZONAS_TAM_FRANJA_GRAD * max(float(np.median(gr[pap])) if pap.any() else float(np.median(gr)), 0.5)
        plano = ((papel - yl) > SALIDA_ZONAS_TAM_FRANJA_PAPEL) & (gr < tg)
        plano = cv2.erode(plano.astype(np.uint8), np.ones((3, 3), np.uint8))
        ln = max(int(SALIDA_ZONAS_TAM_FRANJA * h * s) | 1, 5)
        fr = np.zeros_like(interior)
        for ker in (np.ones((1, ln), np.uint8), np.ones((ln, 1), np.uint8)):
            fr |= cv2.dilate(cv2.erode(plano, ker), ker)
        interior = np.maximum(interior, cv2.dilate(fr, np.ones((5, 5), np.uint8)))
    sg = max(SALIDA_ZONAS_TAM_RAMPA * hl, 1.0)
    w = 1.0 - cv2.GaussianBlur(interior.astype(np.float32), (0, 0), sg)
    return np.clip(cv2.resize(w, (ya.shape[1], ya.shape[0]), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(np.float32)


def mezcla_bordes(sal: np.ndarray, base: np.ndarray, h: float, m: np.ndarray | None = None, t1: float | None = None, t2: float | None = None) -> np.ndarray:
    """``A + w (D - A)`` con el peso de ``peso_bordes``: el interior plano de un relleno toma ``base`` (no el ruido que la deconvolucion amplifica) y los trazos toman ``sal``.
    ``componer_zonas`` no la llama: funde ``w`` con la mascara de la zona y mezcla una sola vez."""
    return _mezclar(sal, base, peso_bordes(base, h, m, t1, t2))


def componer_zonas(sal: np.ndarray, base: np.ndarray, cajas, largo_psf: float | None = None) -> np.ndarray:
    """Séptima vuelta (H4): la imagen deconvuelta ``sal`` solo DENTRO de las cajas de renglón ``cajas`` (rectángulos ``x0, y0, x1, y1`` en px de la imagen, las del
    OCR de la propia deconvuelta), dilatadas ``SOLO_TEXTO_DILATA`` alturas y con una rampa de ``SALIDA_ZONAS_RAMPA`` alturas en el borde; fuera, ``base`` (la imagen
    sin deconvolver: marcas de agua, rellenos y sellos conservan su tono, sin ringing). Octava vuelta: dentro de la zona el papel toma el tono y el grano de ``base``
    (``igualar_zona``), para que la zona no se vea como un parche. Sin cajas o con formas distintas devuelve ``sal`` tal cual."""
    if not len(cajas) or sal.shape != base.shape:
        return sal
    polis = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32) for x0, y0, x1, y1 in (tuple(float(v) for v in c) for c in cajas)]
    m = mascara_texto(sal.shape, polis, 1.0, SALIDA_ZONAS_RAMPA)
    if m is None:
        return sal
    if SALIDA_ZONAS_TONO or SALIDA_ZONAS_GRANO > 0:
        h = float(np.median([abs(float(c[3]) - float(c[1])) for c in cajas]))
        sal = igualar_zona(sal, base, max(h, 4.0))
    if SALIDA_ZONAS_TAM:
        h = float(np.median([abs(float(c[3]) - float(c[1])) for c in cajas]))
        m = m * peso_tamano(base, max(h, 4.0), largo_psf, m)
    elif SALIDA_ZONAS_BORDES:
        h = float(np.median([abs(float(c[3]) - float(c[1])) for c in cajas]))
        m = m * peso_bordes(base, max(h, 4.0), m)      # una sola mezcla: A + m w (D - A)
    return _mezclar(sal, base, m)


def componer_salida(sal: np.ndarray, img: np.ndarray, mf: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    """``sal`` (gris deconvuelto, uint8) a la imagen que SALE (con el croma original si ``COLOR_CROMA``) y, aparte, la que LEE el OCR: con
    ``COLOR_LECTURA="lum"`` la luminancia replicada en BGR (misma geometría y mismo tamaño; el croma solo cambia lo que se ve, no lo que se lee).
    ``mf`` (máscara 0..1 o ``None``): dentro lo deconvuelto, fuera ``img`` original. Devuelve ``(salida, lectura | None)``."""
    lectura = None
    if img.ndim == 3:
        if COLOR_CROMA and COLOR_LECTURA == "lum":
            lectura = cv2.cvtColor(sal, cv2.COLOR_GRAY2BGR)
            if img.shape[2] == 4:
                lectura = np.dstack([lectura, img[:, :, 3]])
        sal = _a_color(sal, img)
    if mf is not None:
        sal = _mezclar(sal, img, mf)
        if lectura is not None:
            lectura = _mezclar(lectura, img, mf)
    return sal, lectura


def _deconvolver_juez(img, g, f, gt, wt, detector, reconocedor, diag, t0, base_l0: bool = False, solo_decidir: bool = False):
    """Modo ``LEGERE_DESENFOQUE=juez``: núcleo elegido por el juez barato (``juez_ocr``: tramos de línea, ventanas en lote, un solo
    reconocimiento por tanda) y la página con L0 (``desenfoque.deconvolucionar``, ``ITS_FINAL_JUEZ`` iteraciones). Con gradiente anisótropo
    el juez busca además una trayectoria (largo, ángulo, curvatura) alrededor del estimado ciego."""
    from . import desenfoque, juez_ocr
    juez = juez_ocr.JuezOCR(detector, reconocedor, gt, sigma_borde(wt), k_tramos=K_TRAMOS_JUEZ, ancho_seg=ANCHO_SEG_JUEZ)
    diag["ms_prep_juez"] = round((time.perf_counter() - t0) * 1000)
    if base_l0 and SALIDA_TEMPRANA and len(juez.tramos) < MIN_TRAMOS_HIBRIDO:
        # salida temprana (identica al chequeo de abajo, pero antes de armar candidatos y buscar trayectoria: ahorra 0.2-0.9 s en los falsos disparos)
        diag.update(psf="crudo", omitida="sin_tramos", ms_juez=diag["ms_prep_juez"], ms=diag["ms_prep_juez"])
        return img, None, diag
    cands = candidatos_juez(gt, wt, diag)
    pi = diag.get("estimar_psf") or {}
    tray = TRAYECTORIA_JUEZ and diag.get("anisotropia", 1.0) <= ANISOTROPIA_TRAYECTORIA and "mov_largo" in pi
    if tray:
        par, kt, dt = juez_ocr.buscar_trayectoria(juez, max(float(pi["mov_largo"]) - 1.6, 3.0), float(pi["mov_ang"]), its=ITS_JUEZ)
        diag.update(dt, trayectoria="%.1f_%.1f_%.2f" % par)
        cands["traj"] = kt
    diag["ms_candidatos"] = round((time.perf_counter() - t0) * 1000)
    nombre, k, dj = juez_ocr.elegir_psf(juez, cands, refinar=True, its=ITS_JUEZ)
    diag.update(dj)
    if base_l0 and len(juez.tramos) < MIN_TRAMOS_HIBRIDO:
        # el juez no pudo leer renglones (sin muestra de texto): sin evidencia no se toca. Medido: en CORD 3 de 4 páginas retocadas a ciegas
        # perdieron palabras (ninguna ganó) y 5 de 56 hojas en blanco con ruido salían alteradas por el L0 de base
        nombre, k = None, None
        diag.update(psf="crudo", omitida="sin_tramos", ms_juez=round((time.perf_counter() - t0) * 1000))
        diag["ms"] = diag["ms_juez"]
        return img, None, diag
    if base_l0 and "l0" in cands:
        # híbrido: la base es el L0 (núcleo de ``estimar_psf``); el ganador del juez lo reemplaza solo si puntúa más que él
        p_l0 = juez_ocr.agregar(juez.cache["l0"]) if "l0" in juez.cache else 0.0
        p_gan = juez_ocr.agregar(juez.cache[nombre]) if nombre in juez.cache else 0.0
        if nombre is None or p_gan <= p_l0 * MARGEN_HIBRIDO:
            nombre, k = "l0", cands["l0"]
        diag.update(puntaje_l0=round(p_l0, 1), base_l0=True)
    if base_l0 and k is not None:
        # veto de seguridad: con las iteraciones FINALES el elegido no puede puntuar menos de VETO_HIBRIDO x el crudo (el juez ve la página peor):
        # en el banco fresco atrapa las páginas que el L0 de base destruía (CER ~1) sin perder una sola de las que mejoraban
        juez.cache = {}
        r8 = juez.puntuar_nucleos({"crudo": None, "fin": k}, ITS_FINAL_JUEZ)
        p_c, p_f = juez_ocr.agregar(r8["crudo"]), juez_ocr.agregar(r8["fin"])
        diag.update(p8_crudo=round(p_c, 1), p8_elegido=round(p_f, 1))
        if p_f < VETO_HIBRIDO * p_c:
            nombre, k = None, None
    its = ITS_FINAL_JUEZ
    if k is not None and PARADA_JUEZ:
        its, diag["puntaje_paradas"] = juez_ocr.elegir_parada(juez, k)
    diag.update(ms_juez=round((time.perf_counter() - t0) * 1000), psf=nombre or "crudo", iteraciones=its)
    if k is None:
        diag["omitida"] = "sin_mejora"
        diag["ms"] = diag["ms_juez"]
        return img, None, diag
    if solo_decidir:                                   # sonda: el veredicto basta, no se deconvuelve nada
        diag["ms"] = diag["ms_juez"]
        return img, k, diag
    k_full = _escalar_k(k, f)
    sal = desenfoque.deconvolucionar(g, k_full, iteraciones=its)
    mf = None
    if base_l0 and SOLO_TEXTO:
        if SOLO_TEXTO_MODO == "solidos":
            mf = mascara_sin_solidos(img, juez.cajas_pagina, g.shape, juez.x_pag.shape)
            diag["solidos"] = mf is not None
        else:
            mf = mascara_texto(g.shape, juez.cajas_pagina, f)
    sal, lectura = componer_salida(sal, img, mf)
    if mf is not None:
        diag["solo_texto"] = True
    if lectura is not None:
        diag["_img_lectura"] = lectura                              # lo consume ``api`` (misma forma y geometría que ``sal``); no va al diagnóstico
    if base_l0 and GUARDA_SUELTOS:
        diag["_cajas_base"] = cajas_ejes(juez.cajas_pagina, f)      # lo consume ``api`` (guarda de renglones sueltos); no va al diagnóstico
    diag.update(deconv=True, ms=round((time.perf_counter() - t0) * 1000))
    return sal, k_full, diag


_MOTORES_DEFECTO: list = []


def _motores_por_defecto():
    """Motores de un ``Legere()`` por defecto, creados una vez por proceso (para usar ``deconvolver`` suelto)."""
    if not _MOTORES_DEFECTO:
        from ..api import Legere
        _MOTORES_DEFECTO.append(Legere())
    return _MOTORES_DEFECTO[0]._asegurar_motores()[:2]


def pre_deconvolver(legere=None, modo: str = "1"):
    """Callable ``imagen -> imagen`` para ``pre=`` de ``api.svg`` (misma forma que la entrada; sin mejora devuelve la imagen tal cual)."""
    def _pre(img: np.ndarray) -> np.ndarray:
        motores = legere._asegurar_motores()[:2] if legere is not None else None
        return deconvolver(img, motores, modo=modo)[0]
    return _pre
