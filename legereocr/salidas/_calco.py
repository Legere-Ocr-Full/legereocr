"""Calco SUBPIXEL a Bezier: el núcleo de las salidas vectoriales (``svg`` y ``pdf_vectorial``).

Foto o escaneo -> contornos Bezier cúbicos con esquinas, sin dependencias nuevas (OpenCV + NumPy):

  1. Campo de cobertura de tinta ``cov = (papel - gris) / (papel - tinta)``: 0 = papel, 1 = tinta. Los niveles de papel y
     de tinta salen de ``pre.niveles.mapas_papel_tinta`` (rejilla) o, afinados, de la línea OCR, la palabra o un mapa
     continuo a lo largo de la línea (``niveles=``). El cruce ``cov = 0.5`` es el borde de la tinta.
  2. Opcional (``ibp``): retroproyección iterativa del campo con el modelo de cámara (desenfoque gaussiano + reducción),
     que quita el engorde que el desenfoque pone en cada trazo.
  3. Ampliación bicúbica del campo a ``S`` veces y contornos de la isolínea (error de posición <= 0.5/S px).
  4. Cada contorno se remuestrea (0.25 px), se detectan esquinas (serifas y uniones no se redondean) y se ajustan
     Bezier cúbicas por segmento (Schneider) con tolerancia ``tol`` en px de la imagen original. Una tolerancia mayor
     que ~0.1 px deforma letras chicas (``benchmark/calco/RESULTADOS-calco-oct22.md``).

El ajuste va POR LOTES: todos los segmentos de todos los contornos se ajustan a la vez con arreglos rellenados, así que
el costo ya no depende del número de llamadas a NumPy (era 70 % del tiempo del calco por contorno).

Entrada hostil: tope de contornos, de curvas y de tiempo. Lo que pasa del tiempo se degrada a polilíneas; lo que pasa de
los topes se descarta (las manchas más chicas primero). Todo queda anotado en ``Calco.avisos``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from legereocr import limites
from legereocr.pre.niveles import mapas_papel_tinta

__all__ = ["Calco", "trazar", "campo_cobertura", "ModoNiveles", "NIVELES", "rejilla_para",
           "estimar_sigma", "back_projection", "Limites", "limites_del_entorno", "FiltroRuido",
           "factor_reduccion"]

# Percentil del nivel de tinta del calco: con 1.5 la tinta estimada sale más clara que el núcleo del trazo, el contorno al 50 %
# cae afuera (polígonos ~7-37 % más gordos) y la cobertura de los trazos finos queda pálida.
PCT_TINTA_CALCO = 0.1
NIVELES = ("global", "rejilla", "linea", "palabra", "mapa_linea")
ModoNiveles = str

_PASO_REMUESTREO = 0.25
SIGMA_FINO_PX = 1.25      # alisado del borde de la letra de texto (px de la captura); 0 lo apaga
RECTA_LARGO_PX = 6.0         # un tramo recto de menos largo (px de la captura) no se endereza; 0 apaga el enderezado
_RECTA_TOL_PX = 1.0          # el polígono de partida se mantiene a esto del borde (potrace usa 0.5 sobre un borde de píxeles)
_RECTA_FLECHA_PX = 0.3       # una curva suave (flecha mayor) se queda curva: solo se quita el rizo que oscila alrededor de la recta
_PERIMETRO_MIN_PX = 2.0      # un contorno de menos perímetro (px de captura) está bajo la resolución de la cámara         # px de la imagen original entre puntos del contorno
_PX_MAX_REJILLA = 90_000_000    # px del campo ampliado (cov float32 = 360 MB)

MAX_CONTORNOS_DEFECTO = 100_000
MAX_CURVAS_DEFECTO = 1_500_000
MAX_SEGUNDOS_DEFECTO = 180


@dataclass
class Limites:
    """Topes de una corrida de calco. 0 = sin tope."""

    max_contornos: int = MAX_CONTORNOS_DEFECTO
    max_curvas: int = MAX_CURVAS_DEFECTO
    max_segundos: float = MAX_SEGUNDOS_DEFECTO


def limites_del_entorno() -> Limites:
    """Topes con ``LEGERE_SVG_MAX_CONTORNOS``, ``LEGERE_SVG_MAX_CURVAS`` y ``LEGERE_SVG_MAX_SEGUNDOS``."""
    return Limites(
        max_contornos=limites._entero_no_negativo("LEGERE_SVG_MAX_CONTORNOS", MAX_CONTORNOS_DEFECTO),
        max_curvas=limites._entero_no_negativo("LEGERE_SVG_MAX_CURVAS", MAX_CURVAS_DEFECTO),
        max_segundos=float(limites._entero_no_negativo("LEGERE_SVG_MAX_SEGUNDOS", MAX_SEGUNDOS_DEFECTO)))


@dataclass
class Calco:
    contornos: list = field(default_factory=list)   # cada uno (k,4,2) float32 en px de la imagen (centro de pixel = entero)
    padres: list = field(default_factory=list)      # por contorno: índice del contorno exterior (huecos) o -1
    n_esquinas: int = 0
    n_curvas: int = 0
    sigma: float = 0.0
    nivel: float = 0.5
    ms_trazo: float = 0.0
    n_ruido: int = 0                                 # manchas quitadas por el filtro de ruido (antes de trazar)
    reduccion: float = 1.0                           # factor con que se redujo el campo antes de calcar
    n_motas: int = 0                                 # contornos descartados por mínimos (bajo la resolución de la cámara)
    n_poros: int = 0                                 # poros de forma grande rellenados (``grandes``)
    n_grandes: int = 0                               # formas grandes con alisado por escala (``grandes``)
    avisos: list = field(default_factory=list)
    cov: np.ndarray | None = None                   # campo de cobertura (alto, ancho), para colorear


def _gris(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


# ------------------------------------------------------------------ campo de cobertura

def _caja_int(caja, ancho, alto, margen=2):
    x0, y0, x1, y1 = caja
    return (max(int(np.floor(x0)) - margen, 0), max(int(np.floor(y0)) - margen, 0),
            min(int(np.ceil(x1)) + margen, ancho), min(int(np.ceil(y1)) + margen, alto))


def _mapas_globales(gf):
    papel = np.full(gf.shape, float(np.percentile(gf, 90)), np.float32)
    tinta = np.full(gf.shape, float(np.percentile(gf, 1.5)), np.float32)
    return papel, tinta


def _mezclar(dest, valor, caja, margen_difuso=2.0):
    """Pone ``valor`` (escalar o arreglo de la caja) en ``dest`` con el borde de la caja difuminado."""
    x0, y0, x1, y1 = caja
    peso = np.zeros((y1 - y0 + 8, x1 - x0 + 8), np.float32)
    peso[4:-4, 4:-4] = 1.0
    peso = cv2.GaussianBlur(peso, (0, 0), margen_difuso)[4:-4, 4:-4]
    sub = dest[y0:y1, x0:x1]
    sub += (np.asarray(valor, np.float32) - sub) * peso


def _niveles_caja(gris_caja, rango_ref):
    """(papel, tinta) escalares de una caja; None si la caja no tiene contraste de texto."""
    if gris_caja.size < 12:
        return None
    minimo = cv2.erode(gris_caja, np.ones((3, 3), np.uint8))
    papel = float(np.percentile(gris_caja, 90))
    tinta = float(np.percentile(minimo, 1.5))
    if papel - tinta < 0.5 * rango_ref:
        return None
    return papel, tinta


def _perfil_suave(v, sigma):
    """Suaviza un perfil 1-D con mediana corrida + gaussiana (borde replicado)."""
    k = int(max(3, 2 * round(sigma) + 1))
    v = v.astype(np.float32)
    m = np.pad(v, (k // 2, k // 2), mode="edge")
    idx = np.arange(len(v))[:, None] + np.arange(k)[None, :]
    v = np.median(m[idx], axis=1).astype(np.float32)
    r = int(np.ceil(3 * sigma))
    nuc = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    nuc /= nuc.sum()
    return np.convolve(np.pad(v, (r, r), mode="edge"), nuc, "valid").astype(np.float32)


def _niveles_mapa_linea(gris_caja, rango_ref):
    """(papel(x), tinta(x)) continuos a lo largo de la línea; None si no hay contraste."""
    base = _niveles_caja(gris_caja, rango_ref)
    if base is None:
        return None
    alto = gris_caja.shape[0]
    sigma = float(max(4.0, 1.2 * alto))
    papel_x = _perfil_suave(np.percentile(gris_caja, 90, axis=0), sigma)
    minimo = cv2.erode(gris_caja, np.ones((3, 3), np.uint8))
    tinta_x = _perfil_suave(np.percentile(minimo, 3, axis=0), sigma * 1.5)
    # la tinta no puede superar al papel menos un contraste razonable: se limita con el nivel medio de la línea
    tinta_x = np.minimum(tinta_x, papel_x - 0.5 * rango_ref)
    tinta_x = np.maximum(tinta_x, 0.0)
    return papel_x[None, :], tinta_x[None, :]


def campo_cobertura(img, niveles: ModoNiveles = "rejilla", lineas=None):
    """``(cov float32, papel, tinta)``; cov 0 = papel, 1 = tinta.

    ``niveles``: ``global`` (un papel y una tinta para toda la imagen), ``rejilla`` (zonas de
    ``pre.niveles.mapas_papel_tinta``), ``linea`` / ``palabra`` (niveles propios en cada caja OCR; fuera de ellas, la
    rejilla) y ``mapa_linea`` (a lo largo de cada línea, papel y tinta continuos: una sombra puede cruzarla).
    ``lineas``: objetos con ``caja`` y ``palabras`` (cada una con ``caja``) como ``Linea`` de ``tipos``.
    """
    if niveles not in NIVELES:
        raise ValueError(f"niveles debe ser uno de {NIVELES}; recibí {niveles!r}")
    g = _gris(img)
    gf = g.astype(np.float32)
    alto, ancho = g.shape
    m = mapas_papel_tinta(g, PCT_TINTA_CALCO) if niveles != "global" else None
    if m is None:
        papel, tinta = _mapas_globales(gf)
    else:
        papel, tinta = (m[0].astype(np.float32).copy(), m[1].astype(np.float32).copy())
    if niveles in ("linea", "palabra", "mapa_linea") and lineas:
        rango_ref = float(np.median(papel - tinta))
        for ln in lineas:
            if not getattr(ln, "texto", "x").strip():
                continue
            if niveles == "palabra" and getattr(ln, "palabras", None):
                cajas = [p.caja for p in ln.palabras if p.texto.strip()]
            else:
                cajas = [ln.caja]
            for caja in cajas:
                x0, y0, x1, y1 = _caja_int(caja, ancho, alto)
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                sub = g[y0:y1, x0:x1]
                if niveles == "mapa_linea":
                    r = _niveles_mapa_linea(sub, rango_ref)
                    if r is None:
                        continue
                    pap_v = np.repeat(r[0], y1 - y0, axis=0)
                    tin_v = np.repeat(r[1], y1 - y0, axis=0)
                else:
                    r = _niveles_caja(sub, rango_ref)
                    if r is None:
                        continue
                    pap_v, tin_v = r
                _mezclar(papel, pap_v, (x0, y0, x1, y1))
                _mezclar(tinta, tin_v, (x0, y0, x1, y1))
    cov = (papel - gf) / np.maximum(papel - tinta, 8.0)
    return cov.astype(np.float32), papel.astype(np.float32), tinta.astype(np.float32)


# ------------------------------------------------------------------ modelo de cámara

def _modelo_camara(F, s_f, sigma):
    if sigma > 0:
        F = cv2.GaussianBlur(F, (0, 0), sigma * s_f)
    h, w = F.shape[0] // s_f, F.shape[1] // s_f
    return cv2.resize(F, (w, h), interpolation=cv2.INTER_AREA)


def estimar_sigma(cov, candidatos=(0.0, 0.3, 0.5, 0.7, 1.0, 1.3), s_f=4):
    """Sigma del desenfoque que mejor explica ``cov`` como un campo binario desenfocado."""
    F0 = cv2.resize(cov, None, fx=s_f, fy=s_f, interpolation=cv2.INTER_CUBIC)
    Fb = (F0 > 0.5).astype(np.float32)
    mejor, em = candidatos[0], 1e9
    for sg in candidatos:
        e = float(np.mean(np.abs(_modelo_camara(Fb, s_f, sg)[: cov.shape[0], : cov.shape[1]] - cov)))
        if e < em:
            mejor, em = sg, e
    return mejor


def back_projection(cov, sigma, s_f=4, iteraciones=3):
    """Campo de alta resolución (escala ``s_f``) refinado: ``F += up(cov - camara(F))``, recortado a [0, 1]."""
    F = np.clip(cv2.resize(cov, None, fx=s_f, fy=s_f, interpolation=cv2.INTER_CUBIC), 0, 1)
    for _ in range(iteraciones):
        sim = _modelo_camara(F, s_f, sigma)[: cov.shape[0], : cov.shape[1]]
        e = cov - sim
        F = np.clip(F + cv2.resize(e, (F.shape[1], F.shape[0]), interpolation=cv2.INTER_CUBIC), 0, 1)
    return F


def rejilla_para(shape) -> int:
    """Factor de ampliación del campo según el tamaño de la imagen (y el tope de memoria del campo ampliado)."""
    alto, ancho = shape[:2]
    m = max(alto, ancho)
    s = 8 if m < 1000 else 6 if m < 1400 else 4 if m < 2000 else 3
    while s > 1 and alto * ancho * s * s > _PX_MAX_REJILLA:
        s -= 1
    return s


# ------------------------------------------------------------------ Bezier por lotes (Schneider)

def _norm_vec(v):
    """Vector (2,) normalizado (cero si es nulo): la versión escalar de ``_norm_filas``, sin el costo de ``where``."""
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-9 else np.zeros(2)


def _norm_filas(v):
    n = np.hypot(v[..., 0], v[..., 1])[..., None]
    return np.where(n > 1e-9, v / np.maximum(n, 1e-9), 0.0)


def _bez_lote(c, u):
    """c (B,4,2), u (B,L) -> puntos (B,L,2)."""
    m = 1 - u
    b0, b1, b2, b3 = m ** 3, 3 * m * m * u, 3 * m * u * u, u ** 3
    return (b0[..., None] * c[:, None, 0] + b1[..., None] * c[:, None, 1]
            + b2[..., None] * c[:, None, 2] + b3[..., None] * c[:, None, 3])


def _generar_lote(P, M, u, p0, p3, t1, t2):
    m = 1 - u
    b0, b1, b2, b3 = m ** 3, 3 * m * m * u, 3 * m * u * u, u ** 3
    A1, A2 = t1[:, None, :] * b1[..., None], t2[:, None, :] * b2[..., None]
    C00 = (M * (A1 * A1).sum(-1)).sum(1)
    C01 = (M * (A1 * A2).sum(-1)).sum(1)
    C11 = (M * (A2 * A2).sum(-1)).sum(1)
    tmp = P - (p0[:, None, :] * (b0 + b1)[..., None] + p3[:, None, :] * (b2 + b3)[..., None])
    X0 = (M * (A1 * tmp).sum(-1)).sum(1)
    X1 = (M * (A2 * tmp).sum(-1)).sum(1)
    det = C00 * C11 - C01 * C01
    seg = np.hypot(*(p3 - p0).T)
    ok = np.abs(det) > 1e-12
    dets = np.where(ok, det, 1.0)
    a1 = np.where(ok, (X0 * C11 - X1 * C01) / dets, 0.0)
    a2 = np.where(ok, (C00 * X1 - C01 * X0) / dets, 0.0)
    malo = (a1 < 1e-6 * seg) | (a2 < 1e-6 * seg)
    a1 = np.where(malo, seg / 3.0, a1)
    a2 = np.where(malo, seg / 3.0, a2)
    return np.stack([p0, p0 + t1 * a1[:, None], p3 + t2 * a2[:, None], p3], axis=1)


def _reparam_lote(P, c, u):
    m = 1 - u
    q = _bez_lote(c, u) - P
    c0, c1, c2, c3 = c[:, None, 0], c[:, None, 1], c[:, None, 2], c[:, None, 3]
    d1 = (3 * m * m)[..., None] * (c1 - c0) + (6 * m * u)[..., None] * (c2 - c1) + (3 * u * u)[..., None] * (c3 - c2)
    d2 = (6 * m)[..., None] * (c2 - 2 * c1 + c0) + (6 * u)[..., None] * (c3 - 2 * c2 + c1)
    num = (q * d1).sum(-1)
    den = (d1 * d1).sum(-1) + (q * d2).sum(-1)
    bien = np.abs(den) > 1e-12
    un = np.where(bien, u - num / np.where(bien, den, 1.0), u)
    return np.clip(un, 0, 1)


def _error_lote(P, M, c, u):
    d = ((_bez_lote(c, u) - P) ** 2).sum(-1) * M
    i = d.argmax(1)
    return d[np.arange(len(d)), i], i


def _cuerda_lote(P, M):
    paso = np.hypot(*(P[:, 1:] - P[:, :-1]).transpose(2, 0, 1)) * M[:, 1:]
    cum = np.concatenate([np.zeros((len(P), 1)), np.cumsum(paso, axis=1)], axis=1)
    total = cum[:, -1:]
    return np.where(total > 0, cum / np.maximum(total, 1e-12), 0.0) * 1.0


def _rellenar(segs):
    """Lista de (n,2) -> (P (B,L,2) con el último punto repetido, M (B,L), n (B,))."""
    n = np.array([len(s) for s in segs])
    L = int(n.max())
    P = np.empty((len(segs), L, 2), np.float64)
    M = np.zeros((len(segs), L), np.float64)
    for i, s in enumerate(segs):
        P[i, :len(s)] = s
        P[i, len(s):] = s[-1]
        M[i, :len(s)] = 1.0
    return P, M, n


_BITS_CLAVE = 14
_PROF_MAX = 12
_ITER_REPARAM = 6
_ELEMENTOS_LOTE = 600_000


def _ajustar_lote(segs, T1, T2, err2, tiempo_limite=None):
    """Ajusta Bezier a cada segmento; devuelve (por segmento, sus curvas (k,4,2) en orden; segmentos degradados)."""
    out = [[] for _ in segs]       # (clave, curva (4,2) o polilínea (n,2), es_polilínea)
    E = np.asarray(err2, np.float64)        # escalar, o uno por segmento (formas grandes toleran más)
    pend = [(i, 0, 0, segs[i], T1[i], T2[i]) for i in range(len(segs))]
    degradados = 0
    while pend:
        if tiempo_limite is not None and time.perf_counter() > tiempo_limite:
            for (i, clave, _prof, p, t1, t2) in pend:
                out[i].append((clave, p, True))      # polilínea
            degradados += len(pend)
            break
        sig = []
        pend.sort(key=lambda x: len(x[3]))
        k = 0
        while k < len(pend):
            if tiempo_limite is not None and time.perf_counter() > tiempo_limite:
                # el reloj se mira en CADA lote: una ronda de ruido hostil tarda minutos (el tope se pasaba un 47 %)
                sig = pend[k:] + sig         # la vuelta siguiente ve el reloj vencido y lo deja todo en polilíneas
                break
            fin = k
            base = len(pend[k][3])
            # lotes de longitudes parecidas (el relleno desperdiciaba 5x con lotes por tope de elementos)
            while (fin < len(pend) and (fin - k + 1) * len(pend[fin][3]) <= _ELEMENTOS_LOTE
                   and len(pend[fin][3]) <= 1.25 * base + 2):
                fin += 1
            fin = max(fin, k + 1)
            lote = pend[k:fin]
            k = fin
            # segmentos de 2 puntos: recta cúbica directa
            dos = [x for x in lote if len(x[3]) == 2]
            for (i, clave, _p, p, t1, t2) in dos:
                d = float(np.hypot(*(p[1] - p[0]))) / 3.0
                out[i].append((clave, np.array([p[0], p[0] + t1 * d, p[1] + t2 * d, p[1]]), False))
            lote = [x for x in lote if len(x[3]) > 2]
            if not lote:
                continue
            P, M, n = _rellenar([x[3] for x in lote])
            err2 = E[[x[0] for x in lote]] if E.ndim else E
            t1 = np.array([x[4] for x in lote])
            t2 = np.array([x[5] for x in lote])
            B = len(lote)
            idx = np.arange(B)
            p0, p3 = P[:, 0], P[idx, n - 1]
            u = _cuerda_lote(P, M)
            c = _generar_lote(P, M, u, p0, p3, t1, t2)
            e, split = _error_lote(P, M, c, u)
            hecho = e < err2
            probar = np.where(~hecho & (e < 16 * err2))[0]
            for _ in range(_ITER_REPARAM):
                if not len(probar):
                    break
                u2 = _reparam_lote(P[probar], c[probar], u[probar])
                c2 = _generar_lote(P[probar], M[probar], u2, p0[probar], p3[probar], t1[probar], t2[probar])
                e2, s2 = _error_lote(P[probar], M[probar], c2, u2)
                u[probar], c[probar], e[probar], split[probar] = u2, c2, e2, s2
                hecho[probar] = e2 < (err2[probar] if E.ndim else err2)
                probar = probar[~hecho[probar]]
            for j, (i, clave, prof, p, ta, tb) in enumerate(lote):
                if hecho[j] or prof > _PROF_MAX or n[j] < 4:
                    out[i].append((clave, c[j], False))
                    continue
                s = int(min(max(split[j], 1), n[j] - 2))
                tc = _norm_vec(p[s - 1] - p[s + 1])
                bit = 1 << (_BITS_CLAVE - 1 - prof)
                sig.append((i, clave, prof + 1, p[: s + 1], ta, tc))
                sig.append((i, clave | bit, prof + 1, p[s:], -tc, tb))
        pend = sig
    for lst in out:
        lst.sort(key=lambda x: x[0])
    # las polilíneas (tiempo agotado) se convierten todas de una vez: una a una costaban ~36 us por segmento y, con
    # ruido hostil, esa conversión sola pasaba el tope de tiempo por minutos
    bloques_poli = iter(_polilineas_a_curvas([np.asarray(c, np.float64) for lst in out for (_, c, poli) in lst if poli]))
    res = [np.concatenate([next(bloques_poli) if poli else np.asarray(c, np.float64)[None] for (_, c, poli) in lst])
           for lst in out]
    return res, degradados


def _polilinea_a_curvas(p):
    """Polilínea (n,2) -> cúbicas rectas (n-1,4,2)."""
    a, b = p[:-1], p[1:]
    return np.stack([a, a + (b - a) / 3.0, a + 2.0 * (b - a) / 3.0, b], axis=1)


def _polilineas_a_curvas(ps):
    """Lista de polilíneas (n_i,2) -> lista de bloques (n_i - 1,4,2) (vistas de UN arreglo: una sola pasada)."""
    if not ps:
        return []
    n = np.fromiter((len(p) for p in ps), np.int64, len(ps))
    todas = _polilinea_a_curvas(np.concatenate(ps))     # incluye el salto de cada polilínea a la siguiente
    inicio = np.concatenate([[0], np.cumsum(n)[:-1]])
    return [todas[i:i + max(k - 1, 0)] for i, k in zip(inicio.tolist(), n.tolist())]


# ------------------------------------------------------------------ contornos

def _remuestrear(c, paso):
    q = np.vstack([c, c[:1]])
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    L = d[-1]
    n = max(8, int(round(L / paso)))
    t = np.linspace(0, L, n, endpoint=False)
    return np.stack([np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1])], 1)


def _suavizar_circ(p, sigma_pts):
    if sigma_pts <= 0 or len(p) < 8:
        return p
    r = int(np.ceil(3 * sigma_pts))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
    k /= k.sum()
    pp = np.concatenate([p[-r:], p, p[:r]]) if r <= len(p) else np.pad(p, ((r, r), (0, 0)), mode="wrap")
    return np.stack([np.convolve(pp[:, 0], k, "valid"), np.convolve(pp[:, 1], k, "valid")], 1)


def _esquinas(p, brazo, ang_min):
    n = len(p)
    if n < 4 * brazo:
        return []
    v1 = p - np.roll(p, brazo, axis=0)
    v2 = np.roll(p, -brazo, axis=0) - p
    cosv = (v1 * v2).sum(1) / np.maximum(np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1]), 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosv, -1, 1)))
    # máximo local en una ventana de ±brazo, circular (vista deslizante en lugar de apilar 2*brazo+1 rotaciones)
    ventana = np.lib.stride_tricks.sliding_window_view(np.concatenate([ang[-brazo:], ang, ang[:brazo]]), 2 * brazo + 1)
    cand = np.where((ang > ang_min) & (ang >= ventana.max(1)))[0]
    idx: list[int] = []
    for i in cand.tolist():
        if not idx or (i - idx[-1]) > brazo:
            idx.append(i)
    return idx


def _tangente(p, i, k, lado):
    n = len(p)
    if lado == "ade":
        return _norm_vec(p[(i + k) % n] - p[i])
    if lado == "atr":
        return _norm_vec(p[(i - k) % n] - p[i])
    return _norm_vec(p[(i + 1) % n] - p[(i - 1) % n])


def _suavizar_abierta(seg, sigma_pts):
    """Gauss sobre una polilínea ABIERTA con los extremos fijos (relleno por reflexión impar)."""
    m = len(seg)
    if sigma_pts <= 0 or m < 5:
        return seg
    r = min(int(np.ceil(3 * sigma_pts)), m - 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
    k /= k.sum()
    izq = 2 * seg[0] - seg[1:r + 1][::-1]
    der = 2 * seg[-1] - seg[-r - 1:-1][::-1]
    pp = np.concatenate([izq, seg, der])
    return np.stack([np.convolve(pp[:, 0], k, "valid"), np.convolve(pp[:, 1], k, "valid")], 1)


def _suavizar_adaptativa(p, sigma_pts, brazo=6, ang0=20.0, ang1=70.0):
    """Gauss circular cuya sigma baja donde el borde gira de verdad: el giro entre los vectores a +-``brazo`` puntos
    vale ~0 en una recta y crece en una esquina. Con giro <= ``ang0`` grados se usa ``sigma_pts`` entera; con >= ``ang1``,
    casi nada (la esquina queda donde estaba); entre ambos, lineal. Quita el temblor del borde de la captura (ruido de
    grano y de JPEG de ~1 px) sin redondear las esquinas."""
    n = len(p)
    r = int(np.ceil(3 * sigma_pts))
    if n < max(4 * brazo, r + 1):
        return p
    v1 = p - np.roll(p, brazo, axis=0)
    v2 = np.roll(p, -brazo, axis=0) - p
    cosv = (v1 * v2).sum(1) / np.maximum(np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1]), 1e-9)
    giro = np.degrees(np.arccos(np.clip(cosv, -1, 1)))
    ventana = np.lib.stride_tricks.sliding_window_view(np.concatenate([giro[-brazo:], giro, giro[:brazo]]), 2 * brazo + 1)
    f = np.clip((ang1 - ventana.max(1)) / (ang1 - ang0), 0.0, 1.0)      # la esquina protege también a sus vecinos
    sig = np.maximum(sigma_pts * f, 0.05)
    w = np.exp(-0.5 * (np.arange(-r, r + 1)[None, :] / sig[:, None]) ** 2)
    w /= w.sum(1, keepdims=True)
    ven = np.lib.stride_tricks.sliding_window_view(np.concatenate([p[-r:], p, p[:r]]), 2 * r + 1, axis=0)  # (n, 2, 2r+1)
    return np.einsum("nk,ndk->nd", w, ven)


def _enderezar(p, px, largo_px, tol_px=None, flecha_px=None):
    """Endereza los tramos rectos del contorno cerrado ``p`` (puntos remuestreados, en rejilla S; ``px`` = rejilla por px de
    captura). Sobre el polígono mínimo que se mantiene a ``tol_px`` del borde (Douglas-Peucker, como el de potrace) se
    toma cada lado de al menos ``largo_px``; si el borde a lo largo de él oscila alrededor de la recta (y no se curva: la
    flecha de la parábola ajustada es menor que ``flecha_px``), sus puntos pasan a la recta de mínimos cuadrados. Las
    puntas del lado conservan su sitio (mezcla en el último ~px), así la esquina no se mueve ni se abre una grieta."""
    tol_px = _RECTA_TOL_PX if tol_px is None else tol_px
    flecha_px = _RECTA_FLECHA_PX if flecha_px is None else flecha_px
    n = len(p)
    if largo_px <= 0 or n < 16:
        return p
    p32 = np.ascontiguousarray(p, dtype=np.float32)
    v = cv2.approxPolyDP(p32.reshape(-1, 1, 2), tol_px * px, True)[:, 0, :]
    if len(v) < 3:
        return p
    clave = p32[:, 0].astype(np.float64) * 1e7 + p32[:, 1]
    orden = np.argsort(clave)
    pos = np.searchsorted(clave[orden], v[:, 0].astype(np.float64) * 1e7 + v[:, 1])
    pos = np.clip(pos, 0, n - 1)
    idx = orden[pos]
    if not np.array_equal(p32[idx], v):
        return p
    idx = np.sort(np.unique(idx))
    if len(idx) < 3:
        return p
    q = p.copy()
    for a, b in zip(idx.tolist(), np.roll(idx, -1).tolist()):
        m = (b - a) % n + 1
        sel = (a + np.arange(m)) % n
        seg = p[sel]
        cuerda = seg[-1] - seg[0]
        L = float(np.hypot(*cuerda))
        if L < largo_px * px or m < 6:
            continue
        arco = float(np.hypot(*np.diff(seg, axis=0).T).sum())
        if arco > 1.25 * L:
            continue
        c0 = seg.mean(0)
        u = np.linalg.svd(seg - c0, full_matrices=False)[2][0]
        t = (seg - c0) @ u
        r = (seg - c0) @ np.array([-u[1], u[0]])
        if np.abs(r).max() > 1.2 * tol_px * px:
            continue
        if m >= 8:
            if abs(float(np.polyfit(t, r, 2)[0])) * (L / 2) ** 2 > flecha_px * px:
                continue
        recto = c0 + t[:, None] * u
        d = np.minimum(np.arange(m), np.arange(m)[::-1]) * (arco / (m - 1))
        w = np.clip(d / max(px, 1e-9), 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        q[sel] = seg + (recto - seg) * w[:, None]
    return q


def _segmentos_contorno(c, S, ang_min, paso, sigma_pts=0.0, brazo_k=1.5, sigma_fino=0.0):
    """Contorno (N,2) en rejilla S -> (segmentos, t1, t2, n_esquinas).

    ``sigma_pts`` > 1 (formas GRANDES: logos, titulares, sellos): el borde se alisa con esa sigma (en puntos remuestreados)
    y las esquinas se buscan con un brazo proporcional; cada tramo entre esquinas se alisa con los extremos FIJOS, de modo
    que la esquina queda donde estaba y solo se va el ruido fino del borde."""
    p = _remuestrear(c, paso)
    n = len(p)
    p = _suavizar_circ(p, 1.0)
    brazo, k_t = 3, 2
    if sigma_pts > 1.0:
        brazo = max(3, int(round(brazo_k * sigma_pts)))
        k_t = max(2, brazo // 2)
        esq = _esquinas(_suavizar_circ(p, sigma_pts), brazo, ang_min) if n >= 4 * brazo else []
        if esq:
            ps = []
            for a, b in zip(esq, esq[1:] + esq[:1]):
                seg = p[a:b + 1] if b > a else np.vstack([p[a:], p[:b + 1]])
                ps.append(_suavizar_abierta(seg, sigma_pts)[:-1])
            q = np.concatenate(ps)
            p = np.roll(q, esq[0], axis=0) if len(q) == n else p      # misma longitud: el índice de cada esquina vale
        else:
            p = _suavizar_circ(p, sigma_pts)
    else:
        if sigma_fino > 0:
            p = _suavizar_adaptativa(p, sigma_fino)
            p = _enderezar(p, paso / _PASO_REMUESTREO, RECTA_LARGO_PX)
        esq = _esquinas(p, brazo, ang_min)
    cortes = esq if esq else [0, n // 2]
    if len(cortes) == 1:
        cortes = [cortes[0], (cortes[0] + n // 2) % n]
    es_esq = set(esq)
    segs, t1s, t2s = [], [], []
    for a, b in zip(cortes, cortes[1:] + cortes[:1]):
        seg = p[a:b + 1] if b > a else np.vstack([p[a:], p[:b + 1]])
        if len(seg) < 2:
            continue
        segs.append(seg)
        t1s.append(_tangente(p, a, k_t, "ade") if a in es_esq else _tangente(p, a, 1, None))
        t2s.append(_tangente(p, b, k_t, "atr") if b in es_esq else -_tangente(p, b, 1, None))
    return segs, t1s, t2s, len(esq)


def _componentes(binario, conexion):
    """``(n, etiquetas, áreas)``. Sin ``connectedComponentsWithStats``: sus estadísticas paralelas guardan una copia por
    hilo y componente (1.28 M manchas de un tablero: +4.3 GB); el área por ``bincount`` cuesta 8 bytes por componente."""
    n, lab = cv2.connectedComponents(binario, connectivity=conexion, ltype=cv2.CV_32S)
    return n, lab, np.bincount(lab.ravel(), minlength=n)


@dataclass
class FiltroRuido:
    """Qué manchas de tinta ni se calcan (textura del papel, grano, fondo de mesa).

    Una mancha es el componente 8-conexo de ``cov > nivel`` EN LA CAPTURA. Se conserva si su área (px) y su contraste
    (pico de ``cov``: 1 = tinta plena) alcanzan el mínimo; la textura da manchas de 1-3 px con pico apenas sobre
    ``nivel``. ``zona`` (booleana, opcional) marca dónde hay texto OCR: ahí el mínimo es el laxo (``area_min`` /
    ``pico_min``) y fuera el estricto (``area_min_fuera`` / ``pico_min_fuera``). Por defecto el laxo no quita nada: medido,
    exigir contraste dentro del texto le quita a la lectura (un punto, una coma o una tilde desenfocados tienen pico
    < 0.7: CER 0.0008 -> 0.07 con ``pico_min=0.7``); el ruido que cuesta está FUERA del texto. Sin ``zona`` (sin OCR) el
    filtro no hace nada."""

    area_min: int = 1
    pico_min: float = 0.0
    area_min_fuera: int = 12
    pico_min_fuera: float = 0.85
    zona: np.ndarray | None = None
    hueco_max_fuera: int = 16       # huecos de papel (4-conexos) más chicos que esto se rellenan FUERA de la zona de texto
    endurecer_fuera: bool = True    # fuera de la zona el campo pasa a ser el binario limpio suavizado (sin vaivén sobre el nivel)


def _filtrar_ruido(cov, nivel, filtro: FiltroRuido, avisos):
    """``cov`` sin las manchas que no superan el ruido (copia solo si quita algo). Devuelve ``(cov, quitadas)``."""
    b = (cov > nivel).astype(np.uint8)
    n, lab, areas = _componentes(b, 8)
    if n <= 1:
        return cov, 0
    pico = np.zeros(n, np.float32)
    mb = b.astype(bool)
    np.maximum.at(pico, lab[mb], cov[mb])
    lax = (areas >= filtro.area_min) & (pico >= filtro.pico_min)
    if filtro.zona is not None:
        en_zona = np.bincount(lab[mb & filtro.zona], minlength=n) > 0
        estricto = (areas >= filtro.area_min_fuera) & (pico >= filtro.pico_min_fuera)
        mantener = np.where(en_zona, lax, estricto)
    else:
        mantener = lax
    mantener[0] = True
    quitadas = int((~mantener).sum())
    copiado = False
    if quitadas:
        quitar = (~mantener[lab]) & mb
        cerca_de_tinta = cv2.dilate((mantener[lab] & mb).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        zona0 = cv2.dilate(quitar.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~cerca_de_tinta
        cov = cov.copy()
        copiado = True
        cov[zona0 | quitar] = 0.0
    if filtro.hueco_max_fuera:
        # los huecos de papel diminutos dentro de una mancha grande (textura de un fondo oscuro) cuestan un contorno cada uno
        b2 = (cov > nivel)
        nh, lab_h, area_h = _componentes((~b2).astype(np.uint8), 4)
        pequeño = (area_h <= filtro.hueco_max_fuera) & (area_h > 0)
        pequeño[0] = False
        if filtro.zona is not None:
            pequeño &= np.bincount(lab_h[filtro.zona], minlength=nh) == 0
        if pequeño.any():
            rell = pequeño[lab_h]
            if not copiado:
                cov = cov.copy()
            cov[cv2.dilate(rell.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)] = 1.0
            quitadas += int(pequeño.sum())
    if filtro.endurecer_fuera and filtro.zona is not None:
        # una sombra o un fondo con textura deja el campo bailando alrededor del nivel: la ampliación y la
        # retroproyección lo convierten en miles de contornos. Fuera del texto no hace falta precisión subpíxel.
        duro = cv2.GaussianBlur((cov > nivel).astype(np.float32), (0, 0), 0.8)
        peso = cv2.GaussianBlur(filtro.zona.astype(np.float32), (0, 0), 3.0)
        cov = (peso * cov + (1.0 - peso) * duro).astype(np.float32)
    return cov, quitadas


def factor_reduccion(alto_linea_mediano: float, objetivo_x: float = 12.0, minimo: float = 0.3) -> float:
    """Factor (<= 1) para reducir la captura antes de calcar según la letra: el alto de x (~0.4 del alto de línea
    OCR) llega a ``objetivo_x`` px; con letra chica no se reduce (el calco deforma por debajo de ~8 px)."""
    if alto_linea_mediano <= 0:
        return 1.0
    x = 0.4 * alto_linea_mediano
    return float(min(1.0, max(minimo, objetivo_x / x)))


def _recortar_ruido(cov, nivel, max_contornos, avisos):
    """Quita las manchas más chicas si hay más componentes de tinta que ``max_contornos`` (ruido hostil)."""
    if not max_contornos:
        return cov
    bin_ = (cov > nivel).astype(np.uint8)
    n, lab, areas = _componentes(bin_, 8)
    if n - 1 <= max_contornos:
        return cov
    areas = areas[1:]
    # componentes de tinta: se conservan EXACTAMENTE las max_contornos más grandes (un umbral «área >= corte» no
    # cortaba nada con manchas iguales, el patrón hostil más barato)
    mantener = np.zeros(n, bool)
    mantener[1 + np.argsort(-areas, kind="stable")[:max_contornos]] = True
    mantener[0] = True
    cov = cov.copy()
    cov[~mantener[lab]] = 0.0
    avisos.append(f"{n - 1} manchas de tinta (tope {max_contornos}): se descartaron las más chicas "
                  "(¿ruido o una entrada hostil?)")
    return cov


def _acotar_rejilla(bw, max_contornos, avisos):
    """Tope de componentes del binario que recibe ``findContours``: tinta (8-conexa) y papel (4-conexo).

    La ampliación cambia la topología de la captura (un tablero de píxel es UNA mancha en la captura y miles de cuadros
    y huecos en la rejilla) y ``RETR_CCOMP`` es cuadrático en los huecos de una componente. Se conservan las
    ``max_contornos`` componentes más grandes de cada clase; las demás pasan a la otra clase (tinta primero: quitarla
    no crea huecos nuevos, y rellenar un hueco no crea manchas nuevas).
    """
    if not max_contornos:
        return bw
    for valor, conexion, nombre in ((1, 8, "manchas de tinta"), (0, 4, "huecos de papel")):
        n, lab, areas = _componentes((bw == valor).view(np.uint8), conexion)
        if n - 1 <= max_contornos:
            continue
        quitar = np.ones(n, bool)
        quitar[0] = False
        quitar[1 + np.argsort(-areas[1:], kind="stable")[:max_contornos]] = False
        bw[quitar[lab]] = 1 - valor
        del lab
        avisos.append(f"{n - 1} {nombre} en la rejilla del calco (tope {max_contornos}): se fundieron las más chicas "
                      "(¿ruido o una entrada hostil?)")
    return bw


_TESELA = 640         # px de la captura por lado
_HALO = 24            # alcance del desenfoque + bicúbica + 3 iteraciones de la retroproyección
_PISO_TINTA = 0.35    # una tesela sin ningún píxel sobre esto no puede cruzar el nivel (ni con el sobreimpulso bicúbico)


def _campo_binario(cov, nivel, sg, s_f, S, ibp, limite_t, avisos):
    """Binario ampliado (alto*S, ancho*S) uint8 de la isolínea ``nivel``, por TESELAS con halo.

    El mismo campo que ``back_projection`` + ampliación bicúbica sobre toda la imagen, pero (1) las teselas sin tinta
    (casi todo el papel) no se calculan, (2) el pico de memoria es el de una tesela, no el de la imagen x s_f^2
    (2.7 GB a 3200 px), y (3) el reloj se mira por tesela: vencido, las que faltan salen sin retroproyección (una
    ampliación bicúbica, mucho más barata)."""
    alto, ancho = cov.shape
    bw = np.zeros((alto * S, ancho * S), np.uint8)
    lleno = False
    for y0 in range(0, alto, _TESELA):
        y1 = min(y0 + _TESELA, alto)
        for x0 in range(0, ancho, _TESELA):
            x1 = min(x0 + _TESELA, ancho)
            nucleo = cov[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4]
            if float(nucleo.max()) <= _PISO_TINTA:
                continue
            ya, yb, xa, xb = max(y0 - _HALO, 0), min(y1 + _HALO, alto), max(x0 - _HALO, 0), min(x1 + _HALO, ancho)
            c = cov[ya:yb, xa:xb]
            if ibp and not (limite_t is not None and time.perf_counter() > limite_t):
                F = back_projection(c, sg, s_f, ibp)
            else:
                if ibp:
                    lleno = True
                F = c
            up = cv2.resize(F, ((xb - xa) * S, (yb - ya) * S), interpolation=cv2.INTER_CUBIC)
            bw[y0 * S:y1 * S, x0 * S:x1 * S] = (up[(y0 - ya) * S:(y1 - ya) * S, (x0 - xa) * S:(x1 - xa) * S] > nivel)
    if lleno:
        avisos.append("tiempo agotado en el campo de umbral: parte de la página se amplió sin retroproyección")
    return bw


def _sigma_de_muestra(cov, nivel, candidatos, s_f):
    """Sigma del desenfoque estimado en las 3 teselas con más tinta (es una propiedad de la cámara, no de la página)."""
    alto, ancho = cov.shape
    puntos = []
    for y0 in range(0, alto, _TESELA):
        for x0 in range(0, ancho, _TESELA):
            t = cov[y0:y0 + _TESELA, x0:x0 + _TESELA]
            puntos.append((int((t > nivel).sum()), y0, x0))
    puntos.sort(reverse=True)
    sig = [estimar_sigma(np.ascontiguousarray(cov[y0:y0 + _TESELA, x0:x0 + _TESELA]), candidatos, s_f)
           for n, y0, x0 in puntos[:3] if n > 0]
    return float(np.median(sig)) if sig else 0.0


# Formas GRANDES (logo, titular, sello): el ruido del borde (textura térmica, JPEG) es mucho más fino que el trazo y se
# puede alisar sin deformar; la letra del tamaño del texto (trazo de ~1-2 px) no se toca. Todo en px de la CAPTURA.
_GRANDES_BASE = dict(k_sigma=0.3, sigma_max=2.5, k_tol=0.0, tol_max=0.1, r_min=3.0, k_brazo=2.5, k_poro=0.0)
GRANDES_DEFECTO: dict | bool = True
_MAX_FORMAS_GRANDES = 400
_PX_MAX_RADIOS = 12_000_000     # px de recorte que se pueden medir por página (cada forma grande cuesta su recorte)
_LADO_MIN_PX = 24.0         # una forma de menos de este lado (px de la captura) es del tamaño de una letra de texto
_AREA_PORO_PX = 5.0         # px² (de la captura): un hueco menor es un poro de la impresión, no una contraforma


def _config_grandes(grandes):
    if grandes is None:
        grandes = GRANDES_DEFECTO
    if grandes is False or grandes is None:
        return None
    return {**_GRANDES_BASE, **(grandes if isinstance(grandes, dict) else {})}


def _radio_inscrito(cs, jer, ic, S, escala, ancho_cov, alto_cov, r_min_cov, hueco, presupuesto):
    """Radio máximo inscrito (px de la captura) de la región del contorno ``ic``: para un exterior, la tinta (sus huecos
    grandes descontados); para un hueco, el fondo. 0 si ni cabe un círculo de ``r_min``."""
    c = cs[ic]
    x, y, w, h = cv2.boundingRect(c)
    if min(w, h) / S / 2.0 < r_min_cov or max(w, h) / S / escala < _LADO_MIN_PX:
        return 0.0
    x0, y0 = max(int(x / S) - 1, 0), max(int(y / S) - 1, 0)
    x1, y1 = min(int(np.ceil((x + w) / S)) + 2, ancho_cov), min(int(np.ceil((y + h) / S)) + 2, alto_cov)
    if presupuesto[0] <= 0:
        return 0.0                  # entrada hostil (miles de manchas enormes): sin presupuesto no se mide
    presupuesto[0] -= (y1 - y0 + 2) * (x1 - x0 + 2)
    m = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.uint8)       # marco de 1 px de fondo: el borde del recorte no cuenta

    def poli(k):
        q = (cs[k][:, 0, :].astype(np.float64) + 0.5) / S - 0.5 - np.array([x0 - 1, y0 - 1])
        return np.round(q * 16).astype(np.int32)
    cv2.fillPoly(m, [poli(ic)], 1, shift=4)
    if len(jer):
        # lo que hay DENTRO (huecos de un exterior, islas de un hueco: las contraformas de una letra) se descuenta; solo
        # los poros (< _AREA_PORO_PX px² de la captura) no cuentan, o una "B" de 16 px con contraformas pequeñas
        # saldría como una mancha maciza de trazo grueso
        k = jer[ic][2]
        while k >= 0:
            if cv2.contourArea(cs[k]) / (S * escala) ** 2 >= _AREA_PORO_PX:
                cv2.fillPoly(m, [poli(k)], 1 if hueco else 0, shift=4)
            k = jer[k][0]
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    # el trazo TÍPICO es la mediana de la cresta (máximos locales de la distancia): el máximo solo lo da el cruce de dos
    # trazos, que en una letra de texto negrita pasa de 3 px aunque su trazo mida 2
    cresta = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (dt >= 1.0)
    return float(np.median(dt[cresta]) if cresta.any() else dt.max()) / escala


def trazar(img, *, tol=0.1, ibp=6, nivel=0.5, S=None, ang_min=60.0, sigma=None,
           niveles: ModoNiveles = "rejilla", lineas=None, borrar=None, tope: Limites | None = None,
           escala: float = 1.0, cov=None, ruido: FiltroRuido | None = None, reducir: float = 1.0,
           sigma_global: bool = True, grandes=None) -> Calco:
    """Imagen (BGR o gris) -> contornos Bezier en px de ``img`` (centro de pixel = entero).

    ``borrar``: máscara booleana (alto, ancho) de píxeles cuya tinta se descarta antes de trazar (el texto que se
    escribe aparte en el modo ``mixto``). ``tope``: ``Limites`` (por defecto los del entorno). ``escala``: cuántas veces
    está ampliada ``img`` respecto de la captura (el reescalado de Legere de la letra chica): ``tol`` se mide en px de
    la CAPTURA (se multiplica por ``escala``), y la rejilla y el paso se ajustan para no gastar nodos en una ampliación.
    ``cov``: campo de cobertura ya calculado (``campo_cobertura``); evita calcularlo dos veces.
    ``ruido``: ``FiltroRuido`` (manchas que ni se calcan). ``reducir`` (<= 1): factor con que se reduce el campo antes
    de calcar cuando la letra es grande (``factor_reduccion``); los contornos vuelven a los px de ``img``.
    ``grandes``: alisado y tolerancia por ESCALA de la forma (``_GRANDES_BASE``); ``False`` lo apaga, ``None`` usa
    ``GRANDES_DEFECTO``.
    """
    escala = max(1.0, float(escala))
    t0 = time.perf_counter()
    tope = tope or limites_del_entorno()
    limite_t = (t0 + tope.max_segundos) if tope.max_segundos else None
    calco = Calco(nivel=nivel)
    if cov is None:
        cov = campo_cobertura(img, niveles, lineas)[0]
    calco.cov = cov                                  # el campo ORIGINAL (para colorear), sin borrar ni recortar
    if borrar is not None:
        cov = np.where(borrar, np.float32(0.0), cov)
    if ruido is not None:
        cov, quitadas = _filtrar_ruido(cov, nivel, ruido, calco.avisos)
        calco.n_ruido = quitadas
    cov = _recortar_ruido(cov, nivel, tope.max_contornos, calco.avisos)
    ancho0, alto0 = cov.shape[1], cov.shape[0]
    fx = fy = 1.0
    if reducir < 0.98:
        w1, h1 = max(8, int(round(ancho0 * reducir))), max(8, int(round(alto0 * reducir)))
        cov = cv2.resize(cov, (w1, h1), interpolation=cv2.INTER_AREA)
        fx, fy = ancho0 / w1, alto0 / h1
        escala = max(1.0, escala * reducir)          # ``tol`` queda en px del campo reducido: proporcional a la letra
        calco.reduccion = float(reducir)
    S = S or max(2, int(round(rejilla_para((cov.shape[0] / escala, cov.shape[1] / escala)) / escala)))
    s_f = max(2, int(round(4 / escala)))
    if sigma is not None:
        sg = sigma
    elif ibp and sigma_global:
        sg = estimar_sigma(cov, tuple(c * escala for c in (0.0, 0.3, 0.5, 0.7, 1.0, 1.3)), s_f)
    elif ibp:
        sg = _sigma_de_muestra(cov, nivel, tuple(c * escala for c in (0.0, 0.3, 0.5, 0.7, 1.0, 1.3)), s_f)
    else:
        sg = 0.0
    calco.sigma = sg
    bw = _campo_binario(cov, nivel, sg, s_f, S, ibp, limite_t, calco.avisos)
    bw = _acotar_rejilla(bw, tope.max_contornos, calco.avisos)
    cs, jer = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    del bw
    jer = jer[0] if jer is not None else []
    segs, t1s, t2s, dueno = [], [], [], []
    poli_directos = {}          # contornos que no alcanzaron el tiempo: polilínea
    validos = []
    orden = sorted(range(len(cs)), key=lambda i: -len(cs[i]))
    if tope.max_contornos and len(orden) > 2 * tope.max_contornos:
        calco.avisos.append(f"{len(orden)} contornos (tope {2 * tope.max_contornos}): se descartaron los más chicos")
        orden = orden[:2 * tope.max_contornos]
    ne_total = 0
    minimo = max(3, int(_PERIMETRO_MIN_PX * S * escala))
    descartados: set[int] = set()
    n_motas = 0
    n_poros = 0
    cfg_g = _config_grandes(grandes)
    presupuesto = [_PX_MAX_RADIOS]
    r_forma: dict[int, float] = {}          # radio inscrito (px de la captura) de las formas grandes
    if cfg_g is not None:
        r_min_cov = cfg_g["r_min"] * escala
        grandes_ic = [ic for ic in orden if len(cs[ic]) >= 8 * S * escala][:_MAX_FORMAS_GRANDES]
        for ic in grandes_ic:
            es_hueco = bool(len(jer)) and jer[ic][3] >= 0
            if es_hueco:
                continue
            r_forma[ic] = _radio_inscrito(cs, jer, ic, S, escala, cov.shape[1], cov.shape[0], r_min_cov, False, presupuesto)
        for ic in grandes_ic:
            if bool(len(jer)) and jer[ic][3] >= 0:
                rp = r_forma.get(jer[ic][3], 0.0)
                if rp >= cfg_g["r_min"]:
                    rh = _radio_inscrito(cs, jer, ic, S, escala, cov.shape[1], cov.shape[0], r_min_cov, True, presupuesto)
                    r_forma[ic] = min(rp, rh)
        r_padre = {ic: r for ic, r in r_forma.items() if jer[ic][3] < 0} if len(jer) else {}
        r_forma = {ic: r for ic, r in r_forma.items() if r >= cfg_g["r_min"]}
        calco.n_grandes = len(r_forma)
    err_seg: list[float] = []
    for ic in orden:
        c = cs[ic]
        if len(c) < minimo or (len(jer) and jer[ic][3] in descartados):
            descartados.add(ic)             # una mota (o el hueco de una mota) no es letra: no se calca
            n_motas += 1
            continue
        if cfg_g is not None and cfg_g["k_poro"] > 0 and len(jer) and jer[ic][3] >= 0:
            rp = r_padre.get(jer[ic][3], 0.0)
            if rp >= cfg_g["r_min"] and cv2.contourArea(c) / (S * escala) ** 2 < np.pi * (cfg_g["k_poro"] * rp) ** 2:
                descartados.add(ic)         # poro de la impresión dentro de una forma grande: no es contraforma
                n_poros += 1
                continue
        c = cv2.approxPolyDP(c, 0.35, True)
        if len(c) < 3:
            continue
        pts = c[:, 0, :].astype(np.float64)
        if limite_t is not None and time.perf_counter() > limite_t:
            poli_directos[ic] = np.vstack([pts, pts[:1]])
            validos.append(ic)
            continue
        r_g = r_forma.get(ic, 0.0)
        sig_pts = min(cfg_g["k_sigma"] * r_g, cfg_g["sigma_max"]) / _PASO_REMUESTREO if r_g else 0.0
        sig_fino = SIGMA_FINO_PX / _PASO_REMUESTREO if (not r_g and SIGMA_FINO_PX > 0) else 0.0
        tol_c = float(np.clip(cfg_g["k_tol"] * r_g, tol, max(tol, cfg_g["tol_max"]))) if r_g else tol
        s, a, b, ne = _segmentos_contorno(pts, S, ang_min, _PASO_REMUESTREO * S * escala, sig_pts,
                                          cfg_g["k_brazo"] if r_g else 1.5, sig_fino)
        if not s:
            continue
        err_seg.extend([(tol_c * escala * S) ** 2] * len(s))
        ne_total += ne
        validos.append(ic)
        for x, ta, tb in zip(s, a, b):
            segs.append(x)
            t1s.append(ta)
            t2s.append(tb)
            dueno.append(ic)
    del cs
    calco.n_motas = n_motas
    calco.n_poros = n_poros
    err2 = (tol * escala * S) ** 2
    if err_seg and any(e != err2 for e in err_seg):
        err2 = np.array(err_seg)
    ajustes, degradados = _ajustar_lote(segs, t1s, t2s, err2, limite_t) if segs else ([], 0)
    por_contorno: dict[int, list] = {}
    for ic, curvas in zip(dueno, ajustes):           # (k,4,2) por segmento
        por_contorno.setdefault(ic, []).append(curvas)
    if degradados or poli_directos:
        calco.avisos.append(f"tiempo agotado ({tope.max_segundos:.0f} s): parte del dibujo quedó en polilíneas "
                            "(menos suave, igual de fiel dentro de ~0.5 px)")
    for ic, p in poli_directos.items():
        por_contorno[ic] = [_polilinea_a_curvas(p)]
    nuevo_idx = {}
    total = 0
    for ic in validos:
        bloques = por_contorno.get(ic)
        n_cur = sum(len(b) for b in bloques) if bloques else 0
        if not n_cur:
            continue
        if tope.max_curvas and total + n_cur > tope.max_curvas:
            calco.avisos.append(f"tope de {tope.max_curvas} curvas alcanzado: se descartaron los contornos restantes "
                                "(los más chicos)")
            break
        total += n_cur
        arr = np.concatenate(bloques)               # (k,4,2) en rejilla S
        arr = (arr + 0.5) / S - 0.5                 # a px de la imagen (reducida si hubo reducción)
        if fx != 1.0 or fy != 1.0:
            arr = (arr + 0.5) * np.array([fx, fy]) - 0.5       # y de ahí a los px de ``img``
        nuevo_idx[ic] = len(calco.contornos)
        calco.padres.append(int(jer[ic][3]) if len(jer) else -1)
        calco.contornos.append(arr.astype(np.float32))
        calco.n_curvas += n_cur
    calco.padres = [nuevo_idx.get(q, -1) if q >= 0 else -1 for q in calco.padres]
    calco.n_esquinas = ne_total
    calco.ms_trazo = (time.perf_counter() - t0) * 1000
    return calco
